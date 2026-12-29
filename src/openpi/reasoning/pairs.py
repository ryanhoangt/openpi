"""Export portable reasoning pairs from completed dataset-retrieval caches.

Only cached RGB images, source IDs, instructions and retrieval rankings are
read. Action targets, padding masks and query embeddings are never loaded.
"""

import dataclasses
import hashlib
import io
import json
from pathlib import Path
import tempfile
from typing import Literal

import numpy as np
from PIL import Image
from PIL import __version__ as pillow_version

from openpi.reasoning.contracts import ArtifactRef
from openpi.reasoning.contracts import ContextReference
from openpi.reasoning.contracts import ImageView
from openpi.reasoning.contracts import Observation
from openpi.reasoning.contracts import ObservationRef
from openpi.reasoning.contracts import ReasoningRequest
from openpi.reasoning.serialization import Contract
from openpi.reasoning.serialization import VersionedContract

CAMERAS = ("external", "wrist")
_ARRAYS = (
    "frame_indices",
    "query_images",
    "candidate_images",
    "candidate_indices",
    "topk_indices",
    "topk_scores",
)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True, kw_only=True)
class PairSelection(Contract):
    top_k: int = 1
    dataset_ids: tuple[str, ...] = ()
    task_ids: tuple[int, ...] = ()
    episode_ids: tuple[int, ...] = ()
    query_stride: int = 1
    max_queries_per_episode: int | None = None

    def _validate(self):
        if min(self.top_k, self.query_stride) < 1 or (
            self.max_queries_per_episode is not None and self.max_queries_per_episode < 1
        ):
            raise ValueError("top_k, query_stride and query limits must be positive")
        for name in ("dataset_ids", "task_ids", "episode_ids"):
            values = getattr(self, name)
            if len(set(values)) != len(values):
                raise ValueError(f"Duplicate {name} filters")
        if any(not value.strip() for value in self.dataset_ids) or any(
            value < 0 for value in (*self.task_ids, *self.episode_ids)
        ):
            raise ValueError("Invalid dataset/task/episode filters")


@dataclasses.dataclass(frozen=True, kw_only=True)
class PairManifest(VersionedContract):
    source_cache_manifest: ArtifactRef
    source_fingerprint: str
    selection: PairSelection
    partition: Literal["train", "evaluation"]
    pairs: ArtifactRef
    pair_count: int
    image_count: int
    image_encoder: str
    kind: Literal["reasoning_pairs"] = "reasoning_pairs"

    def _validate(self):
        if self.pair_count < 1 or self.image_count < 1 or not self.image_encoder.strip():
            raise ValueError("Pair manifest needs positive counts and an image encoder identity")
        if len(self.source_fingerprint) != 64 or any(c not in "0123456789abcdef" for c in self.source_fingerprint):
            raise ValueError("Invalid source cache fingerprint")


def _source(episode: dict, frame: int) -> ObservationRef:
    if not isinstance(episode, dict) or set(episode) != {"dataset_id", "episode_id", "task_id"}:
        raise ValueError("Invalid cached dataset/episode/task identity")
    if episode["task_id"] is None:
        raise ValueError("Cached dataset samples need a task_id")
    return ObservationRef(source_type="dataset", frame_id=frame, **episode)


def _header(value, kind):
    if (
        not isinstance(value, dict)
        or type(value.get("schema_version")) is not int
        or value["schema_version"] != 1
        or value.get("kind") != kind
    ):
        raise ValueError(f"Expected a version-1 {kind} object")


def _cache_manifest(path):
    raw = path.read_bytes()
    manifest = json.loads(raw)
    _header(manifest, "pi05_dataset_retrieval")
    if manifest.get("status") != "complete":
        raise ValueError("Source retrieval cache must be complete")
    fingerprint = manifest.get("fingerprint")
    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(c not in "0123456789abcdef" for c in fingerprint)
    ):
        raise ValueError("Invalid source cache fingerprint")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("Source retrieval cache has no episode entries")
    ordinals, episodes = set(), set()
    for entry in entries:
        if (
            not isinstance(entry, dict)
            or not {"ordinal", "episode", "file", "sha256", "queries", "prompt"} <= entry.keys()
        ):
            raise ValueError("Incomplete source cache entry")
        ordinal = entry["ordinal"]
        source = _source(entry["episode"], 0)
        if type(ordinal) is not int or ordinal < 0 or ordinal in ordinals or source.episode_key() in episodes:
            raise ValueError("Duplicate/invalid cache episode ordinal or identity")
        if entry["file"] != f"episode_{ordinal:06d}.npz":
            raise ValueError("Invalid source cache episode filename")
        if type(entry["queries"]) is not int or entry["queries"] < 1:
            raise ValueError("Invalid cached query count")
        if not isinstance(entry["prompt"], str) or not entry["prompt"].strip():
            raise ValueError("Missing cached instruction")
        ArtifactRef(name="episode", uri=entry["file"], sha256=entry["sha256"])
        ordinals.add(ordinal)
        episodes.add(source.episode_key())
    if "episodes" in manifest:
        planned = manifest["episodes"]
        if not isinstance(planned, list):
            raise ValueError("Invalid source cache episode plan")
        planned_sources = [_source(episode, 0) for episode in planned]
        expected = {(source.episode_key(), source.task_id) for source in planned_sources}
        actual = {(_source(entry["episode"], 0).episode_key(), entry["episode"]["task_id"]) for entry in entries}
        if len(planned) != len(expected) or expected != actual:
            raise ValueError("Completed source cache entries do not match its episode plan")
    return raw, manifest


def _select_entries(manifest, selection):
    entries = [
        entry
        for entry in manifest["entries"]
        if (not selection.dataset_ids or entry["episode"]["dataset_id"] in selection.dataset_ids)
        and (not selection.task_ids or entry["episode"]["task_id"] in selection.task_ids)
        and (not selection.episode_ids or entry["episode"]["episode_id"] in selection.episode_ids)
    ]
    if not entries:
        raise ValueError("No cache episodes match the selection")
    for name, key in (("dataset_ids", "dataset_id"), ("task_ids", "task_id"), ("episode_ids", "episode_id")):
        if set(getattr(selection, name)) - {entry["episode"][key] for entry in entries}:
            raise ValueError(f"Some requested {name} have no matching cache episodes")
    return sorted(entries, key=lambda entry: entry["ordinal"])


def _snapshot(directory, entry, fingerprint):
    path = directory / entry["file"]
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"Source cache episode checksum mismatch: {entry['file']}")
    with np.load(path, allow_pickle=False) as cache:
        if not {*_ARRAYS, "metadata_json"} <= set(cache.files):
            raise ValueError("Source snapshot is missing reasoning input arrays")
        # Do not iterate over/load other arrays: the NPZ also holds action targets.
        arrays = {name: cache[name] for name in _ARRAYS}
        metadata = json.loads(cache["metadata_json"].item())
    _header(metadata, "pi05_dataset_retrieval")
    if (
        metadata.get("fingerprint") != fingerprint
        or metadata.get("query_episode") != entry["episode"]
        or metadata.get("prompt") != entry["prompt"]
        or metadata.get("partition") not in ("train", "evaluation")
        or metadata.get("excluded_query_episode") is not True
    ):
        raise ValueError("Source snapshot identity/instruction/episode-exclusion mismatch")
    frames, indices, scores, candidates = (
        arrays[name] for name in ("frame_indices", "topk_indices", "topk_scores", "candidate_indices")
    )
    k, memory_size = metadata.get("effective_top_k"), metadata.get("memory_candidates")
    if type(k) is not int or k < 1 or type(memory_size) is not int or memory_size < 1:
        raise ValueError("Invalid source retrieval dimensions")
    if (
        frames.ndim != 1
        or len(frames) != entry["queries"]
        or not np.issubdtype(frames.dtype, np.integer)
        or (frames < 0).any()
        or (frames[1:] <= frames[:-1]).any()
        or indices.shape != (len(frames), k)
        or not np.issubdtype(indices.dtype, np.integer)
        or scores.shape != indices.shape
        or not np.issubdtype(scores.dtype, np.floating)
        or not np.isfinite(scores).all()
        or (np.diff(scores, axis=1) > 1e-6).any()
        or candidates.ndim != 1
        or not len(candidates)
        or not np.issubdtype(candidates.dtype, np.integer)
        or len(np.unique(candidates)) != len(candidates)
        or (candidates < 0).any()
        or (candidates >= memory_size).any()
        or not np.isin(indices, candidates).all()
        or any(len(np.unique(row)) != k for row in indices)
    ):
        raise ValueError("Invalid source retrieval ranking/frame arrays")
    sources = metadata.get("candidate_sources")
    if not isinstance(sources, list) or len(sources) != len(candidates):
        raise ValueError("Missing candidate source identities")
    parsed_sources = []
    for source in sources:
        if not isinstance(source, dict) or set(source) != {"episode", "frame_id"}:
            raise ValueError("Invalid candidate source identity")
        ref = _source(source["episode"], source["frame_id"])
        query = _source(entry["episode"], 0)
        if (
            ref.dataset_id != query.dataset_id
            or ref.task_id != query.task_id
            or ref.episode_key() == query.episode_key()
        ):
            raise ValueError("Candidate violates task scope or whole-query-episode exclusion")
        parsed_sources.append(ref)
    if len({(ref.episode_key(), ref.frame_id) for ref in parsed_sources}) != len(parsed_sources):
        raise ValueError("Duplicate candidate source frames")
    for name, count in (("query_images", len(frames)), ("candidate_images", len(candidates))):
        images = arrays[name]
        if (
            images.ndim != 5
            or images.shape[:2] != (count, len(CAMERAS))
            or min(images.shape[2:4]) < 1
            or images.shape[-1] != 3
            or images.dtype != np.uint8
        ):
            raise ValueError(f"Invalid RGB camera arrays: {name}")
    return arrays, metadata, parsed_sources


class _ImageWriter:
    def __init__(self, directory):
        self.directory = directory
        (directory / "images").mkdir()
        self.sources = {}
        self.files = set()

    def observation(self, source, images):
        views = []
        for camera, pixels in zip(CAMERAS, images, strict=True):
            key = (source.fingerprint(), camera)
            pixel_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
            if key in self.sources:
                previous_hash, view = self.sources[key]
                if previous_hash != pixel_hash or (view.width, view.height) != (pixels.shape[1], pixels.shape[0]):
                    raise ValueError("Conflicting pixels for the same source frame/camera")
            else:
                encoded = io.BytesIO()
                Image.fromarray(pixels).save(encoded, format="PNG", compress_level=6)
                data = encoded.getvalue()
                digest = hashlib.sha256(data).hexdigest()
                uri = f"images/{digest}.png"
                if uri not in self.files:
                    (self.directory / uri).write_bytes(data)
                    self.files.add(uri)
                view = ImageView(
                    image_id=hashlib.sha256(f"{key[0]}:{camera}:{digest}".encode()).hexdigest(),
                    camera=camera,
                    uri=uri,
                    sha256=digest,
                    width=pixels.shape[1],
                    height=pixels.shape[0],
                )
                self.sources[key] = (pixel_hash, view)
            views.append(view)
        return Observation(source=source, views=tuple(views))


def export_pairs(
    cache_dir: str | Path, output_dir: str | Path, *, selection: PairSelection | None = None
) -> PairManifest:
    """Publish a fresh bundle; never rerank, re-encode with a VLM, or alter pixels.

    Single-writer export only. Existing output paths are refused; annotation
    resume/attempt storage belongs to unit 5. URIs resolve relative to the bundle.
    """
    cache_dir, output_dir = Path(cache_dir).expanduser().resolve(), Path(output_dir).expanduser().absolute()
    selection = selection or PairSelection()
    if output_dir.exists():
        raise FileExistsError("Choose a fresh output directory; existing bundles are never overwritten")
    raw_manifest, source_manifest = _cache_manifest(cache_dir / "manifest.json")
    entries = _select_entries(source_manifest, selection)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output_dir.name}-", dir=output_dir.parent) as temporary:
        directory = Path(temporary)
        writer = _ImageWriter(directory)
        pair_count, partition = 0, None
        with (directory / "pairs.jsonl").open("w", encoding="utf-8") as stream:
            for entry in entries:
                arrays, metadata, sources = _snapshot(cache_dir, entry, source_manifest["fingerprint"])
                if partition is not None and partition != metadata["partition"]:
                    raise ValueError("Cannot mix train and evaluation partitions")
                partition = metadata["partition"]
                if selection.top_k > metadata["effective_top_k"]:
                    raise ValueError("Requested top_k exceeds the cached ranking; regenerate retrieval diagnostics")
                candidate_rows = {int(index): row for row, index in enumerate(arrays["candidate_indices"])}
                query_rows = list(range(0, len(arrays["frame_indices"]), selection.query_stride))
                query_rows = query_rows[: selection.max_queries_per_episode]
                for row in query_rows:
                    source = _source(entry["episode"], int(arrays["frame_indices"][row]))
                    references = []
                    for rank, memory_index in enumerate(arrays["topk_indices"][row, : selection.top_k], start=1):
                        candidate_row = candidate_rows[int(memory_index)]
                        reference_source = sources[candidate_row]
                        references.append(
                            ContextReference(
                                reference_id=f"demo-{reference_source.fingerprint()}",
                                role="cross_episode_demo",
                                observation=writer.observation(
                                    reference_source, arrays["candidate_images"][candidate_row]
                                ),
                                retrieval_rank=rank,
                                retrieval_score=float(arrays["topk_scores"][row, rank - 1]),
                            )
                        )
                    request = ReasoningRequest(
                        request_id=f"pair-{source.fingerprint()}",
                        instruction=metadata["prompt"],
                        current=writer.observation(source, arrays["query_images"][row]),
                        references=tuple(references),
                        source_fingerprint=source_manifest["fingerprint"],
                    )
                    stream.write(json.dumps(request.to_dict(), ensure_ascii=False, sort_keys=True) + "\n")
                    pair_count += 1
        (directory / "source").mkdir()
        (directory / "source" / "manifest.json").write_bytes(raw_manifest)
        manifest = PairManifest(
            source_cache_manifest=ArtifactRef(
                name="retrieval_cache", uri="source/manifest.json", sha256=hashlib.sha256(raw_manifest).hexdigest()
            ),
            source_fingerprint=source_manifest["fingerprint"],
            selection=selection,
            partition=partition,
            pairs=ArtifactRef(name="pairs", uri="pairs.jsonl", sha256=file_sha256(directory / "pairs.jsonl")),
            pair_count=pair_count,
            image_count=len(writer.files),
            image_encoder=f"Pillow/{pillow_version};PNG;RGB;compress_level=6",
        )
        manifest.save(directory / "manifest.json")
        if output_dir.exists():
            raise FileExistsError("Output directory appeared during export; choose a fresh destination")
        directory.rename(output_dir)
    return manifest


def resolve_artifact(bundle_dir: str | Path, uri: str) -> Path:
    """Resolve bundle-local artifact URIs, independent of the caller's cwd."""
    root = Path(bundle_dir).resolve()
    relative = Path(uri)
    if relative.is_absolute() or ".." in relative.parts or "\\" in uri:
        raise ValueError("Expected a bundle-relative artifact URI")
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Artifact URI escapes the bundle")
    return path


def read_pairs(bundle_dir: str | Path, *, verify_images: bool = True) -> tuple[PairManifest, list[ReasoningRequest]]:
    """Load a published bundle and verify provenance, counts and optional images."""
    root = Path(bundle_dir)
    manifest = PairManifest.load(root / "manifest.json")
    for artifact in (manifest.source_cache_manifest, manifest.pairs):
        if file_sha256(resolve_artifact(root, artifact.uri)) != artifact.sha256:
            raise ValueError(f"Bundle artifact checksum mismatch: {artifact.name}")
    _, source_manifest = _cache_manifest(resolve_artifact(root, manifest.source_cache_manifest.uri))
    if source_manifest["fingerprint"] != manifest.source_fingerprint:
        raise ValueError("Bundle source cache identity mismatch")
    requests, identities, images = [], set(), {}
    with resolve_artifact(root, manifest.pairs.uri).open(encoding="utf-8") as stream:
        for line in stream:
            request = ReasoningRequest.from_json(line)
            if request.request_id in identities or request.source_fingerprint != manifest.source_fingerprint:
                raise ValueError("Duplicate pair or mismatched source fingerprint")
            if len(request.references) != manifest.selection.top_k:
                raise ValueError("Pair reference count does not match top_k")
            for rank, ref in enumerate(request.references, start=1):
                if (
                    ref.role != "cross_episode_demo"
                    or ref.retrieval_rank != rank
                    or ref.retrieval_score is None
                    or ref.observation.source.dataset_id != request.current.source.dataset_id
                    or ref.observation.source.task_id != request.current.source.task_id
                ):
                    raise ValueError("Invalid task-scoped ranked pair reference")
            for observation in (request.current, *(ref.observation for ref in request.references)):
                if tuple(view.camera for view in observation.views) != CAMERAS:
                    raise ValueError("Pair camera order must be external, wrist")
                for view in observation.views:
                    image_identity = (view.sha256, view.width, view.height)
                    if view.uri in images:
                        if images[view.uri] != image_identity:
                            raise ValueError("Conflicting bundle image metadata")
                        continue
                    path = resolve_artifact(root, view.uri)
                    if verify_images:
                        if file_sha256(path) != view.sha256:
                            raise ValueError("Bundle image checksum mismatch")
                        with Image.open(path) as image:
                            if image.format != "PNG" or image.mode != "RGB" or image.size != (view.width, view.height):
                                raise ValueError("Bundle image format/dimensions mismatch")
                            image.verify()
                    images[view.uri] = image_identity
            requests.append(request)
            identities.add(request.request_id)
    if len(requests) != manifest.pair_count or len(images) != manifest.image_count:
        raise ValueError("Bundle pair/image counts do not match manifest")
    return manifest, requests
