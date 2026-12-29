import dataclasses
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from openpi.reasoning.contracts import ReasoningRequest
from openpi.reasoning.pairs import PairSelection
from openpi.reasoning.pairs import export_pairs
from openpi.reasoning.pairs import file_sha256
from openpi.reasoning.pairs import read_pairs
from openpi.reasoning.pairs import resolve_artifact


@pytest.fixture
def cache_dir(tmp_path):
    directory = tmp_path / "cache"
    directory.mkdir()
    entries = []
    for ordinal, (task, episode) in enumerate(((0, 0), (0, 1), (1, 2))):
        query = {"dataset_id": "test/libero", "task_id": task, "episode_id": episode}
        metadata = {
            "schema_version": 1,
            "kind": "pi05_dataset_retrieval",
            "fingerprint": hashlib.sha256(b"source-cache").hexdigest(),
            "query_episode": query,
            "prompt": f"task {task}",
            "partition": "evaluation",
            "effective_top_k": 2,
            "memory_candidates": 64,
            "excluded_query_episode": True,
            "candidate_sources": [
                {"episode": {**query, "episode_id": episode + 10 + index}, "frame_id": index + 1} for index in range(3)
            ],
        }
        # Non-square, non-uniform images make accidental rotations/transposes
        # visible. Candidate memory IDs deliberately differ from NPZ row IDs.
        pixels = np.arange(3 * 2 * 8 * 11 * 3).reshape(3, 2, 8, 11, 3)
        path = directory / f"episode_{ordinal:06d}.npz"
        np.savez_compressed(
            path,
            metadata_json=np.array(json.dumps(metadata)),
            frame_indices=np.array([0, 5, 10]),
            candidate_indices=np.array([31, 4, 17]),
            topk_indices=np.array([[17, 4], [4, 31], [17, 31]]),
            topk_scores=np.array([[0.9, 0.8], [0.8, 0.7], [0.7, 0.6]], dtype=np.float32),
            query_images=((pixels + ordinal * 29) % 256).astype(np.uint8),
            candidate_images=((pixels + ordinal * 31 + 70) % 256).astype(np.uint8),
            # Accessing these arrays with allow_pickle=False would fail. They
            # establish that the exporter does not even deserialize targets.
            query_actions=np.array([{"must_not_read": "query targets"}], dtype=object),
            candidate_actions=np.array([{"must_not_read": "demo targets"}], dtype=object),
        )
        entries.append(
            {
                "ordinal": ordinal,
                "episode": query,
                "file": path.name,
                "sha256": file_sha256(path),
                "queries": 3,
                "prompt": metadata["prompt"],
            }
        )
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pi05_dataset_retrieval",
                "status": "complete",
                "fingerprint": metadata["fingerprint"],
                "episodes": [entry["episode"] for entry in entries],
                "entries": entries,
            }
        )
    )
    return directory


def _rewrite_snapshot(cache_dir, mutate, ordinal=0):
    manifest_path = cache_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["entries"][ordinal]
    path = cache_dir / entry["file"]
    with np.load(path, allow_pickle=False) as cache:
        arrays = {name: cache[name] for name in cache.files if name not in ("query_actions", "candidate_actions")}
    metadata = json.loads(arrays["metadata_json"].item())
    mutate(arrays, metadata)
    arrays["metadata_json"] = np.array(json.dumps(metadata))
    np.savez_compressed(path, **arrays)
    entry["sha256"] = file_sha256(path)
    manifest_path.write_text(json.dumps(manifest))


def test_top1_mapping_pixel_identity_and_target_exclusion(cache_dir, tmp_path):
    output = tmp_path / "pairs"
    exported = export_pairs(cache_dir, output)
    manifest, requests = read_pairs(output)
    assert manifest == exported
    assert manifest.pair_count == 9
    assert manifest.selection == PairSelection()
    assert manifest.partition == "evaluation"
    assert manifest.image_count == len(list((output / "images").glob("*.png")))
    assert (output / "source" / "manifest.json").read_bytes() == (cache_dir / "manifest.json").read_bytes()
    for ordinal in range(3):
        with np.load(cache_dir / f"episode_{ordinal:06d}.npz", allow_pickle=False) as cache:
            metadata = json.loads(cache["metadata_json"].item())
            for row, request in enumerate(requests[ordinal * 3 : (ordinal + 1) * 3]):
                candidate_row = {17: 2, 4: 1}[int(cache["topk_indices"][row, 0])]
                reference = request.references[0]
                assert request.current.source.frame_id == int(cache["frame_indices"][row])
                assert request.instruction == metadata["prompt"]
                assert (
                    reference.observation.source.episode_id
                    == metadata["candidate_sources"][candidate_row]["episode"]["episode_id"]
                )
                assert reference.observation.source.frame_id == metadata["candidate_sources"][candidate_row]["frame_id"]
                assert reference.retrieval_rank == 1
                assert reference.retrieval_score == float(cache["topk_scores"][row, 0])
                for observation, expected in (
                    (request.current, cache["query_images"][row]),
                    (reference.observation, cache["candidate_images"][candidate_row]),
                ):
                    assert [view.camera for view in observation.views] == ["external", "wrist"]
                    for camera_index, view in enumerate(observation.views):
                        path = resolve_artifact(output, view.uri)
                        assert file_sha256(path) == view.sha256
                        assert (view.width, view.height) == (11, 8)
                        with Image.open(path) as image:
                            np.testing.assert_array_equal(np.asarray(image), expected[camera_index])
    assert all(len(request.references) == 1 for request in requests)
    assert all(not Path(view.uri).is_absolute() for request in requests for view in request.current.views)
    serialized = (output / "pairs.jsonl").read_text()
    assert "query_actions" not in serialized
    assert "candidate_actions" not in serialized
    assert "must_not_read" not in serialized
    assert "phase" not in serialized


def test_filters_stride_limit_topk_and_portable_loading(cache_dir, tmp_path):
    output = tmp_path / "pairs"
    selection = PairSelection(
        dataset_ids=("test/libero",), task_ids=(0,), query_stride=2, max_queries_per_episode=2, top_k=2
    )
    export_pairs(cache_dir, output, selection=selection)
    relocated = tmp_path / "relocated"
    shutil.copytree(output, relocated)
    manifest, requests = read_pairs(relocated)
    assert manifest.pair_count == 4
    assert [request.current.source.episode_id for request in requests] == [0, 0, 1, 1]
    assert [request.current.source.frame_id for request in requests] == [0, 10, 0, 10]
    assert all([ref.retrieval_rank for ref in request.references] == [1, 2] for request in requests)
    assert all(
        resolve_artifact(relocated, view.uri).is_file() for request in requests for view in request.current.views
    )


def test_export_is_deterministic_and_deduplicates_repeated_references(cache_dir, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    assert export_pairs(cache_dir, first) == export_pairs(cache_dir, second)
    assert (first / "pairs.jsonl").read_bytes() == (second / "pairs.jsonl").read_bytes()
    manifest, requests = read_pairs(first)
    assert manifest.image_count < manifest.pair_count * 4
    assert requests[0].references[0].observation == requests[2].references[0].observation


@pytest.mark.parametrize(
    "selection",
    [
        PairSelection(task_ids=(99,)),
        PairSelection(task_ids=(0, 99)),
        PairSelection(episode_ids=(99,)),
        PairSelection(dataset_ids=("absent",)),
    ],
)
def test_unmatched_filters_fail_without_publishing(cache_dir, tmp_path, selection):
    with pytest.raises(ValueError, match="match"):
        export_pairs(cache_dir, tmp_path / "pairs", selection=selection)
    assert not (tmp_path / "pairs").exists()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"top_k": 0},
        {"top_k": True},
        {"query_stride": 0},
        {"max_queries_per_episode": 0},
        {"task_ids": (-1,)},
        {"task_ids": (0, 0)},
        {"dataset_ids": (" ",)},
    ],
)
def test_invalid_selection(kwargs):
    with pytest.raises(ValueError, match="positive|top_k|filters"):
        PairSelection(**kwargs)


@pytest.mark.parametrize(
    "corruption",
    [
        "checksum",
        "rank",
        "duplicate_rank",
        "score_order",
        "nan_score",
        "frames",
        "unsigned_frames",
        "camera",
        "pixels",
        "task",
        "same_episode",
        "duplicate_source",
        "fingerprint",
        "instruction",
        "exclusion",
        "version",
        "missing_array",
    ],
)
def test_bad_source_snapshots_are_rejected_and_no_partial_bundle_is_published(cache_dir, tmp_path, corruption):
    def mutate(arrays, metadata):
        if corruption == "rank":
            arrays["topk_indices"][0, 0] = 999
        elif corruption == "duplicate_rank":
            arrays["topk_indices"][0, 1] = arrays["topk_indices"][0, 0]
        elif corruption == "score_order":
            arrays["topk_scores"][0] = [0.1, 0.9]
        elif corruption == "nan_score":
            arrays["topk_scores"][0, 0] = np.nan
        elif corruption == "frames":
            arrays["frame_indices"][1] = 0
        elif corruption == "unsigned_frames":
            arrays["frame_indices"] = np.array([0, 10, 5], dtype=np.uint32)
        elif corruption == "camera":
            arrays["query_images"] = arrays["query_images"][:, :1]
        elif corruption == "pixels":
            arrays["candidate_images"] = arrays["candidate_images"].astype(np.float32)
        elif corruption == "task":
            metadata["candidate_sources"][0]["episode"]["task_id"] = 1
        elif corruption == "same_episode":
            metadata["candidate_sources"][0]["episode"] = metadata["query_episode"]
        elif corruption == "duplicate_source":
            metadata["candidate_sources"][1] = metadata["candidate_sources"][0]
        elif corruption == "fingerprint":
            metadata["fingerprint"] = "changed"
        elif corruption == "instruction":
            metadata["prompt"] = "another task"
        elif corruption == "exclusion":
            metadata["excluded_query_episode"] = False
        elif corruption == "version":
            metadata["schema_version"] = True
        elif corruption == "missing_array":
            del arrays["candidate_images"]

    if corruption == "checksum":
        path = cache_dir / "episode_000000.npz"
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        _rewrite_snapshot(cache_dir, mutate)
    with pytest.raises(
        ValueError, match="checksum|ranking|RGB|task scope|candidate source|snapshot|version-1|missing reasoning"
    ):
        export_pairs(cache_dir, tmp_path / "pairs")
    assert not (tmp_path / "pairs").exists()
    assert not list(tmp_path.glob(".pairs-*"))


def test_conflicting_pixels_for_same_source_across_episodes_are_rejected(cache_dir, tmp_path):
    with np.load(cache_dir / "episode_000000.npz", allow_pickle=False) as cache:
        source = json.loads(cache["metadata_json"].item())["candidate_sources"][2]

    def mutate(arrays, metadata):
        metadata["candidate_sources"][2] = source

    _rewrite_snapshot(cache_dir, mutate, ordinal=1)
    with pytest.raises(ValueError, match="Conflicting pixels"):
        export_pairs(cache_dir, tmp_path / "pairs")
    assert not (tmp_path / "pairs").exists()


@pytest.mark.parametrize("change", ["running", "filename", "duplicate", "count", "missing_entry"])
def test_incomplete_or_invalid_source_manifest(cache_dir, tmp_path, change):
    path = cache_dir / "manifest.json"
    manifest = json.loads(path.read_text())
    if change == "running":
        manifest["status"] = "running"
    elif change == "filename":
        manifest["entries"][0]["file"] = "../episode_000000.npz"
    elif change == "duplicate":
        manifest["entries"].append(manifest["entries"][0])
    elif change == "missing_entry":
        manifest["entries"].pop()
    else:
        manifest["entries"][0]["queries"] = 99
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="complete|filename|Duplicate|ranking|episode plan"):
        export_pairs(cache_dir, tmp_path / "pairs")


def test_topk_beyond_cached_ranking_and_mixed_partitions_are_rejected(cache_dir, tmp_path):
    with pytest.raises(ValueError, match="exceeds the cached ranking"):
        export_pairs(cache_dir, tmp_path / "pairs", selection=PairSelection(top_k=3))

    def mutate(arrays, metadata):
        metadata["partition"] = "train"

    _rewrite_snapshot(cache_dir, mutate, ordinal=1)
    with pytest.raises(ValueError, match="mix train and evaluation"):
        export_pairs(cache_dir, tmp_path / "pairs")


def test_existing_outputs_are_never_overwritten(cache_dir, tmp_path):
    destination = tmp_path / "pairs"
    destination.mkdir()
    sentinel = destination / "keep.txt"
    sentinel.write_text("review in progress")
    with pytest.raises(FileExistsError, match="fresh output"):
        export_pairs(cache_dir, destination)
    assert sentinel.read_text() == "review in progress"


@pytest.mark.parametrize("artifact", ["pairs", "source", "image"])
def test_bundle_checksums(cache_dir, tmp_path, artifact):
    output = tmp_path / "pairs"
    export_pairs(cache_dir, output)
    if artifact == "pairs":
        path = output / "pairs.jsonl"
    elif artifact == "source":
        path = output / "source" / "manifest.json"
    else:
        path = next((output / "images").glob("*.png"))
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        read_pairs(output)


def test_bundle_counts_and_request_schema_are_checked(cache_dir, tmp_path):
    output = tmp_path / "pairs"
    manifest = export_pairs(cache_dir, output)
    dataclasses.replace(manifest, pair_count=99).save(output / "manifest.json")
    with pytest.raises(ValueError, match="counts"):
        read_pairs(output)
    lines = (output / "pairs.jsonl").read_text().splitlines()
    value = json.loads(lines[0])
    value["query_actions"] = ["not evidence"]
    lines[0] = json.dumps(value)
    (output / "pairs.jsonl").write_text("\n".join(lines) + "\n")
    updated = dataclasses.replace(
        manifest, pairs=dataclasses.replace(manifest.pairs, sha256=file_sha256(output / "pairs.jsonl"))
    )
    updated.save(output / "manifest.json")
    with pytest.raises(ValueError, match="unknown fields"):
        read_pairs(output)


@pytest.mark.parametrize("uri", ["../outside.png", "/tmp/outside.png", "images\\outside.png"])
def test_artifact_paths_cannot_escape_bundle(tmp_path, uri):
    with pytest.raises(ValueError, match="bundle-relative"):
        resolve_artifact(tmp_path, uri)


def test_cli_exports_filtered_pairs_without_model_dependencies(cache_dir, tmp_path):
    repo = Path(__file__).resolve().parents[3]
    output = tmp_path / "cli-pairs"
    script = repo / "scripts" / "reasoning" / "export_pairs.py"
    code = (
        "import runpy, sys; "
        f"sys.path.insert(0, {str(repo / 'src')!r}); "
        f"sys.argv = {[str(script), '--cache-dir', str(cache_dir), '--output-dir', str(output), '--task-ids', '0', '--episode-ids', '1', '--max-queries-per-episode', '1']!r}; "
        f"runpy.run_path({str(script)!r}, run_name='__main__'); "
        "assert not {'torch', 'jax', 'openpi.rag.data', 'streamlit'} & sys.modules.keys()"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(result.stdout)["pairs"] == 1
    manifest, requests = read_pairs(output)
    assert manifest.pair_count == 1
    assert requests[0].current.source.episode_id == 1
    assert ReasoningRequest.from_json(requests[0].to_json()) == requests[0]
