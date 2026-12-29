"""Versioned, task-scoped demonstration memory with lazy feature loading."""

from collections.abc import Sequence
import dataclasses
import hashlib
import json
import pathlib
import random

from safetensors import safe_open
import torch
import torch.nn.functional as F  # noqa: N812

from openpi.rag.data import EpisodeRef
from openpi.rag.data import LiberoDataset
from openpi.rag.data import Partition
from openpi.rag.data import SampleId
from openpi.rag.data import SplitManifest


def file_sha256(path: str | pathlib.Path) -> str:
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


@dataclasses.dataclass(frozen=True)
class MemoryIdentity:
    snapshot_id: str
    base_weights_sha256: str
    retriever_weights_sha256: str
    retriever_config_sha256: str
    norm_stats_sha256: str
    split_sha256: str
    model_config_sha256: str
    preprocessing_sha256: str
    action_horizon: int
    action_dim: int
    prefix_dim: int
    key_dim: int
    representation: str = "pi05_pre_llm"

    def __post_init__(self):
        if not self.snapshot_id or self.representation != "pi05_pre_llm":
            raise ValueError("Expected an identified pi05_pre_llm snapshot")
        if min(self.action_horizon, self.prefix_dim, self.key_dim) < 1 or self.action_dim != 32:
            raise ValueError("Invalid memory dimensions/horizon")
        for field in dataclasses.fields(self):
            if field.name.endswith("_sha256"):
                digest = getattr(self, field.name)
                if len(digest) != 64 or any(char not in "0123456789abcdef" for char in digest):
                    raise ValueError(f"Invalid SHA-256 identity: {field.name}")

    def require(self, expected: "MemoryIdentity") -> None:
        mismatches = [
            field.name
            for field in dataclasses.fields(self)
            if getattr(self, field.name) != getattr(expected, field.name)
        ]
        if mismatches:
            raise ValueError(f"Incompatible memory identity: {', '.join(mismatches)}")


@dataclasses.dataclass(frozen=True)
class SupportManifest:
    partition: Partition
    episodes: tuple[EpisodeRef, ...]
    frame_stride: int = 4
    seed: int = 0

    def __post_init__(self):
        if self.partition not in ("train", "evaluation") or not self.episodes or self.frame_stride < 1:
            raise ValueError("Expected a nonempty support selection, valid partition and positive frame_stride")
        if len({(ep.dataset_id, ep.episode_id) for ep in self.episodes}) != len(self.episodes):
            raise ValueError("Duplicate support episode")

    def save(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"schema_version": 1, **dataclasses.asdict(self)}, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "SupportManifest":
        value = json.loads(pathlib.Path(path).read_text())
        if value.pop("schema_version") != 1:
            raise ValueError("Unsupported support manifest schema")
        value["episodes"] = tuple(EpisodeRef(**ep) for ep in value["episodes"])
        return cls(**value)


def validate_datasets(datasets: Sequence[LiberoDataset]) -> SplitManifest:
    if not datasets or len({dataset.dataset_id for dataset in datasets}) != len(datasets):
        raise ValueError("Supply nonempty datasets with unique dataset IDs")
    manifest, partition = datasets[0].manifest, datasets[0].partition
    if any(dataset.manifest != manifest or dataset.partition != partition for dataset in datasets):
        raise ValueError("Memory datasets must share one split and partition")
    if {ep for dataset in datasets for ep in dataset.episodes} != set(getattr(manifest, partition)):
        raise ValueError("Supply every dataset in the selected partition exactly once")
    return manifest


def validate_support(support: SupportManifest, datasets: Sequence[LiberoDataset]) -> None:
    manifest = validate_datasets(datasets)
    if support.partition != datasets[0].partition:
        raise ValueError("Support partition does not match datasets")
    allowed = set(getattr(manifest, support.partition))
    if not set(support.episodes) <= allowed:
        raise ValueError("Support episodes must belong to the selected split partition")
    groups = {(ep.dataset_id, ep.task_id) for ep in allowed}
    if {(ep.dataset_id, ep.task_id) for ep in support.episodes} != groups:
        raise ValueError("Support selection must cover every task in the partition")
    if support.partition == "train":
        for task in groups:
            if sum((ep.dataset_id, ep.task_id) == task for ep in support.episodes) < 2:
                raise ValueError("Train memory needs at least two support episodes per task for episode exclusion")


def select_support(
    datasets: Sequence[LiberoDataset], *, num_trajs_per_task: int = 3, frame_stride: int = 4, seed: int = 0
) -> SupportManifest:
    """Seeded random trajectories per task, followed by fixed frame stride, as RA-VLA."""
    manifest = validate_datasets(datasets)
    if num_trajs_per_task < 1:
        raise ValueError("num_trajs_per_task must be positive")
    groups = {}
    for ep in getattr(manifest, datasets[0].partition):
        groups.setdefault((ep.dataset_id, ep.task_id), []).append(ep)
    rng = random.Random(seed)
    selected = []
    for task, episodes in sorted(groups.items()):
        if len(episodes) < num_trajs_per_task:
            raise ValueError(f"Task {task} has fewer than {num_trajs_per_task} support demonstrations")
        selected.extend(
            sorted(
                rng.sample(sorted(episodes, key=lambda ep: ep.episode_id), num_trajs_per_task),
                key=lambda ep: ep.episode_id,
            )
        )
    support = SupportManifest(datasets[0].partition, tuple(selected), frame_stride, seed)
    validate_support(support, datasets)
    return support


@dataclasses.dataclass(frozen=True)
class RawObservationRef:
    """Resolve this frame through LiberoDataset using the recorded split and stats."""

    source: SampleId
    dataset_root: str
    prompt: str


@dataclasses.dataclass(frozen=True)
class DemoContextBatch:
    prefix_embeddings: torch.Tensor  # [batch, k, tokens, prefix_dim], right-padded
    token_mask: torch.Tensor
    actions: torch.Tensor  # [batch, k, horizon, 32]
    action_mask: torch.Tensor
    keys: torch.Tensor
    scores: torch.Tensor
    references: tuple[tuple[RawObservationRef, ...], ...]

    def to(self, device: str | torch.device) -> "DemoContextBatch":
        return dataclasses.replace(
            self,
            **{
                field.name: getattr(self, field.name).to(device)
                for field in dataclasses.fields(self)
                if field.name != "references"
            },
        )


class DemonstrationMemory:
    """Keys stay on CPU; only selected prefix/action rows are read from task shards."""

    def __init__(
        self, directory: pathlib.Path, metadata: dict, identity: MemoryIdentity, support: SupportManifest, tasks: dict
    ):
        self.directory, self.metadata, self.identity, self.support = directory, metadata, identity, support
        self._tasks = tasks

    @classmethod
    def load(
        cls,
        directory: str | pathlib.Path,
        *,
        expected_identity: MemoryIdentity | None = None,
        expected_partition: Partition | None = None,
        verify_hashes: bool = True,
    ) -> "DemonstrationMemory":
        directory = pathlib.Path(directory)
        metadata = json.loads((directory / "memory.json").read_text())
        if metadata["schema_version"] != 1:
            raise ValueError("Unsupported memory schema")
        identity = MemoryIdentity(**metadata["identity"])
        if json_sha256(metadata["model_config"]) != identity.model_config_sha256:
            raise ValueError("Memory model configuration identity mismatch")
        if json_sha256(metadata["preprocessing"]) != identity.preprocessing_sha256:
            raise ValueError("Memory preprocessing identity mismatch")
        if expected_identity is not None:
            identity.require(expected_identity)
        support = SupportManifest.load(directory / "support.json")
        manifest = SplitManifest.load(directory / "split.json")
        if metadata["partition"] != support.partition or (
            expected_partition is not None and support.partition != expected_partition
        ):
            raise ValueError("Incompatible memory partition")
        if not set(support.episodes) <= set(getattr(manifest, support.partition)):
            raise ValueError("Support episodes are outside the memory partition")
        if set(metadata["artifact_sha256"]) != {"norm_stats.json", "split.json", "support.json"}:
            raise ValueError("Missing memory artifact identity")
        for name, digest in metadata["artifact_sha256"].items():
            if name not in ("norm_stats.json", "split.json", "support.json"):
                raise ValueError("Unknown memory artifact")
            if file_sha256(directory / name) != digest:
                raise ValueError(f"Memory artifact hash mismatch: {name}")
        if (
            metadata["artifact_sha256"].get("norm_stats.json") != identity.norm_stats_sha256
            or metadata["artifact_sha256"].get("split.json") != identity.split_sha256
        ):
            raise ValueError("Memory normalization/split identity mismatch")
        tasks, seen = {}, set()
        for record in metadata["tasks"]:
            task = (record["dataset_id"], record["task_id"])
            if task in tasks:
                raise ValueError("Duplicate task shard")
            filename = record["file"]
            if pathlib.Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError("Invalid task shard filename")
            path = directory / filename
            if verify_hashes and file_sha256(path) != record["sha256"]:
                raise ValueError(f"Memory shard hash mismatch: {filename}")
            sources = tuple(SampleId(EpisodeRef(**row["episode"]), row["frame_id"]) for row in record["sources"])
            if not sources or len(sources) != record["entries"]:
                raise ValueError("Invalid task shard entry count")
            for source in sources:
                if (
                    source in seen
                    or source.episode not in support.episodes
                    or (source.episode.dataset_id, source.episode.task_id) != task
                    or source.frame_id % support.frame_stride
                ):
                    raise ValueError("Invalid or duplicate memory source")
                seen.add(source)
            expected_sources = {
                SampleId(ep, frame)
                for ep in support.episodes
                if (ep.dataset_id, ep.task_id) == task
                for frame in range(0, record["episode_lengths"][str(ep.episode_id)], support.frame_stride)
            }
            if set(sources) != expected_sources:
                raise ValueError("Memory frames do not match the selected support episodes/stride")
            with safe_open(path, framework="pt", device="cpu") as shard:
                keys = shard.get_tensor("keys")
                shapes = {key: shard.get_slice(key).get_shape() for key in shard.keys()}  # noqa: SIM118
                n = len(sources)
                prefix_shape = shapes.get("prefix_embeddings", [])
                if (
                    len(prefix_shape) != 3
                    or prefix_shape[0] != n
                    or prefix_shape[1] < 1
                    or prefix_shape[2] != identity.prefix_dim
                    or shapes.get("token_mask") != prefix_shape[:2]
                    or shapes.get("actions") != [n, identity.action_horizon, identity.action_dim]
                    or shapes.get("action_mask") != shapes["actions"]
                    or shard.get_slice("token_mask").get_dtype() != "BOOL"
                    or shard.get_slice("action_mask").get_dtype() != "BOOL"
                ):
                    raise ValueError("Memory shard shape/horizon mismatch")
                if (
                    keys.shape != (n, identity.key_dim)
                    or not torch.isfinite(keys).all()
                    or not torch.allclose(keys.norm(dim=-1), torch.ones(n), atol=1e-4, rtol=1e-4)
                ):
                    raise ValueError("Expected finite, normalized memory keys")
                action_mask = shard.get_tensor("action_mask")
                remaining = torch.tensor(
                    [record["episode_lengths"][str(source.episode.episode_id)] - source.frame_id for source in sources]
                )
                expected_mask = torch.zeros_like(action_mask)
                expected_mask[..., :7] = (torch.arange(identity.action_horizon)[None] < remaining[:, None])[..., None]
                if not torch.equal(action_mask, expected_mask):
                    raise ValueError("Memory terminal action padding mismatch")
            tasks[task] = {**record, "sources": sources, "keys": keys}
        if set(tasks) != {(ep.dataset_id, ep.task_id) for ep in support.episodes}:
            raise ValueError("Missing memory task shard")
        if sum(len(record["sources"]) for record in tasks.values()) != metadata["total_entries"]:
            raise ValueError("Memory total entry count mismatch")
        if {source.episode for source in seen} != set(support.episodes):
            raise ValueError("Missing selected support episode frames")
        return cls(directory, metadata, identity, support, tasks)

    @torch.no_grad()
    def retrieve(
        self,
        queries: torch.Tensor,
        tasks: Sequence[tuple[str, int]],
        *,
        k: int = 1,
        exclude_episodes: Sequence[EpisodeRef | None] | None = None,
    ) -> DemoContextBatch:
        selections = self.rank(queries, tasks, k=k, exclude_episodes=exclude_episodes)
        return self._gather_context(selections).to(queries.device)

    @torch.no_grad()
    def rank(
        self,
        queries: torch.Tensor,
        tasks: Sequence[tuple[str, int]],
        *,
        k: int = 1,
        exclude_episodes: Sequence[EpisodeRef | None] | None = None,
    ) -> list[tuple[tuple[str, int], list[int], torch.Tensor]]:
        """Return task-local indices and CPU scores without reading prefix/action rows.

        Both policy retrieval and offline diagnostics use this exact stable ranking
        and episode-exclusion path. Diagnostic K is independent of actor capacity.
        """
        if (
            queries.ndim != 2
            or queries.shape != (len(tasks), self.identity.key_dim)
            or not len(tasks)
            or not torch.isfinite(queries).all()
            or (queries.norm(dim=-1) == 0).any()
            or k < 1
        ):
            raise ValueError("Expected nonempty finite nonzero query keys, matching tasks and positive k")
        if exclude_episodes is None:
            if self.support.partition == "train":
                raise ValueError("Train retrieval requires explicit query episodes for exclusion")
            exclude_episodes = [None] * len(tasks)
        if len(exclude_episodes) != len(tasks) or (
            self.support.partition == "train" and any(ep is None for ep in exclude_episodes)
        ):
            raise ValueError("Supply one query episode per train query")
        queries_cpu = F.normalize(queries.detach().float().cpu(), dim=-1)
        selections = []
        for query, task, excluded in zip(queries_cpu, tasks, exclude_episodes, strict=True):
            if task not in self._tasks:
                raise ValueError(f"No memory for task {task}")
            if excluded is not None and (excluded.dataset_id, excluded.task_id) != task:
                raise ValueError("Excluded query episode must match the query task")
            record = self._tasks[task]
            candidates = torch.tensor(
                [i for i, source in enumerate(record["sources"]) if source.episode != excluded], dtype=torch.long
            )
            if len(candidates) < k:
                raise ValueError(f"Task {task} has only {len(candidates)} candidates after episode exclusion; need {k}")
            similarity = record["keys"][candidates].float() @ query
            order = torch.argsort(similarity, descending=True, stable=True)[:k]
            indices = candidates[order].tolist()
            selections.append((task, indices, similarity[order]))
        return selections

    @property
    def task_keys(self) -> tuple[tuple[str, int], ...]:
        return tuple(sorted(self._tasks))

    def sample_context(self, tasks: Sequence[tuple[str, int]], *, k: int = 1, rng: random.Random) -> DemoContextBatch:
        """Sample unrelated contexts for adherence, without pretending they are retrieval queries.

        Callers choose tasks different from their query tasks. This API does not
        implement query episode exclusion; positive training contexts use retrieve().
        """
        if not tasks or k < 1:
            raise ValueError("Supply nonempty tasks and positive k")
        selections = []
        for task in tasks:
            if task not in self._tasks or len(self._tasks[task]["sources"]) < k:
                raise ValueError(f"Insufficient memory entries for task {task}")
            indices = rng.sample(range(len(self._tasks[task]["sources"])), k)
            selections.append((task, indices, torch.zeros(k)))
        return self._gather_context(selections)

    def _gather_context(self, selections) -> DemoContextBatch:
        rows, scores, references = [], [], []
        k = len(selections[0][1])
        for task, indices, similarity in selections:
            record = self._tasks[task]
            with safe_open(self.directory / record["file"], framework="pt", device="cpu") as shard:
                rows.extend(
                    {
                        key: shard.get_slice(key)[index : index + 1].squeeze(0).clone()
                        for key in ("prefix_embeddings", "token_mask", "actions", "action_mask", "keys")
                    }
                    for index in indices
                )
            scores.append(similarity)
            references.append(
                tuple(
                    RawObservationRef(record["sources"][index], record["dataset_root"], record["prompt"])
                    for index in indices
                )
            )
        max_tokens = max(row["prefix_embeddings"].shape[0] for row in rows)
        prefixes = torch.stack(
            [F.pad(row["prefix_embeddings"], (0, 0, 0, max_tokens - len(row["token_mask"]))) for row in rows]
        )
        masks = torch.stack([F.pad(row["token_mask"], (0, max_tokens - len(row["token_mask"]))) for row in rows])
        if masks.dtype != torch.bool or not masks.any(dim=-1).all():
            raise ValueError("Invalid memory token masks")
        tensors = {
            key: torch.stack([row[key] for row in rows]).unflatten(0, (len(selections), k))
            for key in ("actions", "action_mask", "keys")
        }
        if (
            tensors["action_mask"].dtype != torch.bool
            or tensors["action_mask"][..., 7:].any()
            or not torch.isfinite(tensors["actions"]).all()
            or not torch.isfinite(prefixes.masked_select(masks[..., None])).all()
        ):
            raise ValueError("Invalid cached actions, masks or prefix values")
        return DemoContextBatch(
            prefixes.unflatten(0, (len(selections), k)),
            masks.unflatten(0, (len(selections), k)),
            scores=torch.stack(scores),
            references=tuple(references),
            **tensors,
        )
