"""Export dataset queries and their ranked demonstrations for a CPU-only viewer."""

import dataclasses
import gc
import json
import logging
from pathlib import Path

from filelock import FileLock
import numpy as np
from safetensors import safe_open
import torch

from openpi.models.pi0_config import Pi0Config
from openpi.rag.data import EpisodeRef
from openpi.rag.data import LiberoDataset
from openpi.rag.data import SplitManifest
from openpi.rag.data import collate_samples
from openpi.rag.data import load_norm_stats
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import file_sha256
from openpi.rag.memory import json_sha256
from openpi.rag.retriever import ActionAwareRetriever
from openpi.training import config

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ArgsConfig:
    retriever_path: Path
    memory_path: Path
    output_dir: Path
    pretrained_model_path: Path = Path("checkpoints/pi05_base_pytorch")
    dataset_ids: tuple[str, ...] = ()
    task_ids: tuple[int, ...] = ()
    episode_ids: tuple[int, ...] = ()
    top_k: int = 10
    frame_stride: int = 5
    max_episodes_per_task: int | None = 1
    max_queries_per_episode: int | None = None
    include_support_queries: bool = False
    batch_size: int = 1
    device: str = "auto"
    gpu_memory_limit_gib: float = 8.0
    dry_run: bool = False

    def __post_init__(self):
        if min(self.top_k, self.frame_stride, self.batch_size) < 1:
            raise ValueError("top_k, frame_stride and batch_size must be positive")
        if any(v is not None and v < 1 for v in (self.max_episodes_per_task, self.max_queries_per_episode)):
            raise ValueError("Episode/query limits must be positive")
        if not np.isfinite(self.gpu_memory_limit_gib) or self.gpu_memory_limit_gib <= 0:
            raise ValueError("GPU memory limit must be finite and positive")


def _atomic_json(path: Path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_memory_datasets(memory: DemonstrationMemory) -> dict[str, LiberoDataset]:
    model = Pi0Config(**memory.metadata["model_config"])
    manifest = SplitManifest.load(memory.directory / "split.json")
    stats = load_norm_stats(memory.directory, manifest=manifest)
    result = {}
    for dataset_id in sorted({task[0] for task in memory.task_keys}):
        records = [r for r in memory.metadata["tasks"] if r["dataset_id"] == dataset_id]
        root = Path(records[0]["dataset_root"])
        hashes = {name: file_sha256(root / "meta" / name) for name in ("info.json", "episodes.jsonl", "tasks.jsonl")}
        if any(r["source_metadata_sha256"] != hashes or Path(r["dataset_root"]) != root for r in records):
            raise ValueError("Raw dataset metadata/root differs from the memory")
        cfg = config.LeRobotLiberoDataConfig(repo_id=dataset_id, assets=config.AssetsConfig(asset_id=".")).create(
            memory.directory, model
        )
        if cfg.use_quantile_norm != memory.metadata["preprocessing"]["use_quantile_norm"]:
            raise ValueError("Dataset normalization mode differs from the memory")
        dataset = LiberoDataset.from_lerobot(
            dataset_id=dataset_id,
            root=root,
            data_config=dataclasses.replace(cfg, norm_stats=stats),
            model_config=model,
            manifest=manifest,
            partition=memory.support.partition,
        )
        for record in records:
            if (
                record["dataset_schema"] != dataclasses.asdict(dataset.schema)
                or record["prompt"] != dataset.dataset.meta.tasks[record["task_id"]]
            ):
                raise ValueError("Raw dataset schema/instruction differs from the memory")
            for episode in memory.support.episodes:
                if (
                    episode.dataset_id == dataset_id
                    and episode.task_id == record["task_id"]
                    and len(dataset.episode_frames(episode)) != record["episode_lengths"][str(episode.episode_id)]
                ):
                    raise ValueError("Raw demonstration length differs from the memory")
        result[dataset_id] = dataset
    return result


def select_episodes(args: ArgsConfig, memory: DemonstrationMemory, datasets) -> list[EpisodeRef]:
    if set(args.dataset_ids) - datasets.keys():
        raise ValueError("Unknown dataset selection")
    tasks = [t for t in memory.task_keys if not args.dataset_ids or t[0] in args.dataset_ids]
    if set(args.task_ids) - {t[1] for t in tasks}:
        raise ValueError("Unknown task selection")
    selected = []
    for dataset_id, task_id in tasks:
        if args.task_ids and task_id not in args.task_ids:
            continue
        episodes = [
            ep
            for ep in datasets[dataset_id].episodes
            if ep.task_id == task_id
            and (not args.episode_ids or ep.episode_id in args.episode_ids)
            and (args.include_support_queries or ep not in memory.support.episodes)
        ]
        selected.extend(episodes[: args.max_episodes_per_task])
    if not selected or set(args.episode_ids) - {ep.episode_id for ep in selected}:
        raise ValueError("No matching queries (support episodes are excluded by default); check selection/limits")
    return selected


def sample_views(sample) -> np.ndarray:
    """Display the same resized, unaugmented RGB views supplied to the encoder."""
    views = []
    for name in ("base_0_rgb", "left_wrist_0_rgb"):
        pixels = np.asarray(sample.observation.images[name])
        if pixels.ndim != 3 or pixels.shape[-1] != 3 or not np.isfinite(pixels).all():
            raise ValueError("Expected finite HWC model images")
        views.append(np.rint(np.clip((pixels + 1) / 2, 0, 1) * 255).astype(np.uint8))
    return np.stack(views)


@torch.no_grad()
def export_episode(args, memory, dataset, episode, encoder, retriever, *, device, fingerprint) -> dict:
    task = (episode.dataset_id, episode.task_id)
    record = next(r for r in memory.metadata["tasks"] if (r["dataset_id"], r["task_id"]) == task)
    available = sum(row["episode"] != dataclasses.asdict(episode) for row in record["sources"])
    k = min(args.top_k, available)
    if k < 1:
        raise ValueError("No candidates remain after excluding the complete query episode")
    frames = list(dataset.episode_frames(episode))[:: args.frame_stride][: args.max_queries_per_episode]
    images, actions, masks, query_frames, keys, scores, indices = [], [], [], [], [], [], []
    for offset in range(0, len(frames), args.batch_size):
        samples = [dataset[index] for index in frames[offset : offset + args.batch_size]]
        batch = collate_samples(samples).to(device)
        query = retriever(encoder(batch.observation))
        ranking = memory.rank(query, [task] * len(samples), k=k, exclude_episodes=[episode] * len(samples))
        for sample, (_, selected, similarity) in zip(samples, ranking, strict=True):
            images.append(sample_views(sample))
            actions.append(sample.actions)
            masks.append(sample.action_mask)
            query_frames.append(sample.source.frame_id)
            indices.append(selected)
            scores.append(similarity.numpy())
        keys.extend(query.float().cpu().numpy())
    candidates, candidate_sources = candidate_snapshots(memory, dataset, record, indices)
    metadata = {
        "schema_version": 1,
        "kind": "pi05_dataset_retrieval",
        "fingerprint": fingerprint,
        "query_episode": dataclasses.asdict(episode),
        "prompt": record["prompt"],
        "partition": memory.support.partition,
        "requested_top_k": args.top_k,
        "effective_top_k": k,
        "excluded_query_episode": True,
        "memory_candidates": record["entries"],
        "candidate_sources": candidate_sources,
        "memory_identity": dataclasses.asdict(memory.identity),
        "action_space": "train-only quantile-normalized; first seven dimensions are physical, remaining dimensions padded",
        "is_original_retrieval_trace": False,
    }
    return {
        "metadata_json": np.array(json.dumps(metadata)),
        "frame_indices": np.asarray(query_frames, dtype=np.int64),
        "query_images": np.stack(images),
        "query_actions": np.stack(actions),
        "query_action_mask": np.stack(masks),
        "queries": np.stack(keys),
        "topk_indices": np.asarray(indices, dtype=np.int64),
        "topk_scores": np.stack(scores),
        **candidates,
    }


def candidate_snapshots(memory, dataset, record, indices):
    candidate_indices = sorted({index for row in indices for index in row})
    candidate_images, candidate_actions, candidate_masks, candidate_sources = [], [], [], []
    with safe_open(memory.directory / record["file"], framework="pt", device="cpu") as shard:
        for index in candidate_indices:
            source = record["sources"][index]
            ref = EpisodeRef(**source["episode"])
            sample = dataset[dataset.episode_frames(ref)[source["frame_id"]]]
            if dataclasses.asdict(sample.source) != source:
                raise ValueError("Raw demonstration frame identity mismatch")
            action = shard.get_slice("actions")[index].float().numpy()
            mask = shard.get_slice("action_mask")[index].numpy()
            if not np.array_equal(mask, sample.action_mask) or not np.allclose(
                action[mask], sample.actions[mask], rtol=1e-5, atol=1e-6
            ):
                raise ValueError("Raw demonstration actions differ from the memory")
            candidate_images.append(sample_views(sample))
            candidate_actions.append(np.where(mask, action, 0))
            candidate_masks.append(mask)
            candidate_sources.append(source)
    return {
        "candidate_indices": np.asarray(candidate_indices, dtype=np.int64),
        "candidate_images": np.stack(candidate_images),
        "candidate_actions": np.stack(candidate_actions),
        "candidate_action_mask": np.stack(candidate_masks),
    }, candidate_sources


def load_retrieval_models(args, memory, device):
    identity = memory.identity
    expected = {
        "model.safetensors": identity.retriever_weights_sha256,
        "config.json": identity.retriever_config_sha256,
        "norm_stats.json": identity.norm_stats_sha256,
        "split.json": identity.split_sha256,
    }
    for name, digest in expected.items():
        if file_sha256(args.retriever_path / name) != digest:
            raise ValueError(f"Retriever artifact mismatch: {name}")
    metadata = json.loads((args.retriever_path / "metadata.json").read_text())
    completed = json.loads((args.retriever_path / "completed.json").read_text())
    if (
        completed.get("optimizer_steps", 0) < 1
        or not completed.get("base_model_frozen")
        or completed.get("base_model_has_gradients")
        or metadata["snapshot_id"] != identity.snapshot_id
        or json_sha256(metadata["model_config"]) != identity.model_config_sha256
        or json_sha256({key: metadata[key] for key in ("preprocessing", "use_quantile_norm", "video_backend")})
        != identity.preprocessing_sha256
        or metadata["retriever_precision"] != "float32"
    ):
        raise ValueError("Retriever training/snapshot/preprocessing mismatch")
    if file_sha256(args.pretrained_model_path / "model.safetensors") != identity.base_weights_sha256:
        raise ValueError("Base checkpoint differs from the memory snapshot")
    if device.type == "cuda":
        limit = args.gpu_memory_limit_gib * 2**30
        total = torch.cuda.get_device_properties(device).total_memory
        if limit > total:
            raise ValueError("GPU memory limit exceeds device capacity")
        torch.cuda.set_per_process_memory_fraction(limit / total, device)
    logger.info("Loading original frozen retrieval encoder on %s; no RA policy checkpoint needed", device)
    encoder = FrozenPi05Encoder.from_checkpoint(
        args.pretrained_model_path,
        model_config=Pi0Config(**memory.metadata["model_config"]),
        snapshot_id=identity.snapshot_id,
        device=device,
    )
    retriever = ActionAwareRetriever.from_pretrained(args.retriever_path, device=device)
    retriever.requires_grad_(requires_grad=False).eval()
    gc.collect()
    return encoder, retriever


def run_export(args: ArgsConfig) -> dict:
    """Resume atomically published episode snapshots; never modify policy/training artifacts."""
    memory = DemonstrationMemory.load(args.memory_path)
    datasets = load_memory_datasets(memory)
    episodes = select_episodes(args, memory, datasets)
    settings = {
        name: getattr(args, name)
        for name in ("top_k", "frame_stride", "max_queries_per_episode", "include_support_queries", "batch_size")
    }
    signature = {
        "schema_version": 1,
        "kind": "pi05_dataset_retrieval",
        "memory_sha256": file_sha256(args.memory_path / "memory.json"),
        "settings": settings,
        "episodes": [dataclasses.asdict(ep) for ep in episodes],
    }
    fingerprint = json_sha256(signature)
    plan = {"episodes": len(episodes), "fingerprint": fingerprint, "output_dir": str(args.output_dir.resolve())}
    if args.dry_run:
        logger.info("Dry run: %s", plan)
        return plan
    device = (
        torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Select an available cpu/cuda device")
    args.output_dir.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(args.output_dir) + ".lock", timeout=0):
        args.output_dir.mkdir(exist_ok=True)
        path = args.output_dir / "manifest.json"
        manifest = {**signature, "fingerprint": fingerprint, "status": "running", "entries": []}
        if path.exists():
            manifest = json.loads(path.read_text())
            if manifest.get("fingerprint") != fingerprint:
                raise ValueError("Cache settings/source mismatch; choose a fresh --output-dir")
        elif any(args.output_dir.iterdir()):
            raise ValueError("Nonempty output without a cache manifest; choose a fresh --output-dir")
        _atomic_json(path, manifest)
        entries = {entry["ordinal"]: entry for entry in manifest["entries"]}
        encoder = retriever = None
        try:
            for ordinal, episode in enumerate(episodes):
                filename = f"episode_{ordinal:06d}.npz"
                destination = args.output_dir / filename
                if ordinal in entries:
                    if (
                        entries[ordinal]["episode"] != dataclasses.asdict(episode)
                        or entries[ordinal]["file"] != filename
                        or file_sha256(destination) != entries[ordinal]["sha256"]
                    ):
                        raise ValueError("Cached episode changed; choose a fresh --output-dir")
                    logger.info("Skipping completed %s", episode)
                    continue
                if encoder is None:
                    encoder, retriever = load_retrieval_models(args, memory, device)
                payload = export_episode(
                    args,
                    memory,
                    datasets[episode.dataset_id],
                    episode,
                    encoder,
                    retriever,
                    device=device,
                    fingerprint=fingerprint,
                )
                temporary = destination.with_suffix(".npz.tmp")
                with temporary.open("wb") as stream:
                    np.savez_compressed(stream, **payload)
                temporary.replace(destination)
                entries[ordinal] = {
                    "ordinal": ordinal,
                    "episode": dataclasses.asdict(episode),
                    "file": filename,
                    "sha256": file_sha256(destination),
                    "queries": len(payload["frame_indices"]),
                    "prompt": json.loads(payload["metadata_json"].item())["prompt"],
                }
                manifest["entries"] = [entries[i] for i in sorted(entries)]
                manifest["status"] = "running"
                _atomic_json(path, manifest)
                logger.info("Exported %s: %d queries", episode, entries[ordinal]["queries"])
            manifest["status"] = "complete"
            _atomic_json(path, manifest)
        finally:
            del encoder, retriever
    return {**plan, "queries": sum(e["queries"] for e in entries.values()), "status": "complete"}
