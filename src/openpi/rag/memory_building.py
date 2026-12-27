"""Workflow behind scripts/rag/2_build_memory.py, following RA-VLA's script split."""

from collections.abc import Sequence
import dataclasses
import gc
import hashlib
import json
import logging
import pathlib

import safetensors.torch
import torch
from torch.utils.data import DataLoader
from torch.utils.data import Subset

from openpi.models import pi0_config
from openpi.rag.data import LiberoDataset
from openpi.rag.data import Partition
from openpi.rag.data import SplitManifest
from openpi.rag.data import collate_samples
from openpi.rag.data import load_norm_stats
from openpi.rag.data import save_norm_stats
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import MemoryIdentity
from openpi.rag.memory import SupportManifest
from openpi.rag.memory import file_sha256
from openpi.rag.memory import json_sha256
from openpi.rag.memory import select_support
from openpi.rag.memory import validate_support
from openpi.rag.retriever import ActionAwareRetriever
from openpi.shared import normalize
from openpi.training import config

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ArgsConfig:
    retriever_path: pathlib.Path
    memory_path: pathlib.Path
    dataset_ids: tuple[str, ...]
    dataset_paths: tuple[pathlib.Path, ...]
    partition: Partition = "train"
    pretrained_model_path: pathlib.Path = pathlib.Path("checkpoints/pi05_base_pytorch")
    manifest_path: pathlib.Path | None = None
    norm_stats_path: pathlib.Path | None = None
    support_manifest_path: pathlib.Path | None = None
    config_name: str = "pi05_libero"
    num_trajs_per_task: int = 3
    frame_stride: int = 4
    seed: int = 0
    batch_size: int = 4
    num_workers: int = 0
    device: str = "auto"

    def __post_init__(self):
        if (
            self.partition not in ("train", "evaluation")
            or min(self.num_trajs_per_task, self.frame_stride, self.batch_size) < 1
            or self.num_workers < 0
        ):
            raise ValueError("Invalid partition, support/batch counts or num_workers")


def _fresh_output(path: pathlib.Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Output already exists: {path}; choose a fresh --memory-path")


def _device(name: str) -> torch.device:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Select an available cpu/cuda device")
    return device


@torch.no_grad()
def build_memory(
    datasets: Sequence[LiberoDataset],
    encoder: FrozenPi05Encoder,
    retriever: ActionAwareRetriever,
    *,
    memory_path: pathlib.Path,
    identity: MemoryIdentity,
    support: SupportManifest,
    batch_size: int = 4,
    num_workers: int = 0,
    device: str = "cpu",
) -> DemonstrationMemory:
    """Build task shards, then publish memory.json as the completion marker.

    Only one task's prefixes are held in host RAM at a time. Raw observations
    stay in their source datasets, referenced by immutable episode/frame IDs.
    """
    _fresh_output(memory_path)
    validate_support(support, datasets)
    if batch_size < 1 or num_workers < 0:
        raise ValueError("Expected positive batch_size and nonnegative num_workers")
    if any(parameter.requires_grad for parameter in encoder.parameters()):
        raise ValueError("Memory extraction requires a frozen retrieval snapshot")
    if encoder.snapshot_id != identity.snapshot_id or encoder.text_embedding.weight.shape[1] != identity.prefix_dim:
        raise ValueError("Encoder snapshot/width does not match memory identity")
    if retriever.config.input_dim != identity.prefix_dim or retriever.config.hidden_size != identity.key_dim:
        raise ValueError("Retriever dimensions do not match memory identity")
    manifest = datasets[0].manifest
    preprocessing = {
        "preprocessing": {"image_resolution": [224, 224], "random_augmentation": False},
        "use_quantile_norm": datasets[0].data_config.use_quantile_norm,
        "video_backend": "pyav",
    }
    if json_sha256(preprocessing) != identity.preprocessing_sha256:
        raise ValueError("Preprocessing does not match memory identity")
    split_bytes = (json.dumps(dataclasses.asdict(manifest), indent=2) + "\n").encode()
    if hashlib.sha256(split_bytes).hexdigest() != identity.split_sha256:
        raise ValueError("Split does not match memory identity")
    for dataset in datasets:
        model = dataset.model_config
        if (model.action_horizon, model.action_dim) != (identity.action_horizon, identity.action_dim) or json_sha256(
            dataclasses.asdict(model)
        ) != identity.model_config_sha256:
            raise ValueError("Model configuration/horizon does not match memory identity")
        stats = dataset.data_config.norm_stats
        if dataset.data_config.use_quantile_norm != preprocessing["use_quantile_norm"]:
            raise ValueError("Memory datasets must share one normalization mode")
        if (
            stats is None
            or hashlib.sha256(normalize.serialize_json(stats).encode()).hexdigest() != identity.norm_stats_sha256
        ):
            raise ValueError("Train-only norm stats do not match memory identity")
    device = _device(device)
    encoder, retriever = encoder.to(device).eval(), retriever.to(device).eval()
    memory_path.mkdir(parents=True, exist_ok=True)
    save_norm_stats(memory_path, datasets[0].data_config.norm_stats, manifest)
    support.save(memory_path / "support.json")
    records = []
    by_id = {dataset.dataset_id: dataset for dataset in datasets}
    groups = {}
    for episode in support.episodes:
        groups.setdefault((episode.dataset_id, episode.task_id), []).append(episode)
    for task_index, ((dataset_id, task_id), episodes) in enumerate(sorted(groups.items())):
        dataset = by_id[dataset_id]
        indices = [
            index
            for ep in sorted(episodes, key=lambda ep: ep.episode_id)
            for index in dataset.episode_frames(ep)[:: support.frame_stride]
        ]
        loader = DataLoader(
            Subset(dataset, indices),
            batch_size=batch_size,
            collate_fn=collate_samples,
            num_workers=num_workers,
            **({"multiprocessing_context": "spawn", "prefetch_factor": 1} if num_workers else {}),
        )
        chunks = {key: [] for key in ("prefix_embeddings", "token_mask", "actions", "action_mask", "keys")}
        sources = []
        for cpu_batch in loader:
            batch = cpu_batch.to(device)
            prefix = encoder(batch.observation)
            keys = retriever(prefix)
            if (
                not torch.isfinite(keys).all()
                or not torch.isfinite(prefix.embeddings.masked_select(prefix.token_mask[..., None])).all()
            ):
                raise ValueError("Non-finite encoded memory features")
            chunks["prefix_embeddings"].append(prefix.embeddings.masked_fill(~prefix.token_mask[..., None], 0).cpu())
            chunks["token_mask"].append(prefix.token_mask.cpu())
            chunks["actions"].append(batch.actions.cpu())
            chunks["action_mask"].append(batch.action_mask.cpu())
            chunks["keys"].append(keys.float().cpu())
            sources.extend(dataclasses.asdict(source) for source in batch.sources)
        tensors = {key: torch.cat(values).contiguous() for key, values in chunks.items()}
        filename = f"task_{task_index:05d}.safetensors"
        safetensors.torch.save_file(tensors, memory_path / filename)
        record = {
            "dataset_id": dataset_id,
            "task_id": task_id,
            "prompt": dataset.dataset.meta.tasks[task_id],
            "dataset_root": str(pathlib.Path(dataset.dataset.root).resolve()),
            "dataset_schema": dataclasses.asdict(dataset.schema),
            "episode_lengths": {str(ep.episode_id): len(dataset.episode_frames(ep)) for ep in episodes},
            "source_metadata_sha256": {
                name: file_sha256(pathlib.Path(dataset.dataset.root) / "meta" / name)
                for name in ("info.json", "episodes.jsonl", "tasks.jsonl")
            },
            "file": filename,
            "sha256": file_sha256(memory_path / filename),
            "entries": len(sources),
            "sources": sources,
        }
        records.append(record)
        logger.info(
            "Saved task %d/%d (%s, %s): %d entries", task_index + 1, len(groups), dataset_id, task_id, len(sources)
        )
        del tensors, chunks
    metadata = {
        "schema_version": 1,
        "partition": support.partition,
        "identity": dataclasses.asdict(identity),
        "model_config": dataclasses.asdict(datasets[0].model_config),
        "retriever_config": dataclasses.asdict(retriever.config),
        "preprocessing": preprocessing,
        "artifact_sha256": {
            name: file_sha256(memory_path / name) for name in ("norm_stats.json", "split.json", "support.json")
        },
        "tasks": records,
        "total_entries": sum(record["entries"] for record in records),
        "feature_cache_usage": "fixed snapshot only; re-encode raw references when fine-tuning policy vision/text weights",
    }
    (memory_path / "memory.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return DemonstrationMemory.load(memory_path, expected_identity=identity, expected_partition=support.partition)


def run_build(args: ArgsConfig) -> DemonstrationMemory:
    """Load completed script-1 artifacts, validate provenance, and build one partition."""
    _fresh_output(args.memory_path)
    retriever_path = args.retriever_path
    required = ("completed.json", "metadata.json", "config.json", "model.safetensors", "norm_stats.json", "split.json")
    if missing := [name for name in required if not (retriever_path / name).is_file()]:
        raise ValueError(f"Retriever training is incomplete; missing artifacts: {', '.join(missing)}")
    completed = json.loads((retriever_path / "completed.json").read_text())
    if (
        completed.get("optimizer_steps", 0) < 1
        or not completed.get("base_model_frozen")
        or completed.get("base_model_has_gradients")
    ):
        raise ValueError("Expected completed retriever training with a frozen snapshot")
    metadata = json.loads((retriever_path / "metadata.json").read_text())
    if metadata.get("schema_version") != 1 or metadata.get("prefix_representation") != "pi05_pre_llm":
        raise ValueError("Expected a versioned pi05_pre_llm retriever")
    if (
        metadata.get("preprocessing") != {"image_resolution": [224, 224], "random_augmentation": False}
        or metadata.get("video_backend") != "pyav"
        or metadata.get("retriever_precision") != "float32"
    ):
        raise ValueError("Unsupported retriever preprocessing/precision")
    for filename, field in (("norm_stats.json", "norm_stats_sha256"), ("split.json", "split_sha256")):
        if file_sha256(retriever_path / filename) != metadata[field]:
            raise ValueError(f"Retriever artifact hash mismatch: {filename}")
    manifest_path = args.manifest_path or retriever_path / "split.json"
    norm_path = args.norm_stats_path or retriever_path
    manifest = SplitManifest.load(manifest_path)
    if (
        file_sha256(manifest_path) != metadata["split_sha256"]
        or file_sha256(norm_path / "norm_stats.json") != metadata["norm_stats_sha256"]
    ):
        raise ValueError("Memory must use the retriever's exact split and train-only normalization")
    stats = load_norm_stats(norm_path, manifest=manifest)
    selected = getattr(manifest, args.partition)
    if (
        not args.dataset_ids
        or len(args.dataset_ids) != len(args.dataset_paths)
        or len(set(args.dataset_ids)) != len(args.dataset_ids)
        or set(args.dataset_ids) != {ep.dataset_id for ep in selected}
    ):
        raise ValueError("Supply matching dataset IDs/paths covering the selected partition exactly once")
    model = config.get_config(args.config_name).model
    if (
        not isinstance(model, pi0_config.Pi0Config)
        or not model.pi05
        or json_sha256(dataclasses.asdict(model)) != json_sha256(metadata["model_config"])
    ):
        raise ValueError("Model configuration does not match the retriever")
    datasets = []
    for dataset_id, root in zip(args.dataset_ids, args.dataset_paths, strict=True):
        cfg = config.LeRobotLiberoDataConfig(repo_id=dataset_id, assets=config.AssetsConfig(asset_id=".")).create(
            norm_path, model
        )
        if cfg.use_quantile_norm != metadata["use_quantile_norm"]:
            raise ValueError("Normalization mode does not match the retriever")
        dataset = LiberoDataset.from_lerobot(
            dataset_id=dataset_id,
            root=root,
            data_config=dataclasses.replace(cfg, norm_stats=stats),
            model_config=model,
            manifest=manifest,
            partition=args.partition,
        )
        source_schema = metadata.get("dataset_schemas", {}).get(dataset_id)
        if source_schema is not None and source_schema != dataclasses.asdict(dataset.schema):
            raise ValueError("Dataset schema does not match the retriever")
        datasets.append(dataset)
    support = (
        SupportManifest.load(args.support_manifest_path)
        if args.support_manifest_path
        else select_support(
            datasets, num_trajs_per_task=args.num_trajs_per_task, frame_stride=args.frame_stride, seed=args.seed
        )
    )
    validate_support(support, datasets)
    checkpoint = args.pretrained_model_path.resolve()
    weights_digest = file_sha256(checkpoint / "model.safetensors")
    if weights_digest != metadata["base_weights_sha256"] or metadata["snapshot_id"] != f"sha256:{weights_digest}":
        raise ValueError("Base checkpoint does not match the retriever snapshot")
    device = _device(args.device)
    retriever = ActionAwareRetriever.from_pretrained(retriever_path, device=device)
    identity = MemoryIdentity(
        snapshot_id=metadata["snapshot_id"],
        base_weights_sha256=weights_digest,
        retriever_weights_sha256=file_sha256(retriever_path / "model.safetensors"),
        retriever_config_sha256=file_sha256(retriever_path / "config.json"),
        norm_stats_sha256=metadata["norm_stats_sha256"],
        split_sha256=metadata["split_sha256"],
        model_config_sha256=json_sha256(metadata["model_config"]),
        preprocessing_sha256=json_sha256(
            {key: metadata[key] for key in ("preprocessing", "use_quantile_norm", "video_backend")}
        ),
        action_horizon=model.action_horizon,
        action_dim=model.action_dim,
        prefix_dim=retriever.config.input_dim,
        key_dim=retriever.config.hidden_size,
    )
    logger.info("Loading frozen retrieval snapshot %s", checkpoint)
    encoder = FrozenPi05Encoder.from_checkpoint(
        checkpoint, model_config=model, device=device, snapshot_id=identity.snapshot_id
    )
    gc.collect()
    return build_memory(
        datasets,
        encoder,
        retriever,
        memory_path=args.memory_path,
        identity=identity,
        support=support,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        device=str(device),
    )
