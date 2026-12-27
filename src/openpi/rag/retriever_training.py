"""Training workflow behind scripts/rag/1_train_retriever.py."""

from collections.abc import Mapping, Sequence
import dataclasses
import gc
import hashlib
import importlib.metadata
import json
import logging
import pathlib
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from openpi.models import pi0_config
from openpi.rag.alignment import AlignedFramesBatchSampler
from openpi.rag.data import LiberoDataset
from openpi.rag.data import SplitManifest
from openpi.rag.data import collate_samples
from openpi.rag.data import load_norm_stats
from openpi.rag.data import save_norm_stats
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.retriever import ActionAwareRetriever
from openpi.rag.retriever import RetrieverConfig
from openpi.rag.retriever import simclr_loss
from openpi.training import config as _config

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ArgsConfig:
    manifest_path: pathlib.Path
    norm_stats_path: pathlib.Path
    dataset_ids: tuple[str, ...]
    dataset_paths: tuple[pathlib.Path, ...]
    retriever_path: pathlib.Path
    pretrained_model_path: pathlib.Path = pathlib.Path("checkpoints/pi05_base_pytorch")
    config_name: str = "pi05_libero"
    device: str = "auto"
    seed: int = 0
    num_trajs: int = 10
    num_frames: int = 20
    num_iterations: int = 750
    num_workers: int = 2
    hidden_size: int = 512
    num_attention_heads: int = 8
    intermediate_size: int = 1024
    num_hidden_layers: int = 2
    dropout: float = 0.1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    temperature: float = 0.01
    max_norm: float = 1.0
    print_interval: int = 25

    def __post_init__(self):
        if min(self.num_trajs, self.num_frames, self.num_iterations, self.print_interval) < 1:
            raise ValueError("Sampling, iteration and logging counts must be positive")
        if self.num_workers < 0 or self.num_trajs * self.num_frames < 2:
            raise ValueError("Need nonnegative num_workers and at least two positive pairs per batch")
        if not all(np.isfinite(value) and value > 0 for value in (self.learning_rate, self.temperature, self.max_norm)):
            raise ValueError("learning_rate, temperature and max_norm must be finite and positive")
        if not np.isfinite(self.weight_decay) or self.weight_decay < 0:
            raise ValueError("weight_decay must be finite and nonnegative")
        RetrieverConfig(
            hidden_size=self.hidden_size,
            num_hidden_layers=self.num_hidden_layers,
            num_attention_heads=self.num_attention_heads,
            intermediate_size=self.intermediate_size,
            dropout=self.dropout,
        )


def _fresh_output(path: pathlib.Path) -> None:
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ValueError(f"Output already exists: {path}; choose a fresh --retriever-path")


def _sha256(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available; use an allocated GPU or --device cpu")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Retriever training supports cpu and cuda devices")
    return device


def train_retriever(
    datasets: Sequence[LiberoDataset],
    encoder: FrozenPi05Encoder,
    args: ArgsConfig,
    *,
    metadata: Mapping[str, object],
) -> dict:
    """Train and save a retriever using an already loaded independent snapshot.

    This API also allows applications/tests to reuse a snapshot rather than load
    another full policy. Only retriever parameters are passed to the optimizer.
    """
    _fresh_output(args.retriever_path)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if any(parameter.requires_grad for parameter in encoder.parameters()):
        raise ValueError("The retrieval snapshot must be frozen")
    if any(dataset.data_config.norm_stats is None for dataset in datasets):
        raise ValueError("Supply train-only normalization statistics for every dataset")
    device = _device(args.device)
    encoder = encoder.to(device).eval()
    sampler = AlignedFramesBatchSampler(
        datasets,
        num_trajs=args.num_trajs,
        num_frames=args.num_frames,
        num_iterations=args.num_iterations,
        seed=args.seed,
    )
    loader = DataLoader(
        sampler.dataset,
        batch_sampler=sampler,
        collate_fn=collate_samples,
        num_workers=args.num_workers,
        **({"multiprocessing_context": "spawn", "prefetch_factor": 1} if args.num_workers else {}),
    )
    retriever = ActionAwareRetriever(
        RetrieverConfig(
            input_dim=encoder.text_embedding.weight.shape[1],
            hidden_size=args.hidden_size,
            num_hidden_layers=args.num_hidden_layers,
            num_attention_heads=args.num_attention_heads,
            intermediate_size=args.intermediate_size,
            dropout=args.dropout,
        )
    ).to(device)
    optimizer = torch.optim.AdamW(retriever.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.num_iterations)
    initial_linear = retriever.linear.weight.detach().clone()
    args.retriever_path.mkdir(parents=True, exist_ok=True)
    (args.retriever_path / "training_config.json").write_text(
        json.dumps(dataclasses.asdict(args), indent=2, default=str) + "\n"
    )
    save_norm_stats(args.retriever_path, datasets[0].data_config.norm_stats, datasets[0].manifest)
    (args.retriever_path / "metadata.json").write_text(
        json.dumps(
            {
                **metadata,
                "schema_version": 1,
                "snapshot_id": encoder.snapshot_id,
                "device": str(device),
                "prefix_representation": "pi05_pre_llm",
                "retriever_precision": "float32",
                "alignment_actions": "raw_libero_deltas",
                "batch_layout": "anchors_then_positives",
                "norm_stats_sha256": _sha256(args.retriever_path / "norm_stats.json"),
                "split_sha256": _sha256(args.retriever_path / "split.json"),
            },
            indent=2,
            default=str,
        )
        + "\n"
    )
    logger.info(
        "Training %d steps with %d observations/batch on %s",
        args.num_iterations,
        2 * args.num_trajs * args.num_frames,
        device,
    )
    retriever.train()
    with (args.retriever_path / "metrics.jsonl").open("w") as metrics:
        for step, cpu_batch in enumerate(loader, start=1):
            batch = cpu_batch.to(device)
            prefix = encoder(batch.observation)
            embeddings = retriever(prefix)
            loss = simclr_loss(embeddings, temperature=args.temperature)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite contrastive loss at step {step}")
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(retriever.parameters(), args.max_norm, error_if_nonfinite=True)
            learning_rate = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            record = {
                "step": step,
                "loss": loss.item(),
                "grad_norm": float(grad_norm),
                "learning_rate": learning_rate,
                "observations": len(batch.sources),
            }
            metrics.write(json.dumps(record) + "\n")
            metrics.flush()
            if step == 1 or step % args.print_interval == 0 or step == args.num_iterations:
                logger.info("Step %d/%d: contrastive loss=%.6f", step, args.num_iterations, loss.item())
    retriever.save_pretrained(args.retriever_path)
    completed = {
        "optimizer_steps": step,
        "final_loss": loss.item(),
        "linear_weight_max_abs_change": float((retriever.linear.weight.detach() - initial_linear).abs().max()),
        "base_model_frozen": not any(parameter.requires_grad for parameter in encoder.parameters()),
        "base_model_has_gradients": any(parameter.grad is not None for parameter in encoder.parameters()),
        "device": str(device),
        "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else None,
    }
    (args.retriever_path / "completed.json").write_text(json.dumps(completed, indent=2) + "\n")
    return completed


def run_training(args: ArgsConfig) -> dict:
    """Load explicit train data/artifacts and execute the script-1 workflow."""
    _fresh_output(args.retriever_path)
    manifest = SplitManifest.load(args.manifest_path)
    if (
        not args.dataset_ids
        or len(args.dataset_ids) != len(args.dataset_paths)
        or len(set(args.dataset_ids)) != len(args.dataset_ids)
        or set(args.dataset_ids) != {episode.dataset_id for episode in manifest.train}
    ):
        raise ValueError("Supply matching --dataset-ids and --dataset-paths covering every train dataset exactly once")
    stats = load_norm_stats(args.norm_stats_path, manifest=manifest)
    base_config = _config.get_config(args.config_name)
    model_config = base_config.model
    if not isinstance(model_config, pi0_config.Pi0Config) or not model_config.pi05:
        raise ValueError("--config-name must select a pi0.5 model")
    datasets = []
    for dataset_id, root in zip(args.dataset_ids, args.dataset_paths, strict=True):
        data_config = _config.LeRobotLiberoDataConfig(repo_id=dataset_id).create(args.norm_stats_path, model_config)
        datasets.append(
            LiberoDataset.from_lerobot(
                dataset_id=dataset_id,
                root=root,
                data_config=dataclasses.replace(data_config, norm_stats=stats),
                model_config=model_config,
                manifest=manifest,
            )
        )
    # Validate trajectories/counts before loading the large pretrained snapshot.
    AlignedFramesBatchSampler(
        datasets,
        num_trajs=args.num_trajs,
        num_frames=args.num_frames,
        num_iterations=args.num_iterations,
        seed=args.seed,
    )
    checkpoint = args.pretrained_model_path.resolve()
    logger.info("Loading fixed pi0.5 retrieval snapshot from %s", checkpoint)
    weights_digest = _sha256(checkpoint / "model.safetensors")
    encoder = FrozenPi05Encoder.from_checkpoint(
        checkpoint,
        model_config=model_config,
        device=_device(args.device),
        snapshot_id=f"sha256:{weights_digest}",
    )
    gc.collect()  # Release the temporary policy's unused LLM/action modules.
    return train_retriever(
        datasets,
        encoder,
        args,
        metadata={
            "base_checkpoint": str(checkpoint),
            "base_weights_sha256": weights_digest,
            "source_norm_stats_sha256": _sha256(args.norm_stats_path / "norm_stats.json"),
            "model_config": dataclasses.asdict(model_config),
            "dataset_roots": dict(
                zip(args.dataset_ids, (str(path.resolve()) for path in args.dataset_paths), strict=True)
            ),
            "dataset_schemas": {dataset.dataset_id: dataclasses.asdict(dataset.schema) for dataset in datasets},
            "video_backend": "pyav",
            "use_quantile_norm": datasets[0].data_config.use_quantile_norm,
            "preprocessing": {"image_resolution": [224, 224], "random_augmentation": False},
            "versions": {
                name: importlib.metadata.version(name) for name in ("torch", "transformers", "dtaidistance", "lerobot")
            },
        },
    )
