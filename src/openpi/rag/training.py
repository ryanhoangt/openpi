"""Single-device, eager RA-pi05 training behind scripts/rag/3_train_ravla.py.

Retrieval always uses an independent base snapshot. Full fine-tuning resolves raw
demo references and re-encodes them through the changing policy, with gradients.
Checkpoints are published only at optimizer boundaries and include RNG states.
"""

from collections import OrderedDict
from collections.abc import Sequence
import dataclasses
import json
import logging
import math
import pathlib
import random
import shutil
import tempfile
import time
from typing import Literal

from filelock import FileLock
import numpy as np
import safetensors.torch
import torch
from torch.utils.data import ConcatDataset
from torch.utils.data import DataLoader

from openpi.models import pi0_config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.rag.data import LiberoDataset
from openpi.rag.data import SplitManifest
from openpi.rag.data import collate_samples
from openpi.rag.data import load_norm_stats
from openpi.rag.data import save_norm_stats
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.memory import DemoContextBatch
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import MemoryIdentity
from openpi.rag.memory import file_sha256
from openpi.rag.memory import json_sha256
from openpi.rag.memory import validate_support
from openpi.rag.objectives import RAObjectiveConfig
from openpi.rag.objectives import compute_ra_loss
from openpi.rag.objectives import context_tasks
from openpi.rag.objectives import sample_negative_context
from openpi.rag.objectives import select_context_rows
from openpi.rag.ravla import DemoPrefixConfig
from openpi.rag.ravla import RAPi05
from openpi.rag.retriever import ActionAwareRetriever
from openpi.training import config
from openpi.training import optimizer as optimizer_config

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ArgsConfig:
    retriever_path: pathlib.Path
    memory_path: pathlib.Path
    vla_path: pathlib.Path
    dataset_ids: tuple[str, ...]
    dataset_paths: tuple[pathlib.Path, ...]
    pretrained_model_path: pathlib.Path = pathlib.Path("checkpoints/pi05_base_pytorch")
    config_name: str = "pi05_libero"
    profile: Literal["frozen_vlm", "full_ft"] = "full_ft"
    objective: RAObjectiveConfig = dataclasses.field(default_factory=RAObjectiveConfig)
    k: int = 1
    batch_size: int = 16
    gradient_accumulation: int = 1
    num_epochs: int = 3
    num_steps: int | None = None
    # None inherits the selected OpenPI SFT config, rather than an RA-VLA default.
    learning_rate: float | None = None
    weight_decay: float | None = None
    max_norm: float | None = None
    warmup_steps: int | None = None
    seed: int | None = None
    num_workers: int = 2
    save_interval: int = 1000
    print_interval: int = 20
    device: str = "auto"
    # Limit PyTorch's caching allocator; CUDA context/workspaces need extra headroom.
    gpu_memory_limit_gib: float | None = None
    resume: bool = False
    # Stop at this absolute optimizer step without changing the planned schedule.
    stop_after_steps: int | None = None
    demo_cache_size: int = 32
    verify_memory_hashes: bool = True

    def __post_init__(self):
        counts = (
            self.k,
            self.batch_size,
            self.gradient_accumulation,
            self.num_epochs,
            self.save_interval,
            self.print_interval,
            self.demo_cache_size,
        )
        if min(counts) < 1 or self.num_workers < 0 or self.profile not in ("frozen_vlm", "full_ft"):
            raise ValueError("Invalid training profile or counts")
        if any(value is not None and value < 1 for value in (self.num_steps, self.stop_after_steps)):
            raise ValueError("Step limits must be positive")
        if not all(
            value is None or (math.isfinite(value) and value > 0) for value in (self.learning_rate, self.max_norm)
        ):
            raise ValueError("learning_rate and max_norm must be finite and positive")
        if self.weight_decay is not None and (not math.isfinite(self.weight_decay) or self.weight_decay < 0):
            raise ValueError("weight_decay must be finite and nonnegative")
        if self.warmup_steps is not None and self.warmup_steps < 0:
            raise ValueError("warmup_steps must be nonnegative")
        if self.gpu_memory_limit_gib is not None and (
            not math.isfinite(self.gpu_memory_limit_gib) or self.gpu_memory_limit_gib <= 0
        ):
            raise ValueError("gpu_memory_limit_gib must be finite and positive")


def resolve_sft_recipe(args: ArgsConfig) -> tuple[ArgsConfig, dict]:
    """Inherit SFT optimization; epochs and the hardware batch remain RA run choices.

    Explicit legacy CLI overrides remain supported. A peak-LR override preserves
    the source schedule's end/peak ratio. Warmup is never silently shortened.
    EMA follows upstream PyTorch's unsupported/disabled behavior, not JAX's EMA.
    """
    source = config.get_config(args.config_name)
    if not isinstance(source.optimizer, optimizer_config.AdamW) or not isinstance(
        source.lr_schedule, optimizer_config.CosineDecaySchedule
    ):
        raise ValueError("RA training currently supports OpenPI AdamW and CosineDecaySchedule configs")
    schedule, optimizer = source.lr_schedule, source.optimizer
    peak = schedule.peak_lr if args.learning_rate is None else args.learning_rate
    if (
        schedule.peak_lr <= 0
        or schedule.decay_lr < 0
        or schedule.warmup_steps < 0
        or schedule.decay_steps <= schedule.warmup_steps
    ):
        raise ValueError("Invalid SFT learning-rate schedule")
    resolved_schedule = dataclasses.replace(
        schedule,
        peak_lr=peak,
        decay_lr=schedule.decay_lr * (peak / schedule.peak_lr),
        warmup_steps=schedule.warmup_steps if args.warmup_steps is None else args.warmup_steps,
    )
    if resolved_schedule.warmup_steps >= resolved_schedule.decay_steps:
        raise ValueError("Warmup must be shorter than the SFT schedule decay_steps")
    resolved_optimizer = dataclasses.replace(
        optimizer,
        weight_decay=optimizer.weight_decay if args.weight_decay is None else args.weight_decay,
        clip_gradient_norm=optimizer.clip_gradient_norm if args.max_norm is None else args.max_norm,
    )
    resolved_args = dataclasses.replace(
        args,
        learning_rate=peak,
        weight_decay=resolved_optimizer.weight_decay,
        max_norm=resolved_optimizer.clip_gradient_norm,
        warmup_steps=resolved_schedule.warmup_steps,
        seed=source.seed if args.seed is None else args.seed,
    )
    recipe = {
        "name": "openpi_sft",
        "source_config": args.config_name,
        "optimizer": {"name": "AdamW", **dataclasses.asdict(resolved_optimizer)},
        "lr_schedule": {"name": "CosineDecaySchedule", **dataclasses.asdict(resolved_schedule)},
        "ema_enabled": False,
        "source_ema_decay": source.ema_decay,
        "source_global_batch_size": source.batch_size,
        "source_num_train_steps": source.num_train_steps,
    }
    return resolved_args, recipe


def sft_learning_rate(step: int, schedule: dict) -> float:
    """Same warmup/cosine formula and step-zero convention as train_pytorch.py."""
    warmup, peak = schedule["warmup_steps"], schedule["peak_lr"]
    if step < warmup:
        initial = peak / (warmup + 1)
        return initial + (peak - initial) * step / warmup
    progress = min(1.0, max(0.0, (step - warmup) / (schedule["decay_steps"] - warmup)))
    return schedule["decay_lr"] + (peak - schedule["decay_lr"]) * 0.5 * (1 + math.cos(math.pi * progress))


class TrainingBatchSampler:
    """Stateless epoch permutations; only completed optimizer steps are a cursor.

    Drop the final incomplete effective batch in each epoch. An independent local
    generator makes worker prefetch and resumed iterator construction irrelevant
    to model/noise/augmentation RNGs.
    """

    def __init__(self, size: int, args: ArgsConfig, start_step: int, end_step: int):
        self.size, self.args = size, args
        self.start_step, self.end_step = start_step, end_step
        self.seed = args.seed if args.seed is not None else config.get_config(args.config_name).seed
        self.steps_per_epoch = size // (args.batch_size * args.gradient_accumulation)
        if self.steps_per_epoch < 1:
            raise ValueError("Dataset must contain at least one full effective batch")

    def __iter__(self):
        epoch, indices = -1, None
        for step in range(self.start_step, self.end_step):
            current_epoch, offset = divmod(step, self.steps_per_epoch)
            if current_epoch != epoch:
                epoch = current_epoch
                generator = torch.Generator().manual_seed(self.seed + epoch)
                indices = torch.randperm(self.size, generator=generator).tolist()
            start = offset * self.args.batch_size * self.args.gradient_accumulation
            for micro in range(self.args.gradient_accumulation):
                first = start + micro * self.args.batch_size
                yield indices[first : first + self.args.batch_size]

    def __len__(self):
        return (self.end_step - self.start_step) * self.args.gradient_accumulation


class RawDemoResolver:
    """Cache deterministic CPU observations, never features from changing weights."""

    def __init__(self, datasets: Sequence[LiberoDataset], capacity: int):
        self.datasets = {dataset.dataset_id: dataset for dataset in datasets}
        self.capacity = capacity
        self.cache = OrderedDict()
        self.encoded_frames = 0

    def _sample(self, ref):
        dataset = self.datasets[ref.source.episode.dataset_id]
        if pathlib.Path(ref.dataset_root).resolve() != pathlib.Path(dataset.dataset.root).resolve():
            raise ValueError("Raw demo root does not match the validated dataset")
        frames = dataset.episode_frames(ref.source.episode)
        if not 0 <= ref.source.frame_id < len(frames):
            raise ValueError("Raw demo frame is outside its episode")
        if ref.source not in self.cache:
            self.cache[ref.source] = dataset[frames.start + ref.source.frame_id]
            if len(self.cache) > self.capacity:
                self.cache.popitem(last=False)
        self.cache.move_to_end(ref.source)
        sample = self.cache[ref.source]
        if sample.source != ref.source or sample.prompt != ref.prompt:
            raise ValueError("Raw demo identity/prompt mismatch")
        return sample

    def encode(self, model: RAPi05, contexts: Sequence[DemoContextBatch], device) -> list[DemoContextBatch]:
        # Share a live encoding for duplicate references across relevant/irrelevant
        # contexts. index_select retains both branches' gradients to the backbone.
        refs = {ref.source: ref for context in contexts for row in context.references for ref in row}
        positions = {source: index for index, source in enumerate(refs)}
        batch = collate_samples([self._sample(ref) for ref in refs.values()]).to(device)
        prefix, _ = model.encode_prefix(batch.observation, train=False)
        self.encoded_frames += len(refs)
        result = []
        for context in contexts:
            indices = torch.tensor([positions[ref.source] for row in context.references for ref in row], device=device)
            shape = context.actions.shape[:2]
            result.append(
                dataclasses.replace(
                    context,
                    prefix_embeddings=prefix.embeddings.index_select(0, indices).unflatten(0, shape),
                    token_mask=prefix.pad_mask.index_select(0, indices).unflatten(0, shape),
                )
            )
        return result


def training_negative_context(context: DemoContextBatch, memory: DemonstrationMemory, rng) -> DemoContextBatch:
    """Prefer in-batch other tasks; support even a singleton microbatch."""
    tasks = context_tasks(context)
    choices = [[index for index, task in enumerate(tasks) if task != current] for current in tasks]
    if all(choices):
        return select_context_rows(context, [rng.choice(indices) for indices in choices])
    other_tasks = [[task for task in memory.task_keys if task != current] for current in tasks]
    if all(other_tasks):
        return memory.sample_context(
            [rng.choice(tasks) for tasks in other_tasks], k=context.actions.shape[1], rng=rng
        ).to(context.actions.device)
    # A one-task corpus may still have distinct in-batch contexts. Never silently
    # use the same demo as both relevant and irrelevant.
    return sample_negative_context(context, rng=rng).context


def _json(path: pathlib.Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def _rng_state(rng):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "negative": rng.getstate(),
    }


def _restore_rng(state, rng):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])
    rng.setstate(state["negative"])


def save_checkpoint(model, optimizer, scheduler, step, rng, args, contract, datasets):
    target = args.vla_path / f"step_{step:08d}"
    if target.exists():
        raise ValueError(f"Refusing to overwrite checkpoint {target}")
    temporary = pathlib.Path(tempfile.mkdtemp(prefix=".checkpoint_", dir=args.vla_path))
    try:
        safetensors.torch.save_model(model, temporary / "model.safetensors")
        torch.save(
            {
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "rng": _rng_state(rng),
            },
            temporary / "training_state.pt",
        )
        save_norm_stats(temporary, datasets[0].data_config.norm_stats, datasets[0].manifest)
        _json(
            temporary / "config.json",
            {
                "architecture": "RAPi05",
                "model": dataclasses.asdict(model.config),
                "prefix": dataclasses.asdict(model.prefix_config),
                "objective": dataclasses.asdict(args.objective),
                "profile": args.profile,
            },
        )
        _json(temporary / "training_config.json", dataclasses.asdict(args))
        _json(
            temporary / "checkpoint.json",
            {
                "schema_version": 1,
                "step": step,
                "contract": contract,
                "artifact_sha256": {
                    name: file_sha256(temporary / name)
                    for name in (
                        "model.safetensors",
                        "training_state.pt",
                        "config.json",
                        "training_config.json",
                        "norm_stats.json",
                        "split.json",
                    )
                },
            },
        )
        temporary.rename(target)
        _json(args.vla_path / "latest.json", {"checkpoint": target.name, "step": step})
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)
    return target


def load_checkpoint(path, *, contract, model=None, optimizer=None, scheduler=None, rng=None, device="cpu"):
    """Verify all artifacts before loading this locally generated optimizer state."""
    metadata = json.loads((path / "checkpoint.json").read_text())
    if metadata.get("schema_version") != 1 or metadata["contract"] != contract:
        raise ValueError("Resume configuration/artifact contract mismatch")
    expected = {
        "model.safetensors",
        "training_state.pt",
        "config.json",
        "training_config.json",
        "norm_stats.json",
        "split.json",
    }
    if set(metadata["artifact_sha256"]) != expected:
        raise ValueError("Incomplete checkpoint artifact manifest")
    for name, digest in metadata["artifact_sha256"].items():
        if file_sha256(path / name) != digest:
            raise ValueError(f"Checkpoint artifact hash mismatch: {name}")
    if model is not None:
        safetensors.torch.load_model(model, path / "model.safetensors", device=str(device))
        state = torch.load(path / "training_state.pt", map_location="cpu", weights_only=False, mmap=True)
        if state["step"] != metadata["step"]:
            raise ValueError("Checkpoint step mismatch")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        _restore_rng(state["rng"], rng)
    return metadata["step"]


def _device(name):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Select an available cpu/cuda device")
    return device


def configure_gpu_memory(device: torch.device, limit_gib: float | None):
    if device.type == "cuda" and limit_gib is not None:
        device = torch.device("cuda", torch.cuda.current_device() if device.index is None else device.index)
        total = torch.cuda.get_device_properties(device).total_memory
        if limit_gib * 2**30 > total:
            raise ValueError("gpu_memory_limit_gib exceeds this GPU's total memory")
        torch.cuda.set_per_process_memory_fraction(limit_gib * 2**30 / total, device)
        logger.info("PyTorch GPU allocator capped at %.2f GiB; non-allocator CUDA memory is additional", limit_gib)


def _prepare(args, recipe):
    """Validate provenance/data before allocating the policy or optimizer."""
    required = ("completed.json", "metadata.json", "config.json", "model.safetensors", "norm_stats.json", "split.json")
    if missing := [name for name in required if not (args.retriever_path / name).is_file()]:
        raise ValueError(f"Retriever training is incomplete: {missing}")
    completed = json.loads((args.retriever_path / "completed.json").read_text())
    metadata = json.loads((args.retriever_path / "metadata.json").read_text())
    if (
        completed.get("optimizer_steps", 0) < 1
        or not completed.get("base_model_frozen")
        or completed.get("base_model_has_gradients")
    ):
        raise ValueError("Expected a completed retriever with a frozen snapshot")
    if (
        metadata.get("schema_version") != 1
        or metadata.get("prefix_representation") != "pi05_pre_llm"
        or metadata.get("retriever_precision") != "float32"
        or metadata.get("preprocessing") != {"image_resolution": [224, 224], "random_augmentation": False}
        or metadata.get("video_backend") != "pyav"
    ):
        raise ValueError("Unsupported retriever preprocessing/representation")
    for name in ("norm_stats", "split"):
        if file_sha256(args.retriever_path / f"{name}.json") != metadata[f"{name}_sha256"]:
            raise ValueError(f"Retriever artifact hash mismatch: {name}")
    weights_sha = file_sha256(args.pretrained_model_path / "model.safetensors")
    if weights_sha != metadata["base_weights_sha256"] or metadata["snapshot_id"] != f"sha256:{weights_sha}":
        raise ValueError("Base checkpoint does not match the retrieval snapshot")
    model_config = config.get_config(args.config_name).model
    if (
        not isinstance(model_config, pi0_config.Pi0Config)
        or not model_config.pi05
        or json_sha256(dataclasses.asdict(model_config)) != json_sha256(metadata["model_config"])
    ):
        raise ValueError("Model configuration does not match the retriever")
    retriever = (
        ActionAwareRetriever.from_pretrained(args.retriever_path, device="cpu")
        .eval()
        .requires_grad_(requires_grad=False)
    )
    identity = MemoryIdentity(
        snapshot_id=metadata["snapshot_id"],
        base_weights_sha256=weights_sha,
        retriever_weights_sha256=file_sha256(args.retriever_path / "model.safetensors"),
        retriever_config_sha256=file_sha256(args.retriever_path / "config.json"),
        norm_stats_sha256=metadata["norm_stats_sha256"],
        split_sha256=metadata["split_sha256"],
        model_config_sha256=json_sha256(metadata["model_config"]),
        preprocessing_sha256=json_sha256(
            {key: metadata[key] for key in ("preprocessing", "use_quantile_norm", "video_backend")}
        ),
        action_horizon=model_config.action_horizon,
        action_dim=model_config.action_dim,
        prefix_dim=retriever.config.input_dim,
        key_dim=retriever.config.hidden_size,
    )
    logger.info("Validating training memory at %s", args.memory_path)
    memory = DemonstrationMemory.load(
        args.memory_path,
        expected_identity=identity,
        expected_partition="train",
        verify_hashes=args.verify_memory_hashes,
    )
    manifest = SplitManifest.load(args.retriever_path / "split.json")
    stats = load_norm_stats(args.retriever_path, manifest=manifest)
    if (
        not args.dataset_ids
        or len(args.dataset_ids) != len(args.dataset_paths)
        or len(set(args.dataset_ids)) != len(args.dataset_ids)
        or set(args.dataset_ids) != {ep.dataset_id for ep in manifest.train}
    ):
        raise ValueError("Supply every train dataset exactly once with matching IDs/paths")
    datasets, source_hashes = [], {}
    for dataset_id, root in zip(args.dataset_ids, args.dataset_paths, strict=True):
        cfg = config.LeRobotLiberoDataConfig(repo_id=dataset_id, assets=config.AssetsConfig(asset_id=".")).create(
            args.retriever_path, model_config
        )
        if cfg.use_quantile_norm != metadata["use_quantile_norm"]:
            raise ValueError("Normalization mode does not match retrieval")
        dataset = LiberoDataset.from_lerobot(
            dataset_id=dataset_id,
            root=root,
            data_config=dataclasses.replace(cfg, norm_stats=stats),
            model_config=model_config,
            manifest=manifest,
        )
        if dataclasses.asdict(dataset.schema) != metadata["dataset_schemas"][dataset_id]:
            raise ValueError("Dataset schema does not match retrieval")
        hashes = {name: file_sha256(root / "meta" / name) for name in ("info.json", "episodes.jsonl", "tasks.jsonl")}
        for record in memory.metadata["tasks"]:
            if record["dataset_id"] == dataset_id and (
                hashes != record["source_metadata_sha256"]
                or str(root.resolve()) != str(pathlib.Path(record["dataset_root"]).resolve())
            ):
                raise ValueError("Memory source dataset root/metadata mismatch")
        source_hashes[dataset_id] = hashes
        datasets.append(dataset)
    validate_support(memory.support, datasets)
    if any(record["entries"] < args.k for record in memory.metadata["tasks"]):
        raise ValueError("Memory has fewer than k entries for a task")
    # Check every possible query episode before starting expensive training.
    for record in memory.metadata["tasks"]:
        counts = {}
        for source in record["sources"]:
            ep = source["episode"]["episode_id"]
            counts[ep] = counts.get(ep, 0) + 1
        if record["entries"] - max(counts.values()) < args.k:
            raise ValueError("Insufficient positive candidates after query episode exclusion")
    size = sum(len(dataset) for dataset in datasets)
    steps_per_epoch = TrainingBatchSampler(size, args, 0, 0).steps_per_epoch
    total = args.num_steps or args.num_epochs * steps_per_epoch
    contract = {
        "schema_version": 1,
        "memory_identity": dataclasses.asdict(identity),
        "memory_path": str(args.memory_path.resolve()),
        "retriever_path": str(args.retriever_path.resolve()),
        "base_path": str(args.pretrained_model_path.resolve()),
        "memory_index_sha256": file_sha256(args.memory_path / "memory.json"),
        "retriever_metadata_sha256": file_sha256(args.retriever_path / "metadata.json"),
        "source_metadata_sha256": source_hashes,
        "dataset_order": list(args.dataset_ids),
        "dataset_size": size,
        "model": dataclasses.asdict(model_config),
        "prefix": dataclasses.asdict(DemoPrefixConfig(max_demos=args.k)),
        "objective": dataclasses.asdict(args.objective),
        "profile": args.profile,
        "seed": args.seed,
        "batch_size": args.batch_size,
        "gradient_accumulation": args.gradient_accumulation,
        "total_steps": total,
        "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay,
        "max_norm": args.max_norm,
        "optimization": recipe,
        "device_type": _device(args.device).type,
    }
    # JSON canonicalization also turns tuples into lists, matching saved metadata.
    return datasets, retriever, memory, model_config, json.loads(json.dumps(contract, default=str))


def _resume_path(args):
    if not args.resume:
        if args.vla_path.exists() and (not args.vla_path.is_dir() or any(args.vla_path.iterdir())):
            raise ValueError(f"Output already exists: {args.vla_path}; use --resume or a fresh --vla-path")
        return None
    paths = sorted(args.vla_path.glob("step_*/checkpoint.json"))
    if not paths:
        raise ValueError("No completed checkpoint to resume")
    return paths[-1].parent


def _resume_metrics(path: pathlib.Path, step: int):
    records = []
    lines = [line for line in path.read_text().splitlines() if line.strip()]
    for index, line in enumerate(lines):
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            if index != len(lines) - 1:
                raise ValueError("Malformed metrics before the last line") from None
            # SIGKILL can interrupt a log write after the last saved checkpoint.
            _json(path.parent / "incomplete_metrics.json", {"truncated_tail": line})
    tail = [record for record in records if record["step"] > step]
    if tail:
        _json(path.parent / "uncheckpointed_metrics.json", tail)
    path.write_text("".join(json.dumps(record) + "\n" for record in records if record["step"] <= step))


def run_training(args: ArgsConfig) -> dict:
    args, recipe = resolve_sft_recipe(args)
    device = _device(args.device)
    configure_gpu_memory(device, args.gpu_memory_limit_gib)
    args.vla_path.parent.mkdir(parents=True, exist_ok=True)
    # Keep the lock outside the run directory, which must initially be empty.
    with FileLock(str(args.vla_path) + ".lock", timeout=0):
        resume_path = _resume_path(args)
        datasets, retriever, memory, model_config, contract = _prepare(args, recipe)
        resume_step = load_checkpoint(resume_path, contract=contract) if resume_path else 0
        total = contract["total_steps"]
        end_step = min(total, args.stop_after_steps or total)
        if end_step <= resume_step:
            raise ValueError("No new optimizer steps requested; increase --stop-after-steps if resuming")
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        logger.info("Loading base policy and independent retrieval encoder on %s", device)
        policy = PI0Pytorch(model_config)
        safetensors.torch.load_model(policy, args.pretrained_model_path / "model.safetensors")
        policy.paligemma_with_expert.to_bfloat16_for_selected_params(model_config.dtype)
        # Copy BEFORE applying resumed policy weights. Retrieval never follows actor updates.
        encoder = FrozenPi05Encoder.from_model(policy, snapshot_id=memory.identity.snapshot_id).to(device)
        retriever = retriever.to(device)
        model = RAPi05(policy, DemoPrefixConfig(max_demos=args.k)).to(device).train()
        model.gradient_checkpointing_enable()
        paligemma = policy.paligemma_with_expert.paligemma
        if args.profile == "frozen_vlm":
            paligemma.requires_grad_(requires_grad=False).eval()
        parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        optimizer_settings = recipe["optimizer"]
        optimizer = torch.optim.AdamW(
            parameters,
            lr=args.learning_rate,
            weight_decay=args.weight_decay,
            betas=(optimizer_settings["b1"], optimizer_settings["b2"]),
            eps=optimizer_settings["eps"],
        )
        schedule = recipe["lr_schedule"]
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: sft_learning_rate(step, schedule) / args.learning_rate
        )
        rng = random.Random(args.seed)
        dataset = ConcatDataset(datasets)
        sampler = TrainingBatchSampler(len(dataset), args, resume_step, end_step)
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            collate_fn=collate_samples,
            num_workers=args.num_workers,
            generator=torch.Generator().manual_seed(args.seed + 9173),
            **({"multiprocessing_context": "spawn", "prefetch_factor": 1} if args.num_workers else {}),
        )
        if resume_path:
            load_checkpoint(
                resume_path,
                contract=contract,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                rng=rng,
                device=device,
            )
        args.vla_path.mkdir(parents=True, exist_ok=True)
        _json(args.vla_path / "training_config.json", dataclasses.asdict(args))
        _json(args.vla_path / "metadata.json", contract)
        _json(args.vla_path / "optimization_config.json", recipe)
        metrics_path = args.vla_path / "metrics.jsonl"
        if resume_path and metrics_path.exists():
            # Discard logs for uncheckpointed updates after an interrupted run.
            _resume_metrics(metrics_path, resume_step)
        probes = {
            "demo_action": model.demo_action_proj.weight,
            "action_expert": next(policy.paligemma_with_expert.gemma_expert.parameters()),
            "policy_projector": next(paligemma.model.multi_modal_projector.parameters()),
            "retrieval_projector": next(encoder.projector.parameters()),
            "retriever": retriever.linear.weight,
        }
        before = {name: parameter.detach().clone() for name, parameter in probes.items()}
        resolver = RawDemoResolver(datasets, args.demo_cache_size)
        trainable = sum(parameter.numel() for parameter in parameters)
        logger.info(
            "Training %s: %d trainable parameters; microbatch=%d accumulation=%d effective batch=%d; steps %d→%d/%d",
            args.profile,
            trainable,
            args.batch_size,
            args.gradient_accumulation,
            args.batch_size * args.gradient_accumulation,
            resume_step,
            end_step,
            total,
        )
        logger.info(
            "SFT %s: peak_lr=%.3g end_lr=%.3g warmup=%d decay_steps=%d AdamW betas=%s eps=%.3g wd=%.3g; EMA disabled (upstream PyTorch)",
            args.config_name,
            args.learning_rate,
            schedule["decay_lr"],
            args.warmup_steps,
            schedule["decay_steps"],
            optimizer.defaults["betas"],
            optimizer.defaults["eps"],
            args.weight_decay,
        )
        logger.info(
            "RA objective: initialization=%s prefix_conditioning=%s adherence=%s margin=%.3g adherence_weight=%.3g",
            "retrieved_actions" if args.objective.retrieved_initialization else "gaussian",
            args.objective.prefix_conditioning,
            args.objective.adherence,
            args.objective.margin,
            args.objective.adherence_weight,
        )
        if total <= args.warmup_steps:
            logger.warning(
                "Planned %d steps finish during SFT warmup (%d); use an explicit --warmup-steps override if intended",
                total,
                args.warmup_steps,
            )
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        optimizer.zero_grad(set_to_none=True)
        vlm_had_gradients = False
        iterator = iter(loader)
        with metrics_path.open("a") as stream:
            for step in range(resume_step + 1, end_step + 1):
                started = time.monotonic()
                values, sources, positives, negatives = {}, [], [], []
                learning_rate = optimizer.param_groups[0]["lr"]
                for _ in range(args.gradient_accumulation):
                    batch = next(iterator).to(device)
                    with torch.no_grad():
                        keys = retriever(encoder(batch.observation))
                        context = memory.retrieve(
                            keys,
                            [(s.episode.dataset_id, s.episode.task_id) for s in batch.sources],
                            k=args.k,
                            exclude_episodes=[s.episode for s in batch.sources],
                        )
                        negative = (
                            training_negative_context(context, memory, rng)
                            if args.objective.adherence and args.objective.adherence_weight > 0
                            else None
                        )
                    if args.profile == "full_ft" and args.objective.prefix_conditioning:
                        live = resolver.encode(model, [context] + ([negative] if negative is not None else []), device)
                        context = live[0]
                        negative = live[1] if negative is not None else None
                        del live
                    output = compute_ra_loss(
                        model,
                        batch.observation,
                        batch.actions,
                        batch.action_mask,
                        context,
                        config=args.objective,
                        negative_context=negative,
                        rng=rng,
                    )
                    if not torch.isfinite(output.loss):
                        raise FloatingPointError(f"Non-finite RA loss at step {step}")
                    (output.loss / args.gradient_accumulation).backward()
                    for name, value in output.metrics().items():
                        values[name] = values.get(name, 0.0) + value / args.gradient_accumulation
                    sources.extend(dataclasses.asdict(source) for source in batch.sources)
                    positives.extend([[dataclasses.asdict(ref.source) for ref in row] for row in context.references])
                    if negative is not None:
                        negatives.extend(
                            [[dataclasses.asdict(ref.source) for ref in row] for row in negative.references]
                        )
                    # Release graph/output tensors before the next microbatch.
                    del output, context, negative
                vlm_had_gradients |= any(parameter.grad is not None for parameter in paligemma.parameters())
                grad_norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_norm, error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                record = {
                    "step": step,
                    "epoch": step / sampler.steps_per_epoch,
                    **values,
                    "learning_rate": learning_rate,
                    "grad_norm": float(grad_norm),
                    "effective_batch_size": len(sources),
                    "seconds": time.monotonic() - started,
                    "queries": sources,
                    "relevant": positives,
                    "irrelevant": negatives,
                }
                stream.write(json.dumps(record) + "\n")
                stream.flush()
                if step == resume_step + 1 or step % args.print_interval == 0 or step == end_step:
                    logger.info(
                        "step %d/%d loss=%.6f mse=%.6f margin=%.6f grad=%.4f lr=%.3g (%.2fs)",
                        step,
                        total,
                        values["loss"],
                        values["mse_loss"],
                        values["margin_loss"],
                        grad_norm,
                        learning_rate,
                        record["seconds"],
                    )
                if step % args.save_interval == 0 or step == end_step:
                    target = save_checkpoint(model, optimizer, scheduler, step, rng, args, contract, datasets)
                    logger.info("Saved %s", target)
        summary = {
            "optimizer_steps": end_step,
            "resumed_from_step": resume_step,
            "planned_steps": total,
            "completed": end_step == total,
            "profile": args.profile,
            "objective": dataclasses.asdict(args.objective),
            "trainable_parameters": trainable,
            "effective_batch_size": args.batch_size * args.gradient_accumulation,
            "steps_per_epoch": sampler.steps_per_epoch,
            "epochs_completed": end_step / sampler.steps_per_epoch,
            "optimization": recipe,
            "policy_vlm_had_gradients": vlm_had_gradients,
            "retrieval_has_gradients": any(p.grad is not None for m in (encoder, retriever) for p in m.parameters()),
            "live_demo_encoded_frames": resolver.encoded_frames,
            "weight_max_abs_change": {
                name: float((parameter.detach() - before[name]).abs().max()) for name, parameter in probes.items()
            },
            "device": str(device),
            "cuda_peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
            "cuda_peak_reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30 if device.type == "cuda" else 0,
            "gpu_memory_limit_gib": args.gpu_memory_limit_gib,
        }
        _json(args.vla_path / "progress.json", summary)
        if summary["completed"]:
            _json(args.vla_path / "completed.json", summary)
        return summary
