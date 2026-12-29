"""Load and serve RA-pi05 checkpoints through OpenPI's BasePolicy interface."""

from collections.abc import Mapping
import copy
import dataclasses
import json
import logging
import numbers
import pathlib
import threading
import time

import jax
import numpy as np
from openpi_client.base_policy import BasePolicy
import safetensors.torch
import torch

from openpi import transforms
from openpi.models import model as _model
from openpi.models.pi0_config import Pi0Config
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.rag.data import EpisodeRef
from openpi.rag.data import LiberoDataset
from openpi.rag.data import Partition
from openpi.rag.data import SplitManifest
from openpi.rag.data import load_norm_stats
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import MemoryIdentity
from openpi.rag.memory import file_sha256
from openpi.rag.memory import json_sha256
from openpi.rag.objectives import RAObjectiveConfig
from openpi.rag.objectives import sample_ra_actions
from openpi.rag.ravla import DemoPrefixConfig
from openpi.rag.ravla import RAPi05
from openpi.rag.retriever import ActionAwareRetriever
from openpi.rag.training import RawDemoResolver
from openpi.rag.training import load_checkpoint
from openpi.training import config

logger = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
class ArgsConfig:
    retriever_path: pathlib.Path
    memory_path: pathlib.Path
    checkpoint_path: pathlib.Path
    pretrained_model_path: pathlib.Path = pathlib.Path("checkpoints/pi05_base_pytorch")
    partition: Partition = "evaluation"
    k: int | None = None
    denoising_steps: int = 10
    device: str = "auto"
    seed: int = 0
    default_prompt: str | None = None
    debug_retrieval: bool = False
    retrieval_trace_top_k: int = 0  # 0 disables rollout tracing; independent of policy K.
    demo_cache_size: int = 32
    verify_memory_hashes: bool = True
    host: str = "0.0.0.0"
    port: int = 8000
    server_id: str | None = None

    def __post_init__(self):
        if (
            (self.k is not None and self.k < 1)
            or min(self.denoising_steps, self.demo_cache_size) < 1
            or self.retrieval_trace_top_k < 0
        ):
            raise ValueError("Expected positive k, denoising_steps and demo_cache_size")
        if self.partition not in ("train", "evaluation") or not 0 <= self.port <= 65535:
            raise ValueError("Invalid memory partition or port")


def _instruction(prompt: str) -> str:
    return " ".join(prompt.lower().split())


class TaskCatalog:
    """Exact instruction lookup after case/whitespace normalization; no fuzzy matching."""

    def __init__(self, memory: DemonstrationMemory):
        self.tasks = {}
        self.prompts = {}
        for record in memory.metadata["tasks"]:
            key = (record["dataset_id"], record["task_id"])
            prompt = record["prompt"]
            if not isinstance(prompt, str) or not _instruction(prompt):
                raise ValueError("Memory tasks need nonempty instructions")
            self.tasks[key] = prompt
            self.prompts.setdefault(_instruction(prompt), []).append(key)

    def resolve(self, obs: Mapping, *, default_prompt: str | None = None):
        prompt = obs.get("prompt")
        if prompt is not None and (not isinstance(prompt, str) or not _instruction(prompt)):
            raise ValueError("prompt must be a nonempty instruction string")
        task_info = obs.get("task")
        episode = None
        if task_info is not None:
            if not isinstance(task_info, Mapping) or not {"dataset_id", "task_id"} <= task_info.keys():
                raise ValueError("task needs dataset_id and task_id")
            if (
                not isinstance(task_info["dataset_id"], str)
                or not isinstance(task_info["task_id"], numbers.Integral)
                or isinstance(task_info["task_id"], bool)
            ):
                raise ValueError("Expected string dataset_id and integer task_id")
            task = (task_info["dataset_id"], int(task_info["task_id"]))
            if task not in self.tasks:
                raise ValueError(f"No memory for task {task}")
            if prompt is not None and _instruction(prompt) != _instruction(self.tasks[task]):
                raise ValueError("Explicit task and prompt do not match")
            if "episode_id" in task_info:
                value = task_info["episode_id"]
                if not isinstance(value, numbers.Integral) or isinstance(value, bool):
                    raise ValueError("episode_id must be an integer")
                episode = EpisodeRef(dataset_id=task[0], task_id=task[1], episode_id=int(value))
        else:
            prompt = prompt if prompt is not None else default_prompt
            if not isinstance(prompt, str) or not _instruction(prompt):
                raise ValueError("Supply a known prompt or explicit task metadata")
            candidates = self.prompts.get(_instruction(prompt), [])
            if len(candidates) != 1:
                raise ValueError("Unknown or ambiguous instruction; supply explicit task dataset_id/task_id")
            task = candidates[0]
        return task, self.tasks[task], episode


class RAPi05Policy(BasePolicy):
    """Unbatched LIBERO observations in, canonical simulator actions [horizon, 7] out.

    Every call builds its own prefix cache. The only persistent demo cache holds
    deterministic CPU observations. Full-FT prefixes are always produced by the
    loaded actor, independently of the fixed retrieval snapshot.
    """

    def __init__(self, model, encoder, retriever, memory, *, data_config, args, metadata, resolver=None):
        self.model, self.encoder, self.retriever, self.memory = model, encoder, retriever, memory
        self.args, self.resolver = args, resolver
        self.device = next(model.parameters()).device
        self.objective = RAObjectiveConfig(**metadata["objective"])
        self.profile = metadata["profile"]
        self.k = args.k or model.prefix_config.max_demos
        self.catalog = TaskCatalog(memory)
        self._input_transform = transforms.compose(
            [
                *data_config.data_transforms.inputs,
                transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.model_transforms.inputs,
            ]
        )
        self._output_transform = transforms.compose(
            [
                *data_config.model_transforms.outputs,
                transforms.Unnormalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
                *data_config.data_transforms.outputs,
            ]
        )
        for module in (model, encoder, retriever):
            module.requires_grad_(requires_grad=False).eval()
        self._lock = threading.Lock()
        self._generator = torch.Generator(device=self.device).manual_seed(args.seed)
        self._metadata = {
            **metadata,
            "memory_partition": memory.support.partition,
            "memory_identity": dataclasses.asdict(memory.identity),
            "k": self.k,
            "denoising_steps": args.denoising_steps,
            "action_shape": [model.config.action_horizon, 7],
            "tasks": [
                {"dataset_id": key[0], "task_id": key[1], "prompt": prompt}
                for key, prompt in sorted(self.catalog.tasks.items())
            ],
        }
        if args.retrieval_trace_top_k:
            if args.retrieval_trace_top_k < self.k:
                raise ValueError("Trace top-K must cover all policy-selected demonstrations")
            self._trace_records = {(r["dataset_id"], r["task_id"]): r for r in memory.metadata["tasks"]}
            self._metadata["retrieval_trace"] = {
                "schema_version": 1,
                "top_k": args.retrieval_trace_top_k,
                "policy_k": self.k,
                "policy_seed": args.seed,
                "memory_path": str(memory.directory.resolve()),
                "memory_index_sha256": file_sha256(memory.directory / "memory.json"),
                "memory_identity": dataclasses.asdict(memory.identity),
                "checkpoint_path": metadata["checkpoint_path"],
                "checkpoint_manifest_sha256": file_sha256(
                    pathlib.Path(metadata["checkpoint_path"]) / "checkpoint.json"
                ),
            }
        if args.default_prompt is not None:
            self.catalog.resolve({}, default_prompt=args.default_prompt)

    @property
    def metadata(self) -> dict:
        return copy.deepcopy(self._metadata)

    def reset(self):
        with self._lock:
            self._generator.manual_seed(self.args.seed)

    def _now(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        return time.monotonic()

    def _observation(self, obs, prompt):
        state = np.asarray(obs["observation/state"], dtype=np.float32)
        if state.shape != (8,) or not np.isfinite(state).all():
            raise ValueError("Expected finite unbatched LIBERO state [8]")
        inputs = {"observation/state": state.copy(), "prompt": prompt}
        for key in ("observation/image", "observation/wrist_image"):
            image = np.asarray(obs[key])
            if image.ndim != 3 or (image.shape[-1] != 3 and image.shape[0] != 3) or min(image.shape) < 1:
                raise ValueError("Expected RGB image in HWC or CHW format")
            if image.dtype != np.uint8 and (
                not np.issubdtype(image.dtype, np.floating)
                or not np.isfinite(image).all()
                or image.min() < 0
                or image.max() > 1
            ):
                raise ValueError("Images must be uint8 [0,255] or float [0,1]")
            inputs[key] = image.copy()
        inputs = self._input_transform(inputs)
        inputs["state"] = np.asarray(inputs["state"], dtype=np.float32)
        inputs["image_mask"] = {key: np.asarray(value, dtype=bool) for key, value in inputs["image_mask"].items()}
        observation = _model.Observation.from_dict(inputs)
        observation = jax.tree.map(
            lambda value: torch.from_numpy(np.asarray(value).copy())[None].to(self.device), observation
        )
        return dataclasses.replace(
            observation,
            images={key: image.permute(0, 3, 1, 2).contiguous() for key, image in observation.images.items()},
        )

    def infer(self, obs: dict, *, noise: np.ndarray | None = None) -> dict:
        with self._lock, torch.inference_mode():
            start = self._now()
            task, prompt, episode = self.catalog.resolve(obs, default_prompt=self.args.default_prompt)
            if self.memory.support.partition == "train" and episode is None:
                raise ValueError("Train-memory requests need task.episode_id for query episode exclusion")
            observation = self._observation(obs, prompt)
            prepared = self._now()
            keys = self.retriever(self.encoder(observation))
            context = self.memory.retrieve(keys, [task], k=self.k, exclude_episodes=[episode])
            retrieved = self._now()
            if self.profile == "full_ft" and self.objective.prefix_conditioning:
                context = self.resolver.encode(self.model, [context], self.device)[0]
            encoded = self._now()
            shape = (self.model.config.action_horizon, self.model.config.action_dim)
            if noise is None:
                noise_tensor = torch.randn((1, *shape), generator=self._generator, device=self.device)
            else:
                noise_array = np.asarray(noise, dtype=np.float32)
                if noise_array.shape != shape or not np.isfinite(noise_array).all():
                    raise ValueError(f"noise must be finite with shape {shape}")
                noise_tensor = torch.from_numpy(noise_array.copy())[None].to(self.device)
            actions = sample_ra_actions(
                self.model,
                self.device,
                observation,
                context,
                config=self.objective,
                noise=noise_tensor,
                num_steps=self.args.denoising_steps,
            )
            normalized = actions[0].float().cpu().numpy()
            sampled = self._now()
            result = self._output_transform({"state": observation.state[0].cpu().numpy(), "actions": normalized})
            result["actions"] = np.asarray(result["actions"], dtype=np.float32)
            if result["actions"].shape != (shape[0], 7) or not np.isfinite(result["actions"]).all():
                raise FloatingPointError("Non-finite or incorrectly shaped simulator actions")
            finished = self._now()
            result["policy_timing"] = {
                "preprocess_ms": (prepared - start) * 1000,
                "retrieval_ms": (retrieved - prepared) * 1000,
                "demo_encode_ms": (encoded - retrieved) * 1000,
                "sample_ms": (sampled - encoded) * 1000,
                "postprocess_ms": (finished - sampled) * 1000,
                "infer_ms": (finished - start) * 1000,
            }
            if self.args.debug_retrieval:
                result["retrieval"] = {
                    "dataset_id": task[0],
                    "task_id": task[1],
                    "scores": context.scores[0].float().cpu().numpy(),
                    "sources": [dataclasses.asdict(ref.source) for ref in context.references[0]],
                }
                logger.info("RA lookup %s: %s", task, result["retrieval"]["sources"])
            if self.args.retrieval_trace_top_k:
                result["retrieval_trace"] = self._retrieval_trace(keys, task, prompt, episode, context)
                traced = self._now()
                result["policy_timing"]["trace_ms"] = (traced - finished) * 1000
                result["policy_timing"]["infer_ms"] = (traced - start) * 1000
            return result

    def _retrieval_trace(self, keys, task, prompt, episode, context):
        record = self._trace_records[task]
        excluded = dataclasses.asdict(episode) if episode is not None else None
        available = sum(row["episode"] != excluded for row in record["sources"])
        k = min(self.args.retrieval_trace_top_k, available)
        _, indices, scores = self.memory.rank(keys, [task], k=k, exclude_episodes=[episode])[0]
        selected = [dataclasses.asdict(ref.source) for ref in context.references[0]]
        sources = [record["sources"][index] for index in indices]
        if sources[: self.k] != selected or not torch.allclose(scores[: self.k], context.scores[0].float().cpu()):
            raise RuntimeError("Diagnostic ranking disagrees with the demonstrations used by the policy")
        return {
            "schema_version": 1,
            "dataset_id": task[0],
            "task_id": task[1],
            "prompt": prompt,
            "memory_index_sha256": self._metadata["retrieval_trace"]["memory_index_sha256"],
            "query_key": keys[0].float().cpu().numpy(),
            "selected_sources": selected,
            "selected_scores": context.scores[0].float().cpu().numpy(),
            "topk_indices": np.asarray(indices, dtype=np.int64),
            "topk_sources": sources,
            "topk_scores": scores.numpy(),
        }


def _checkpoint_directory(path: pathlib.Path) -> pathlib.Path:
    if (path / "checkpoint.json").is_file():
        return path
    if (path / "latest.json").is_file():
        latest = json.loads((path / "latest.json").read_text())
        name = latest["checkpoint"]
        if pathlib.Path(name).name != name or not (path / name / "checkpoint.json").is_file():
            raise ValueError("Invalid latest checkpoint pointer")
        checkpoint = path / name
        if json.loads((checkpoint / "checkpoint.json").read_text())["step"] != latest["step"]:
            raise ValueError("Latest pointer step mismatch")
        return checkpoint
    raise ValueError("Expected an RA step directory or a run directory containing latest.json")


def _raw_datasets(memory, model_config, data_config, manifest):
    datasets = []
    for dataset_id in sorted({key[0] for key in memory.task_keys}):
        records = [record for record in memory.metadata["tasks"] if record["dataset_id"] == dataset_id]
        root = pathlib.Path(records[0]["dataset_root"])
        try:
            hashes = {
                name: file_sha256(root / "meta" / name) for name in ("info.json", "episodes.jsonl", "tasks.jsonl")
            }
        except FileNotFoundError as error:
            raise ValueError(f"Full-FT inference needs the raw demo dataset at {root}") from error
        if any(
            record["source_metadata_sha256"] != hashes or pathlib.Path(record["dataset_root"]) != root
            for record in records
        ):
            raise ValueError("Raw demo source metadata/root mismatch")
        dataset = LiberoDataset.from_lerobot(
            dataset_id=dataset_id,
            root=root,
            data_config=data_config,
            model_config=model_config,
            manifest=manifest,
            partition=memory.support.partition,
        )
        for record in records:
            if (
                record["dataset_schema"] != dataclasses.asdict(dataset.schema)
                or record["prompt"] != dataset.dataset.meta.tasks[record["task_id"]]
            ):
                raise ValueError("Raw demo schema/task instruction mismatch")
            for episode in memory.support.episodes:
                if (
                    episode.dataset_id == dataset_id
                    and episode.task_id == record["task_id"]
                    and (len(dataset.episode_frames(episode)) != record["episode_lengths"][str(episode.episode_id)])
                ):
                    raise ValueError("Raw demo episode length mismatch")
        datasets.append(dataset)
    return datasets


def create_policy(args: ArgsConfig) -> RAPi05Policy:
    checkpoint = _checkpoint_directory(args.checkpoint_path)
    metadata = json.loads((checkpoint / "checkpoint.json").read_text())
    contract = metadata["contract"]
    load_checkpoint(checkpoint, contract=contract)  # Verifies hashes; never unpickles optimizer state here.
    cfg = json.loads((checkpoint / "config.json").read_text())
    if cfg.get("architecture") != "RAPi05" or cfg.get("profile") not in ("frozen_vlm", "full_ft"):
        raise ValueError("Expected an identified RAPi05 checkpoint and training profile")
    identity = MemoryIdentity(**contract["memory_identity"])
    if any(cfg[key] != contract[key] for key in ("model", "prefix", "objective", "profile")):
        raise ValueError("Checkpoint architecture/objective/profile contract mismatch")
    model_config = Pi0Config(**cfg["model"])
    prefix_config, objective = DemoPrefixConfig(**cfg["prefix"]), RAObjectiveConfig(**cfg["objective"])
    if not model_config.pi05 or json_sha256(cfg["model"]) != identity.model_config_sha256:
        raise ValueError("Model configuration does not match retrieval identity")
    k = args.k or prefix_config.max_demos
    if k > prefix_config.max_demos:
        raise ValueError("k exceeds the checkpoint's trained demo capacity")
    if file_sha256(args.pretrained_model_path / "model.safetensors") != identity.base_weights_sha256:
        raise ValueError("Base checkpoint does not match the fixed retrieval snapshot")
    retriever_metadata = json.loads((args.retriever_path / "metadata.json").read_text())
    expected_files = {
        "model.safetensors": identity.retriever_weights_sha256,
        "config.json": identity.retriever_config_sha256,
        "norm_stats.json": identity.norm_stats_sha256,
        "split.json": identity.split_sha256,
        "metadata.json": contract["retriever_metadata_sha256"],
    }
    for name, digest in expected_files.items():
        if file_sha256(args.retriever_path / name) != digest:
            raise ValueError(f"Retriever artifact hash mismatch: {name}")
    if (
        retriever_metadata["snapshot_id"] != identity.snapshot_id
        or json_sha256(retriever_metadata["model_config"]) != identity.model_config_sha256
        or json_sha256(
            {key: retriever_metadata[key] for key in ("preprocessing", "use_quantile_norm", "video_backend")}
        )
        != identity.preprocessing_sha256
    ):
        raise ValueError("Retriever snapshot/preprocessing mismatch")
    if (
        file_sha256(checkpoint / "norm_stats.json") != identity.norm_stats_sha256
        or file_sha256(checkpoint / "split.json") != identity.split_sha256
    ):
        raise ValueError("Checkpoint normalization/split does not match retrieval")
    memory = DemonstrationMemory.load(
        args.memory_path,
        expected_identity=identity,
        expected_partition=args.partition,
        verify_hashes=args.verify_memory_hashes,
    )
    if any(record["entries"] < k for record in memory.metadata["tasks"]):
        raise ValueError("Insufficient memory entries for requested k")
    catalog = TaskCatalog(memory)
    if args.default_prompt is not None:
        catalog.resolve({}, default_prompt=args.default_prompt)
    manifest = SplitManifest.load(checkpoint / "split.json")
    stats = load_norm_stats(checkpoint, manifest=manifest)
    data_config = config.LeRobotLiberoDataConfig(assets=config.AssetsConfig(asset_id=".")).create(
        checkpoint, model_config
    )
    if data_config.use_quantile_norm != memory.metadata["preprocessing"]["use_quantile_norm"]:
        raise ValueError("Policy normalization mode does not match memory")
    data_config = dataclasses.replace(data_config, norm_stats=stats)
    datasets = (
        _raw_datasets(memory, model_config, data_config, manifest)
        if cfg["profile"] == "full_ft" and objective.prefix_conditioning
        else []
    )
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Select an available cpu/cuda device")
    logger.info("Loading RA checkpoint %s on %s with %s memory", checkpoint, device, args.partition)
    policy = PI0Pytorch(model_config)
    safetensors.torch.load_model(policy, args.pretrained_model_path / "model.safetensors")
    policy.paligemma_with_expert.to_bfloat16_for_selected_params(model_config.dtype)
    # Copy from the original base before restoring the trained actor.
    encoder = FrozenPi05Encoder.from_model(policy, snapshot_id=identity.snapshot_id)
    model = RAPi05(policy, prefix_config)
    safetensors.torch.load_model(model, checkpoint / "model.safetensors")
    if cfg["profile"] == "frozen_vlm":
        paligemma = policy.paligemma_with_expert.paligemma
        for frozen, live in (
            (encoder.vision_tower, paligemma.model.vision_tower),
            (encoder.projector, paligemma.model.multi_modal_projector),
            (encoder.text_embedding, paligemma.language_model.embed_tokens),
        ):
            live_values = live.state_dict()
            if any(not torch.equal(value, live_values[key]) for key, value in frozen.state_dict().items()):
                raise ValueError("Frozen-VLM checkpoint has changed image/text prefix weights")
    retriever = ActionAwareRetriever.from_pretrained(args.retriever_path, device=device)
    return RAPi05Policy(
        model.to(device),
        encoder.to(device),
        retriever,
        memory,
        data_config=data_config,
        args=args,
        resolver=RawDemoResolver(datasets, args.demo_cache_size) if datasets else None,
        metadata={
            "architecture": "RAPi05",
            "checkpoint_path": str(checkpoint.resolve()),
            "step": metadata["step"],
            "profile": cfg["profile"],
            "objective": dataclasses.asdict(objective),
            "device": str(device),
        },
    )
