"""Recompute retrieval from paired rollout MP4s, without an actor or simulator."""

import dataclasses
import json
import logging
from pathlib import Path
import time

import av
from filelock import FileLock
import jax
import numpy as np
import torch

from openpi import transforms
from openpi.models import model as model_lib
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import file_sha256
from openpi.rag.memory import json_sha256
from openpi.rag.retrieval_diagnostics import candidate_snapshots
from openpi.rag.retrieval_diagnostics import load_memory_datasets
from openpi.rag.retrieval_diagnostics import load_retrieval_models

logger = logging.getLogger(__name__)
KIND = "pi05_rollout_retrieval_recomputed"


@dataclasses.dataclass(frozen=True)
class ArgsConfig:
    results_path: Path
    retriever_path: Path
    memory_path: Path
    output_dir: Path
    pretrained_model_path: Path = Path("checkpoints/pi05_base_pytorch")
    task_ids: tuple[int, ...] = ()  # Benchmark IDs, not memory IDs.
    trial_ids: tuple[int, ...] = (0,)
    top_k: int = 10
    frame_stride: int | None = None  # Inherit evaluator replan interval.
    max_queries_per_episode: int | None = None
    batch_size: int = 1
    device: str = "cpu"
    gpu_memory_limit_gib: float = 8.0
    dry_run: bool = False

    def __post_init__(self):
        if min(self.top_k, self.batch_size) < 1 or not self.trial_ids or min(self.trial_ids) < 0:
            raise ValueError("Expected positive K/batch size and nonnegative trial IDs")
        if any(x is not None and x < 1 for x in (self.frame_stride, self.max_queries_per_episode)):
            raise ValueError("Stride/query limits must be positive")
        if len(set(self.task_ids)) != len(self.task_ids) or len(set(self.trial_ids)) != len(self.trial_ids):
            raise ValueError("Task/trial selections must not contain duplicates")
        if not np.isfinite(self.gpu_memory_limit_gib) or self.gpu_memory_limit_gib <= 0:
            raise ValueError("GPU memory limit must be finite and positive")


def write_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def plan_rollouts(args, memory):
    results = json.loads(args.results_path.read_text())
    contract = results["contract"]
    server = contract["policy"]["server_metadata"]
    if (
        server.get("memory_identity") != dataclasses.asdict(memory.identity)
        or server.get("memory_partition") != "evaluation"
    ):
        raise ValueError("Evaluation retriever/memory identity differs from the supplied evaluation memory")
    if memory.metadata["model_config"].get("discrete_state_input", True):
        raise ValueError("Video-only retrieval requires image/text-only prompts (discrete_state_input=False)")
    stride = args.frame_stride or contract["replan_steps"]
    if stride < 1 or contract["num_steps_wait"] < 0 or contract["resize_size"] < 1:
        raise ValueError("Invalid evaluation frame settings")
    descriptions = {row["task_id"]: row["description"] for row in contract["tasks"]}
    tasks = list(args.task_ids) if args.task_ids else contract["task_ids"]
    if set(tasks) - descriptions.keys():
        raise ValueError("Unknown benchmark task selection")
    catalog = {}
    for record in memory.metadata["tasks"]:
        catalog.setdefault(" ".join(record["prompt"].lower().split()), []).append(record)
    selected = []
    for task in tasks:
        matches = catalog.get(" ".join(descriptions[task].lower().split()), [])
        if len(matches) != 1:
            raise ValueError("Unknown or ambiguous instruction in the memory task catalog")
        record = matches[0]
        for trial in args.trial_ids:
            rows = [
                r
                for r in results["episodes"]
                if r["task_id"] == task and r["trial_id"] == trial and r["status"] == "completed"
            ]
            if len(rows) != 1:
                raise ValueError(f"Need exactly one completed record for task {task} / trial {trial}")
            row = rows[0]
            if row.get("video_layout") != "external_left_wrist_right":
                raise ValueError("Rollout must have the paired external-left/wrist-right camera layout")
            video = Path(row["video_path"])
            if not video.is_file() or row["control_steps"] < 1:
                raise ValueError("Missing rollout video or invalid control-step count")
            frames = list(range(0, row["control_steps"], stride))[: args.max_queries_per_episode]
            selected.append(
                {
                    "rollout": {
                        "task_suite_name": contract["task_suite_name"],
                        "task_id": task,
                        "trial_id": trial,
                        "success": row["success"],
                        "control_steps": row["control_steps"],
                    },
                    "retrieval_task": {"dataset_id": record["dataset_id"], "task_id": record["task_id"]},
                    "prompt": record["prompt"],  # Serving resolves to the catalog's canonical prompt too.
                    "video_path": str(video.resolve()),
                    "video_sha256": file_sha256(video),
                    "frame_indices": frames,
                    "resize_size": contract["resize_size"],
                    "num_steps_wait": contract["num_steps_wait"],
                    "frame_stride": stride,
                }
            )
    return contract, selected


def decode_queries(plan):
    """Sequential decode preserves exact frame numbering, including B-frames."""
    wanted = set(plan["frame_indices"])
    selected = []
    decoded = 0
    fps = None
    with av.open(plan["video_path"]) as video:
        stream = video.streams.video[0]
        stream.codec_context.thread_count = 2
        fps = float(stream.average_rate) if stream.average_rate else None
        for index, frame in enumerate(video.decode(video=0)):
            decoded += 1
            if index not in wanted:
                continue
            pixels = frame.to_ndarray(format="rgb24")
            size = plan["resize_size"]
            if pixels.shape != (size, 2 * size, 3):
                raise ValueError("Video frame dimensions do not match the paired-camera evaluation settings")
            selected.append(np.stack((pixels[:, :size], pixels[:, size:])))
    if decoded != plan["rollout"]["control_steps"] or len(selected) != len(wanted):
        raise ValueError(f"Video/frame alignment mismatch: decoded {decoded} frames")
    return np.stack(selected), fps


class VideoQueryEncoder:
    def __init__(self, dataset, encoder, retriever, device):
        if dataset.model_config.discrete_state_input:
            raise ValueError("Video queries cannot supply a state-dependent prompt")
        cfg = dataset.data_config
        self.prepare = transforms.compose(
            [
                *cfg.data_transforms.inputs,
                transforms.Normalize(cfg.norm_stats, use_quantiles=cfg.use_quantile_norm),
                *cfg.model_transforms.inputs,
            ]
        )
        self.encoder, self.retriever, self.device = encoder, retriever, device

    @torch.no_grad()
    def __call__(self, views, prompt):
        observations = []
        for pair in views:
            # State is required by Observation's schema but never read by the
            # frozen image/text encoder. State-tokenized models are rejected.
            inputs = self.prepare(
                {
                    "observation/image": pair[0],
                    "observation/wrist_image": pair[1],
                    "observation/state": np.zeros(8, dtype=np.float32),
                    "prompt": prompt,
                }
            )
            inputs["state"] = np.asarray(inputs["state"], dtype=np.float32)
            inputs["image_mask"] = {key: np.asarray(value, dtype=bool) for key, value in inputs["image_mask"].items()}
            observations.append(model_lib.Observation.from_dict(inputs))
        batch = jax.tree.map(lambda *values: torch.from_numpy(np.stack(values)).to(self.device), *observations)
        batch = dataclasses.replace(
            batch, images={key: value.permute(0, 3, 1, 2).contiguous() for key, value in batch.images.items()}
        )
        return self.retriever(self.encoder(batch))


def export_rollout(args, memory, dataset, plan, encoder, retriever, *, device, fingerprint):
    started = time.perf_counter()
    views, fps = decode_queries(plan)
    decoded = time.perf_counter()
    query_encoder = VideoQueryEncoder(dataset, encoder, retriever, device)
    task = (plan["retrieval_task"]["dataset_id"], plan["retrieval_task"]["task_id"])
    record = next(r for r in memory.metadata["tasks"] if (r["dataset_id"], r["task_id"]) == task)
    k = min(args.top_k, record["entries"])
    keys, scores, indices = [], [], []
    encode_seconds = 0.0
    for start in range(0, len(views), args.batch_size):
        then = time.perf_counter()
        query = query_encoder(views[start : start + args.batch_size], plan["prompt"])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        encode_seconds += time.perf_counter() - then
        ranking = memory.rank(query, [task] * len(query), k=k)  # Online trials are not dataset episodes.
        keys.extend(query.float().cpu().numpy())
        indices.extend(row[1] for row in ranking)
        scores.extend(row[2].numpy() for row in ranking)
        if start == 0 or (start // args.batch_size + 1) % 10 == 0 or len(keys) == len(views):
            logger.info(
                "Task %d trial %d: %d/%d queries, encoder %.2f query/s",
                plan["rollout"]["task_id"],
                plan["rollout"]["trial_id"],
                len(keys),
                len(views),
                len(keys) / encode_seconds,
            )
    encoded = time.perf_counter()
    candidates, sources = candidate_snapshots(memory, dataset, record, indices)
    completed = time.perf_counter()
    timing = {
        "decode_seconds": decoded - started,
        "encode_seconds": encode_seconds,
        "ranking_and_transfer_seconds": encoded - decoded - encode_seconds,
        "candidate_seconds": completed - encoded,
        "total_seconds": completed - started,
        "encoder_queries_per_second": len(keys) / encode_seconds,
    }
    metadata = {
        "schema_version": 1,
        "kind": KIND,
        "fingerprint": fingerprint,
        "rollout": plan["rollout"],
        "retrieval_task": plan["retrieval_task"],
        "prompt": plan["prompt"],
        "partition": "evaluation",
        "requested_top_k": args.top_k,
        "effective_top_k": k,
        "excluded_query_episode": False,
        "memory_candidates": record["entries"],
        "candidate_sources": sources,
        "memory_identity": dataclasses.asdict(memory.identity),
        "is_original_retrieval_trace": False,
        "query_source": "decoded_mp4_recomputed",
        "video_path": plan["video_path"],
        "video_sha256": plan["video_sha256"],
        "video_fps": fps,
        "frame_stride": plan["frame_stride"],
        "timing": timing,
    }
    return {
        "metadata_json": np.array(json.dumps(metadata)),
        "frame_indices": np.array(plan["frame_indices"], dtype=np.int64),
        "simulator_steps": np.array(plan["frame_indices"], dtype=np.int64) + plan["num_steps_wait"],
        "query_images": views,
        "queries": np.stack(keys),
        "topk_indices": np.array(indices, dtype=np.int64),
        "topk_scores": np.stack(scores),
        **candidates,
    }


def run_export(args: ArgsConfig):
    memory = DemonstrationMemory.load(args.memory_path, expected_partition="evaluation")
    contract, plans = plan_rollouts(args, memory)
    signature = {
        "schema_version": 1,
        "kind": KIND,
        "memory_sha256": file_sha256(args.memory_path / "memory.json"),
        "eval_contract": contract,
        "plans": plans,
        "top_k": args.top_k,
        "batch_size": args.batch_size,
    }
    fingerprint = json_sha256(signature)
    result = {
        "episodes": len(plans),
        "queries": sum(len(p["frame_indices"]) for p in plans),
        "fingerprint": fingerprint,
        "output_dir": str(args.output_dir.resolve()),
    }
    if args.dry_run:
        return result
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
                raise ValueError("Rollout cache settings/source mismatch; choose a fresh output directory")
        elif any(args.output_dir.iterdir()):
            raise ValueError("Nonempty output directory without a manifest")
        write_json(path, manifest)
        entries = {e["ordinal"]: e for e in manifest["entries"]}
        datasets = encoder = retriever = None
        model_load_seconds = 0.0
        for ordinal, plan in enumerate(plans):
            destination = args.output_dir / f"episode_{ordinal:06d}.npz"
            if ordinal in entries:
                if file_sha256(destination) != entries[ordinal]["sha256"]:
                    raise ValueError("Cached rollout changed; choose a fresh output directory")
                logger.info(
                    "Skipping completed task %d trial %d", plan["rollout"]["task_id"], plan["rollout"]["trial_id"]
                )
                continue
            if encoder is None:
                then = time.perf_counter()
                datasets = load_memory_datasets(memory)
                encoder, retriever = load_retrieval_models(args, memory, device)
                model_load_seconds = time.perf_counter() - then
            payload = export_rollout(
                args,
                memory,
                datasets[plan["retrieval_task"]["dataset_id"]],
                plan,
                encoder,
                retriever,
                device=device,
                fingerprint=fingerprint,
            )
            temporary = destination.with_suffix(".npz.tmp")
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **payload)
            temporary.replace(destination)
            meta = json.loads(payload["metadata_json"].item())
            entries[ordinal] = {
                "ordinal": ordinal,
                "rollout": plan["rollout"],
                "retrieval_task": plan["retrieval_task"],
                "file": destination.name,
                "sha256": file_sha256(destination),
                "queries": len(payload["frame_indices"]),
                "prompt": plan["prompt"],
                "timing": meta["timing"],
            }
            manifest["entries"] = [entries[i] for i in sorted(entries)]
            manifest["model_load_seconds"] = model_load_seconds
            manifest["status"] = "running"
            write_json(path, manifest)
            del payload
        manifest["status"] = "complete"
        write_json(path, manifest)
    return {
        **result,
        "status": "complete",
        "model_load_seconds": model_load_seconds,
        "processing_seconds": sum(e["timing"]["total_seconds"] for e in entries.values()),
    }
