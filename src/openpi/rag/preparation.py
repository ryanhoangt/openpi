"""Prepare task-disjoint LIBERO splits and train-only OpenPI normalization."""

from collections import Counter
import dataclasses
import hashlib
import json
import logging
import pathlib

import numpy as np

from openpi.models import pi0_config
from openpi.rag.data import EpisodeRef
from openpi.rag.data import LiberoDataset
from openpi.rag.data import LiberoSchema
from openpi.rag.data import SplitManifest
from openpi.rag.data import compute_norm_stats
from openpi.rag.data import save_norm_stats
from openpi.training import config

logger = logging.getLogger(__name__)
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


@dataclasses.dataclass(frozen=True)
class ArgsConfig:
    datasets_root: pathlib.Path
    output_path: pathlib.Path = pathlib.Path("assets/rag/gos_to_long")
    heldout_suite: str = "libero_10"
    config_name: str = "pi05_libero"

    def __post_init__(self):
        if self.heldout_suite not in SUITES:
            raise ValueError(f"heldout_suite must be one of {SUITES}")


def _hash(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _jsonl(path: pathlib.Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _suite_metadata(root: pathlib.Path, suite: str) -> tuple[list[EpisodeRef], dict]:
    """Validate local payload paths and identities before constructing a loader."""
    info = json.loads((root / "meta/info.json").read_text())
    if info["codebase_version"] != "v2.1":
        raise ValueError(f"Expected LeRobot v2.1: {root}")
    schema = LiberoSchema.from_features(info["features"])
    task_rows = _jsonl(root / "meta/tasks.jsonl")
    tasks = {row["task_index"]: row["task"] for row in task_rows}
    episodes = _jsonl(root / "meta/episodes.jsonl")
    if len(tasks) != len(task_rows) or len(tasks) != info["total_tasks"]:
        raise ValueError(f"Invalid task metadata: {root}")
    if len(episodes) != info["total_episodes"] or sorted(e["episode_index"] for e in episodes) != list(
        range(len(episodes))
    ):
        raise ValueError(f"Expected complete contiguous episode metadata: {root}")
    if sum(e["length"] for e in episodes) != info["total_frames"] or any(e["length"] < 1 for e in episodes):
        raise ValueError(f"Invalid episode lengths: {root}")
    names = {" ".join(name.lower().split()): index for index, name in tasks.items()}
    if len(names) != len(tasks):
        raise ValueError(f"Duplicate task descriptions: {root}")
    video_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    refs = []
    for episode in sorted(episodes, key=lambda e: e["episode_index"]):
        if len(episode["tasks"]) != 1 or episode["tasks"][0] not in tasks.values():
            raise ValueError(f"Expected one known task per episode: {root}, {episode}")
        index = episode["episode_index"]
        paths = {"episode_chunk": index // info["chunks_size"], "episode_index": index}
        parquet = root / info["data_path"].format(**paths)
        with parquet.open("rb") as stream:
            if stream.read(4) != b"PAR1":
                raise ValueError(f"Not a parquet payload (possibly a Git LFS pointer): {parquet}")
        for key in video_keys:
            video = root / info["video_path"].format(**paths, video_key=key)
            with video.open("rb") as stream:
                if stream.read(8)[4:] != b"ftyp":
                    raise ValueError(f"Not an MP4 payload (possibly a Git LFS pointer): {video}")
        task_id = names[" ".join(episode["tasks"][0].lower().split())]
        refs.append(EpisodeRef(f"ravla/{suite}", index, task_id))
    counts = Counter(ref.task_id for ref in refs)
    if set(counts) != set(tasks) or min(counts.values()) < 2:
        raise ValueError(f"Every task needs at least two demonstrations: {root}")
    return refs, {
        "dataset_id": f"ravla/{suite}",
        "root": str(root.resolve()),
        "schema": dataclasses.asdict(schema),
        "fps": info["fps"],
        "episodes": len(refs),
        "frames": info["total_frames"],
        "tasks": tasks,
        "episodes_per_task": dict(sorted(counts.items())),
        "metadata_sha256": {
            name: _hash(root / "meta" / name) for name in ("info.json", "episodes.jsonl", "tasks.jsonl")
        },
    }


def prepare_libero(args: ArgsConfig) -> dict:
    """Save one split, shared normalization and real-sample checks; never modify data."""
    if args.output_path.exists() and (not args.output_path.is_dir() or any(args.output_path.iterdir())):
        raise ValueError(f"Output already exists: {args.output_path}; choose a fresh --output-path")
    model_config = config.get_config(args.config_name).model
    if not isinstance(model_config, pi0_config.Pi0Config) or not model_config.pi05:
        raise ValueError("config_name must select a pi0.5 model")
    suites, refs = {}, {}
    for suite in SUITES:
        refs[suite], suites[suite] = _suite_metadata(args.datasets_root / suite, suite)
        logger.info("Validated %s: %d episodes, %d frames", suite, suites[suite]["episodes"], suites[suite]["frames"])
    train_suites = [suite for suite in SUITES if suite != args.heldout_suite]
    train_names = {" ".join(name.lower().split()) for suite in train_suites for name in suites[suite]["tasks"].values()}
    evaluation_names = {" ".join(name.lower().split()) for name in suites[args.heldout_suite]["tasks"].values()}
    if overlap := train_names & evaluation_names:
        raise ValueError(f"Task descriptions overlap across train and held-out suites: {sorted(overlap)}")
    manifest = SplitManifest(
        train=tuple(ref for suite in train_suites for ref in refs[suite]),
        evaluation=tuple(refs[args.heldout_suite]),
    )
    datasets = {}
    for suite in SUITES:
        dataset_id = suites[suite]["dataset_id"]
        data_config = config.LeRobotLiberoDataConfig(repo_id=dataset_id).create(args.output_path, model_config)
        datasets[suite] = LiberoDataset.from_lerobot(
            dataset_id=dataset_id,
            root=suites[suite]["root"],
            data_config=dataclasses.replace(data_config, norm_stats=None),
            model_config=model_config,
            manifest=manifest,
            partition="evaluation" if suite == args.heldout_suite else "train",
        )
    logger.info("Fitting shared statistics on train suites only: %s", train_suites)
    stats = compute_norm_stats([datasets[suite] for suite in train_suites])
    checks = []
    for suite, dataset in datasets.items():
        normalized = LiberoDataset(
            dataset.dataset,
            dataset_id=dataset.dataset_id,
            data_config=dataclasses.replace(dataset.data_config, norm_stats=stats),
            model_config=model_config,
            manifest=manifest,
            partition=dataset.partition,
        )
        for index in (0, len(normalized) - 1):
            sample = normalized[index]
            if not np.isfinite(sample.actions).all() or not np.isfinite(sample.observation.state).all():
                raise ValueError(f"Non-finite normalized sample: {sample.source}")
            if not all(np.isfinite(image).all() for image in sample.observation.images.values()):
                raise ValueError(f"Non-finite decoded image: {sample.source}")
            checks.append(
                {
                    "suite": suite,
                    "source": dataclasses.asdict(sample.source),
                    "prompt": sample.prompt,
                    "image_shapes": {key: list(image.shape) for key, image in sample.observation.images.items()},
                    "valid_action_timesteps": int(sample.action_mask[:, 0].sum()),
                }
            )
        logger.info("Decoded and normalized first/last selected samples: %s", suite)
    report = {
        "schema_version": 1,
        "config_name": args.config_name,
        "heldout_suite": args.heldout_suite,
        "train_suites": train_suites,
        "train_tasks": sum(len(suites[suite]["tasks"]) for suite in train_suites),
        "evaluation_tasks": len(suites[args.heldout_suite]["tasks"]),
        "train_episodes": len(manifest.train),
        "evaluation_episodes": len(manifest.evaluation),
        "normalization_frames": sum(len(datasets[suite]) for suite in train_suites),
        "evaluation_frames": len(datasets[args.heldout_suite]),
        "normalization": "OpenPI RunningStats on current train state/actions after repack/data transforms",
        "use_quantile_norm": datasets[train_suites[0]].data_config.use_quantile_norm,
        "action_convention": "LIBERO deltas; RA-VLA gripper converted from [0, 1] via 1 - 2*x before normalization; DTW remains raw",
        "image_orientation": "stored orientation preserved; LIBERO eval adapters rotate raw simulator images 180 degrees",
        "suites": suites,
        "sample_checks": checks,
    }
    save_norm_stats(args.output_path, stats, manifest)
    report["artifact_sha256"] = {name: _hash(args.output_path / name) for name in ("norm_stats.json", "split.json")}
    (args.output_path / "preparation.json").write_text(json.dumps(report, indent=2) + "\n")
    logger.info("Saved split, train-only normalization and validation report to %s", args.output_path)
    return report
