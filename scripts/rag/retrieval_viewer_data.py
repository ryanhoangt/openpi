"""Self-contained CPU cache readers; deliberately no Torch/OpenPI imports."""

import hashlib
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
ACTION_NAMES = ["x", "y", "z", "roll", "pitch", "yaw", "gripper"]


def resolve_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO / path


def file_token(path):
    stat = Path(path).stat()
    return stat.st_size, stat.st_mtime_ns


def discover_runs(root):
    root = resolve_path(root)
    paths = [root / "manifest.json"] if (root / "manifest.json").is_file() else sorted(root.glob("*/manifest.json"))
    return [str(path.parent) for path in paths]


def read_run(directory):
    directory = resolve_path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "pi05_dataset_retrieval":
        raise ValueError("Expected a pi05 dataset-retrieval cache")
    entries = []
    for entry in manifest["entries"]:
        name = entry["file"]
        if Path(name).name != name or not name.endswith(".npz"):
            raise ValueError("Invalid episode cache filename")
        path = directory / name
        if path.is_file():
            entries.append({**entry, "path": str(path)})
    return {"manifest": manifest, "entries": entries}


def read_episode(path, expected_sha256, fingerprint):
    path = Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Episode cache changed; regenerate it before inspecting retrieval")
    with np.load(path, allow_pickle=False) as cache:
        result = {name: cache[name] for name in cache.files if name != "metadata_json"}
        metadata = json.loads(cache["metadata_json"].item())
    if (
        metadata.get("schema_version") != 1
        or metadata.get("kind") != "pi05_dataset_retrieval"
        or metadata.get("fingerprint") != fingerprint
    ):
        raise ValueError("Episode cache identity mismatch")
    frames, scores, indices = (result[name] for name in ("frame_indices", "topk_scores", "topk_indices"))
    candidates = result["candidate_indices"]
    n, c = len(frames), len(candidates)
    if (
        frames.ndim != 1
        or not n
        or not c
        or not np.issubdtype(frames.dtype, np.integer)
        or (frames < 0).any()
        or (np.diff(frames) <= 0).any()
        or scores.shape != (n, metadata["effective_top_k"])
        or indices.shape != scores.shape
        or not np.issubdtype(indices.dtype, np.integer)
        or not np.issubdtype(candidates.dtype, np.integer)
        or len(np.unique(candidates)) != c
        or not np.isin(indices, candidates).all()
        or candidates.min() < 0
        or candidates.max() >= metadata["memory_candidates"]
        or not np.isfinite(scores).all()
        or (np.diff(scores, axis=1) > 1e-6).any()
        or len(metadata["candidate_sources"]) != c
    ):
        raise ValueError("Invalid retrieval ranking/frame arrays")
    for name, count in (("query", n), ("candidate", c)):
        images, actions, mask = (result[f"{name}_{suffix}"] for suffix in ("images", "actions", "action_mask"))
        if (
            images.ndim != 5
            or images.shape[:2] != (count, 2)
            or images.shape[-1] != 3
            or images.dtype != np.uint8
            or actions.ndim != 3
            or actions.shape[0] != count
            or actions.shape[-1] != 32
            or mask.shape != actions.shape
            or mask.dtype != bool
            or not np.isfinite(actions[mask]).all()
        ):
            raise ValueError("Invalid camera/action arrays")
    if result["query_actions"].shape[1:] != result["candidate_actions"].shape[1:]:
        raise ValueError("Query/demo action horizons differ")
    query_episode = metadata["query_episode"]
    for source in metadata["candidate_sources"]:
        episode = source["episode"]
        if (
            episode["dataset_id"] != query_episode["dataset_id"]
            or episode["task_id"] != query_episode["task_id"]
            or source["frame_id"] < 0
            or (metadata["excluded_query_episode"] and episode == query_episode)
        ):
            raise ValueError("Candidate source violates task/episode exclusion")
    result["metadata"] = metadata
    return result


def paired_views(views, camera):
    if camera == "External":
        return views[0]
    if camera == "Wrist":
        return views[1]
    return np.concatenate(views, axis=1)


def score_trace(episode):
    scores = episode["topk_scores"]
    result = {
        "frame": episode["frame_indices"],
        "top1_score": scores[:, 0],
        "top1_memory": episode["topk_indices"][:, 0],
    }
    if scores.shape[1] > 1:
        result.update(top2_score=scores[:, 1], score_gap=scores[:, 0] - scores[:, 1])
    return result


def candidate_row(episode, memory_index):
    rows = np.flatnonzero(episode["candidate_indices"] == memory_index)
    if len(rows) != 1:
        raise ValueError("Candidate not present in the cached snapshots")
    return int(rows[0])


def source_label(source):
    ep = source["episode"]
    return f"{ep['dataset_id']} · task {ep['task_id']} · episode {ep['episode_id']} · frame {source['frame_id']}"
