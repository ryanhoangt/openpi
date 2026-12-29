"""Lossless online retrieval traces. Compatible with the Python 3.8 simulator."""

import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import uuid

import numpy as np

from examples.libero import eval_state


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def capability(server_metadata):
    value = server_metadata.get("retrieval_trace", {})
    if (
        value.get("schema_version") != 1
        or value.get("top_k", 0) < 1
        or value.get("policy_k", 0) < 1
        or value["policy_k"] > value["top_k"]
        or not value.get("memory_index_sha256")
        or not value.get("checkpoint_manifest_sha256")
        or not value.get("memory_identity")
    ):
        raise ValueError("Server has no online retrieval tracing; enable --retrieval-trace-top-k 10 on the RA server")
    return eval_state.canonical(value)


class TraceRun:
    """One locked trace manifest per evaluation run; results.json decides completion."""

    def __init__(self, directory, run_id, contract, server_metadata):
        self.directory = Path(directory)
        self.header = {
            "schema_version": 1,
            "kind": "pi05_rollout_retrieval_trace",
            "run_id": run_id,
            "eval_contract": eval_state.canonical(contract),
            "retrieval": capability(server_metadata),
            "camera_order": ["external", "wrist"],
            "image_space": "RGB uint8 after client rotation/resize, exactly as sent to the policy",
            "action_space": "unnormalized simulator delta actions; canonical OpenPI gripper; no ground truth",
            "step_convention": "zero-based; simulator steps include warmup, control steps exclude warmup",
        }
        self.fingerprint = hashlib.sha256(json.dumps(self.header, sort_keys=True).encode()).hexdigest()
        self.path = self.directory / "manifest.json"
        self.manifest = None
        self._lock = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        self._lock = (self.directory / ".trace.lock").open("a")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.path.exists():
                self.manifest = json.loads(self.path.read_text())
                if self.manifest.get("fingerprint") != self.fingerprint or any(
                    self.manifest.get(key) != value for key, value in self.header.items()
                ):
                    raise ValueError("Trace provenance/settings mismatch; choose a fresh retrieval trace directory")
            else:
                if any(p.name != ".trace.lock" for p in self.directory.iterdir()):
                    raise ValueError("Nonempty trace directory without a manifest")
                self.manifest = {**self.header, "fingerprint": self.fingerprint, "episodes": {}}
                eval_state.write_atomic_json(self.path, self.manifest)
            return self
        except BaseException:
            self._lock.close()
            self._lock = None
            raise

    def __exit__(self, *_):
        self._lock.close()

    def episode(self, task_id, trial_id, prompt):
        return TraceEpisode(self, task_id, trial_id, prompt)

    def publish(self, episode, *, status, success=None, error=None):
        if (
            status not in ("completed", "interrupted")
            or (status == "completed" and (type(success) is not bool or not episode.executed_actions))
            or (status == "interrupted" and (success is not None or not isinstance(error, str)))
        ):
            raise ValueError("Invalid trace completion/interruption status")
        if not episode.queries:
            return None
        metadata = {
            "schema_version": 1,
            "kind": self.header["kind"],
            "run_id": self.header["run_id"],
            "fingerprint": self.fingerprint,
            "task_id": episode.task_id,
            "trial_id": episode.trial_id,
            "prompt": episode.prompt,
            "status": status,
            "success": success,
            "error": error,
            "attempt_id": episode.attempt_id,
            "retrieval_task": episode.retrieval_task,
            "selected_sources": [q["selected_sources"] for q in episode.queries],
            "topk_sources": [q["topk_sources"] for q in episode.queries],
        }
        vectors = {
            "query_images": [q["images"] for q in episode.queries],
            "query_states": [q["state"] for q in episode.queries],
            "query_keys": [q["query_key"] for q in episode.queries],
            "predicted_actions": [q["actions"] for q in episode.queries],
            "selected_scores": [q["selected_scores"] for q in episode.queries],
            "topk_scores": [q["topk_scores"] for q in episode.queries],
            "topk_indices": [q["topk_indices"] for q in episode.queries],
        }
        payload = {name: np.stack(values) for name, values in vectors.items()}
        payload.update(
            metadata_json=np.array(json.dumps(metadata)),
            query_control_steps=np.asarray([q["control_step"] for q in episode.queries], dtype=np.int64),
            query_simulator_steps=np.asarray([q["simulator_step"] for q in episode.queries], dtype=np.int64),
            executed_actions=np.asarray(episode.executed_actions, dtype=payload["predicted_actions"].dtype).reshape(
                -1, 7
            ),
            executed_query_indices=np.asarray(episode.executed_query_indices, dtype=np.int64),
            executed_chunk_indices=np.asarray(episode.executed_chunk_indices, dtype=np.int64),
            executed_simulator_steps=np.asarray(episode.executed_simulator_steps, dtype=np.int64),
        )
        name = f"task_{episode.task_id:03d}_trial_{episode.trial_id:03d}_{episode.attempt_id}.npz"
        path = self.directory / name
        # A completed artifact is immutable, including when an interruption occurs
        # between its publication and the results-ledger commit.
        if path.exists():
            path = self.directory / (path.stem + "_" + uuid.uuid4().hex[:8] + ".npz")
        temporary = path.with_suffix(".npz.tmp")
        try:
            with temporary.open("wb") as stream:
                np.savez_compressed(stream, **payload)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
        reference = {
            "path": str(path.resolve()),
            "sha256": _digest(path),
            "status": status,
            "queries": len(episode.queries),
            "executed_steps": len(episode.executed_actions),
            "fingerprint": self.fingerprint,
        }
        manifest = copy.deepcopy(self.manifest)
        manifest["episodes"][f"{episode.task_id}:{episode.trial_id}"] = {
            **reference,
            "task_id": episode.task_id,
            "trial_id": episode.trial_id,
            "success": success,
            "attempt_id": episode.attempt_id,
        }
        eval_state.write_atomic_json(self.path, manifest)
        self.manifest = manifest
        return reference


class TraceEpisode:
    def __init__(self, run, task_id, trial_id, prompt):
        self.run, self.task_id, self.trial_id, self.prompt = run, task_id, trial_id, prompt
        self.attempt_id = uuid.uuid4().hex[:12]
        self.queries = []
        self.retrieval_task = None
        self.executed_actions, self.executed_query_indices = [], []
        self.executed_chunk_indices, self.executed_simulator_steps = [], []

    def query(self, request, response, *, control_step, simulator_step):
        if (
            control_step != len(self.executed_actions)
            or simulator_step != control_step + self.run.header["eval_contract"]["num_steps_wait"]
        ):
            raise ValueError("Query timestep does not match the executed rollout")
        trace = response.get("retrieval_trace", {})
        cap = self.run.header["retrieval"]
        if trace.get("schema_version") != 1 or trace.get("memory_index_sha256") != cap["memory_index_sha256"]:
            raise ValueError("Missing or incompatible online retrieval payload")
        task = {key: trace[key] for key in ("dataset_id", "task_id", "prompt")}
        if " ".join(task["prompt"].lower().split()) != " ".join(self.prompt.lower().split()):
            raise ValueError("Retrieval response prompt differs from the query")
        if self.retrieval_task is not None and self.retrieval_task != task:
            raise ValueError("Retrieval task changed inside one rollout")
        selected = eval_state.canonical(trace["selected_sources"])
        ranked = eval_state.canonical(trace["topk_sources"])
        scores = np.asarray(trace["topk_scores"], dtype=np.float32)
        selected_scores = np.asarray(trace["selected_scores"], dtype=np.float32)
        indices = np.asarray(trace["topk_indices"])
        key = np.asarray(trace["query_key"], dtype=np.float32)
        actions = np.asarray(response["actions"])
        images = np.stack([request["observation/image"], request["observation/wrist_image"]])
        state = np.asarray(request["observation/state"])
        if (
            scores.ndim != 1
            or not len(scores)
            or len(scores) > cap["top_k"]
            or indices.shape != scores.shape
            or not np.issubdtype(indices.dtype, np.integer)
            or (indices < 0).any()
            or len(np.unique(indices)) != len(indices)
            or len(ranked) != len(scores)
            or selected != ranked[: cap["policy_k"]]
            or len(selected) != cap["policy_k"]
            or selected_scores.shape != (cap["policy_k"],)
            or not np.isfinite(scores).all()
            or (np.diff(scores) > 1e-6).any()
            or not np.allclose(selected_scores, scores[: cap["policy_k"]], rtol=1e-5, atol=1e-6)
            or key.shape != (cap["memory_identity"]["key_dim"],)
            or not np.isfinite(key).all()
            or not np.isclose(np.linalg.norm(key), 1, rtol=1e-4, atol=1e-4)
            or images.ndim != 4
            or images.shape[0] != 2
            or images.shape[-1] != 3
            or images.dtype != np.uint8
            or state.shape != (8,)
            or not np.isfinite(state).all()
            or actions.ndim != 2
            or not len(actions)
            or actions.shape[-1] != 7
            or not np.isfinite(actions).all()
        ):
            raise ValueError("Invalid retrieval ranking/query/action payload")
        for source in ranked:
            ep = source["episode"]
            if ep["dataset_id"] != task["dataset_id"] or ep["task_id"] != task["task_id"] or source["frame_id"] < 0:
                raise ValueError("Ranked source does not belong to the resolved retrieval task")
        if self.queries and (key.shape, actions.shape, scores.shape, images.shape) != tuple(
            self.queries[0][name].shape for name in ("query_key", "actions", "topk_scores", "images")
        ):
            raise ValueError("Trace shapes changed inside one rollout")
        self.retrieval_task = task
        self.queries.append(
            {
                "control_step": control_step,
                "simulator_step": simulator_step,
                "images": images.copy(),
                "state": state.copy(),
                "actions": actions.copy(),
                "query_key": key.copy(),
                "selected_sources": selected,
                "selected_scores": selected_scores.copy(),
                "topk_sources": ranked,
                "topk_scores": scores.copy(),
                "topk_indices": indices.astype(np.int64),
            }
        )

    def executed(self, action, *, simulator_step, chunk_index):
        if not self.queries:
            raise ValueError("Cannot record an executed action without its policy query")
        action = np.asarray(action)
        query = len(self.queries) - 1
        if (
            simulator_step != len(self.executed_actions) + self.run.header["eval_contract"]["num_steps_wait"]
            or chunk_index != len(self.executed_actions) - self.queries[query]["control_step"]
            or not 0
            <= chunk_index
            < min(self.run.header["eval_contract"]["replan_steps"], len(self.queries[query]["actions"]))
        ):
            raise ValueError("Executed action timestep/chunk index is inconsistent")
        if not np.array_equal(action, self.queries[query]["actions"][chunk_index]):
            raise ValueError("Executed action differs from its recorded policy chunk")
        self.executed_actions.append(action.copy())
        self.executed_query_indices.append(query)
        self.executed_chunk_indices.append(chunk_index)
        self.executed_simulator_steps.append(simulator_step)

    def finish(self, *, status, success=None, error=None):
        return self.run.publish(self, status=status, success=success, error=error)


def validate_reference(reference, *, run_id, task_id, trial_id, success):
    """Validate a completed ledger reference without decoding large image arrays."""
    path = Path(reference["path"])
    if not path.is_file() or reference.get("status") != "completed" or _digest(path) != reference["sha256"]:
        raise ValueError("Completed retrieval trace is missing or changed")
    with np.load(path, allow_pickle=False) as payload:
        metadata = json.loads(payload["metadata_json"].item())
    if (
        metadata.get("kind") != "pi05_rollout_retrieval_trace"
        or metadata.get("schema_version") != 1
        or metadata.get("run_id") != run_id
        or metadata.get("task_id") != task_id
        or metadata.get("trial_id") != trial_id
        or metadata.get("status") != "completed"
        or metadata.get("success") != success
        or metadata.get("fingerprint") != reference.get("fingerprint")
    ):
        raise ValueError("Completed trace does not match its evaluation episode")
