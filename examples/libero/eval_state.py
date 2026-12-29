"""Episode-boundary LIBERO results and explicit import of the old evaluator logs.

Keep this module compatible with the Python 3.8 simulator environment and free
of simulator/model dependencies, so persistence can be exercised on CPU.
"""

import ast
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time
import uuid


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist"):
        return value.tolist()
    raise TypeError(f"Cannot store {type(value).__name__} in evaluation metadata")


def canonical(value):
    return json.loads(json.dumps(value, default=_json_default, sort_keys=True, allow_nan=False))


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def policy_identity(metadata, policy_id=None, *, require=True):
    """Ignore runtime addresses/processes, retain advertised model/retrieval settings."""
    stable = canonical(
        {k: v for k, v in metadata.items() if k not in ("pid", "server_id", "device", "retrieval_trace")}
    )
    if require and not policy_id and not any(k in stable for k in ("checkpoint_path", "checkpoint_sha256", "model_id")):
        raise ValueError("Server has no checkpoint identity; supply --args.policy-id identifying the exact weights")
    result = {"policy_id": policy_id, "server_metadata": stable}
    checkpoint = stable.get("checkpoint_path")
    if checkpoint and (Path(checkpoint) / "checkpoint.json").is_file():
        result["local_checkpoint_manifest_sha256"] = file_digest(Path(checkpoint) / "checkpoint.json")
    return result


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write_atomic_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w") as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def summarize(contract, records):
    per_task = {}
    for task_id in contract["task_ids"]:
        completed = [r for r in records if r["task_id"] == task_id and r["status"] == "completed"]
        successes = sum(r["success"] for r in completed)
        count = len(completed)
        per_task[str(task_id)] = {
            "completed": count,
            "successes": successes,
            "success_rate": successes / count if count else None,
        }
    count = sum(v["completed"] for v in per_task.values())
    successes = sum(v["successes"] for v in per_task.values())
    planned = len(contract["task_ids"]) * contract["num_trials_per_task"]
    return {
        "completed": count,
        "planned": planned,
        "successes": successes,
        "success_rate": successes / count if count else None,
        "per_task": per_task,
    }


class EvalResults:
    """A single locked JSON ledger; videos are committed before completed records."""

    def __init__(self, path, contract, *, resume=False):
        self.path = Path(path)
        self.contract = canonical(contract)
        self.resume = resume
        self.state = None
        self._lock = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = self.path.with_name(self.path.name + ".lock").open("a")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.path.exists():
                if not self.resume:
                    raise ValueError("Results already exist; use --args.resume or choose another --args.results-path")
                state = json.loads(self.path.read_text())
                if state.get("schema_version") != 1 or state.get("contract") != self.contract:
                    raise ValueError("Evaluation policy/config contract mismatch; choose a fresh results path")
                self._validate_records(state["episodes"])
                if state.get("summary") != summarize(self.contract, state["episodes"]):
                    raise ValueError("Evaluation summary disagrees with episode records")
                self.state = state
            else:
                if self.resume:
                    raise ValueError("No results to resume; old runs need --args.import-legacy-log")
                self.state = {
                    "schema_version": 1,
                    "run_id": uuid.uuid4().hex[:12],
                    "created_at": _utc_now(),
                    "contract": self.contract,
                    "episodes": [],
                }
            return self
        except BaseException:
            self._lock.close()
            self._lock = None
            raise

    def __exit__(self, *_):
        self._lock.close()
        self._lock = None

    def _validate_records(self, records):
        seen = set()
        for record in records:
            task, trial = record["task_id"], record["trial_id"]
            key = (task, trial)
            if (
                key in seen
                or type(task) is not int
                or type(trial) is not int
                or task not in self.contract["task_ids"]
                or not 0 <= trial < self.contract["num_trials_per_task"]
                or record.get("initial_state_id") != trial
                or record["status"] not in ("completed", "error")
                or (record["status"] == "completed" and type(record.get("success")) is not bool)
                or (record["status"] == "completed" and not isinstance(record.get("video_path"), str))
                or (record["status"] == "error" and not isinstance(record.get("error"), str))
            ):
                raise ValueError("Invalid or duplicate evaluation episode record")
            seen.add(key)

    def completed(self, task, trial):
        return any(
            r["task_id"] == task and r["trial_id"] == trial and r["status"] == "completed"
            for r in self.state["episodes"]
        )

    def _publish(self, state):
        state = canonical(state)
        self._validate_records(state["episodes"])
        state["summary"] = summarize(self.contract, state["episodes"])
        state["status"] = (
            "complete"
            if state["summary"]["completed"] == state["summary"]["planned"]
            else "interrupted"
            if any(r["status"] == "error" for r in state["episodes"])
            else "running"
        )
        write_atomic_json(self.path, state)
        self.state = state

    def initialize(self):
        if not self.path.exists():
            self._publish(self.state)

    def record(self, record):
        key = (record["task_id"], record["trial_id"])
        if self.completed(*key):
            raise ValueError("Episode is already completed")
        state = copy.deepcopy(self.state)
        state["episodes"] = [r for r in state["episodes"] if (r["task_id"], r["trial_id"]) != key]
        state["episodes"].append({**record, "recorded_at": _utc_now()})
        state["episodes"].sort(key=lambda r: (r["task_id"], r["trial_id"]))
        self._publish(state)

    def import_records(self, records, provenance):
        if self.state["episodes"] or self.path.exists():
            raise ValueError("Legacy import requires a fresh results path")
        state = copy.deepcopy(self.state)
        state.update(episodes=records, legacy_import=provenance)
        self._publish(state)


def import_legacy(log_path, video_root, contract):
    """Only import log-confirmed episodes whose video was saved by the old runner.

    Old logs never identified model weights/settings. Explicit invocation binds
    results to the caller's current contract and retains that provenance limit.
    """
    content = Path(log_path).read_bytes()
    text = content.decode("utf-8")
    text = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", text)
    headers = re.findall(r"Video output root: (.+?) \(run timestamp: ([0-9_]+-[0-9_]+)\)", text)
    suites = re.findall(r"Task suite: (\w+)", text)
    selections = re.findall(r"Evaluating on tasks: (\[[^\]\n]+\])", text)
    if len(headers) != 1 or suites != [contract["task_suite_name"]] or len(selections) != 1:
        raise ValueError("Legacy import needs the complete log of exactly one matching evaluation invocation")
    old_root, timestamp = headers[0]
    if (
        Path(old_root).resolve() != Path(video_root).resolve()
        or ast.literal_eval(selections[0]) != contract["task_ids"]
    ):
        raise ValueError("Legacy video root/task selection does not match evaluation arguments")
    tasks = {task["description"]: task["task_id"] for task in contract["tasks"]}
    if len(tasks) != len(contract["tasks"]):
        raise ValueError("Ambiguous legacy task descriptions")
    records, current, trial, pending, error = [], None, None, None, None
    for line in text.replace("\r", "\n").splitlines():
        task_match = re.search(r"(?:^|:)Task: (.+)$", line)
        start = re.search(r"Starting episode (\d+)\.\.\.", line)
        outcome = re.search(r"\bSuccess: (True|False)\s*$", line)
        counter = re.search(r"# episodes completed so far: (\d+)", line)
        if task_match:
            description = task_match[1].strip()
            if description not in tasks:
                raise ValueError("Unknown task in legacy log")
            current = tasks[description]
        elif start:
            trial, pending, error = int(start[1]) - 1, None, None
        elif "Caught exception:" in line:
            error = line.split("Caught exception:", 1)[1].strip()
        elif outcome:
            pending = outcome[1] == "True"
        elif counter:
            count = int(counter[1])
            if current is None or trial is None or pending is None or not 0 <= trial < contract["num_trials_per_task"]:
                raise ValueError("Incomplete legacy episode identity")
            expected = contract["task_ids"].index(current) * contract["num_trials_per_task"] + trial + 1
            if count != expected or count != len(records) + 1:
                raise ValueError("Legacy trial count/order differs from the requested evaluation")
            filename = f"{timestamp}--episode={count:03d}--success={pending}.mp4"
            videos = list(Path(video_root).glob("*/" + filename))
            description = next(t["description"] for t in contract["tasks"] if t["task_id"] == current)
            if (
                len(videos) != 1
                or videos[0].parent.name != description.replace(" ", "_")
                or not videos[0].stat().st_size
            ):
                raise ValueError(f"Missing/ambiguous saved video for legacy episode {count}")
            record = {
                "task_id": current,
                "trial_id": trial,
                "initial_state_id": trial,
                "status": "error" if error else "completed",
                "source": "legacy_log",
                "video_path": str(videos[0].resolve()),
                "control_steps": None,
            }
            if error:
                record["error"] = error
            else:
                record["success"] = pending
            records.append(record)
            pending = None
    if not records:
        raise ValueError("No log-confirmed legacy episodes found")
    return records, {
        "log_path": str(Path(log_path).resolve()),
        "log_sha256": hashlib.sha256(content).hexdigest(),
        "run_timestamp": timestamp,
        "original_policy_config_fingerprinted": False,
        "binding": "Explicit legacy import uses the supplied current policy/config; old logs cannot verify that identity",
    }
