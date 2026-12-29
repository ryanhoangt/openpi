import copy
import json
from pathlib import Path

import pytest

from examples.libero import eval_state as state


@pytest.fixture
def contract():
    return {
        "task_ids": [0, 1],
        "num_trials_per_task": 2,
        "task_suite_name": "libero_spatial",
        "tasks": [{"task_id": 0, "description": "task zero"}, {"task_id": 1, "description": "task one"}],
    }


def completed(task=0, trial=0, *, success=True):
    return {
        "task_id": task,
        "trial_id": trial,
        "initial_state_id": trial,
        "status": "completed",
        "success": success,
        "video_path": "video.mp4",
    }


def test_resume_summary_error_retry_and_duplicate_prevention(tmp_path, contract):
    path = tmp_path / "results.json"
    with state.EvalResults(path, contract) as results:
        results.initialize()
        results.record(completed())
        results.record({"task_id": 0, "trial_id": 1, "initial_state_id": 1, "status": "error", "error": "disconnected"})
        assert results.state["summary"]["completed"] == 1
        assert results.state["status"] == "interrupted"
    with state.EvalResults(path, contract, resume=True) as results:
        assert results.completed(0, 0)
        assert not results.completed(0, 1)
        with pytest.raises(ValueError, match="already completed"):
            results.record(completed())
        results.record(completed(0, 1, success=False))
        results.record(completed(1, 0, success=False))
        results.record(completed(1, 1, success=True))
        assert results.state["status"] == "complete"
        assert results.state["summary"]["completed"] == 4
        assert results.state["summary"]["success_rate"] == 0.5


def test_lock_existing_results_and_contract_guard(tmp_path, contract):
    path = tmp_path / "results.json"
    with pytest.raises(ValueError, match="No results"), state.EvalResults(path, contract, resume=True):
        pass
    with state.EvalResults(path, contract) as results:
        results.initialize()
        with pytest.raises(BlockingIOError), state.EvalResults(path, contract, resume=True):
            pass
    with pytest.raises(ValueError, match="already exist"), state.EvalResults(path, contract):
        pass
    with (
        pytest.raises(ValueError, match="contract mismatch"),
        state.EvalResults(path, {**contract, "num_trials_per_task": 3}, resume=True),
    ):
        pass


def test_failed_atomic_write_preserves_previous_committed_results(tmp_path, contract, monkeypatch):
    path = tmp_path / "results.json"
    with state.EvalResults(path, contract) as results:
        results.initialize()
        original = path.read_bytes()
        with monkeypatch.context() as patch:

            def broken_replace(*_):
                raise OSError("disk unavailable")

            patch.setattr(Path, "replace", broken_replace)
            with pytest.raises(OSError, match="disk unavailable"):
                results.record(completed())
        assert path.read_bytes() == original
        assert not results.completed(0, 0)
        results.record(completed())
    assert not path.with_name("results.json.tmp").exists()


@pytest.mark.parametrize("bad", ["duplicate", "summary", "wrong_state"])
def test_inconsistent_ledgers_are_rejected(tmp_path, contract, bad):
    path = tmp_path / "results.json"
    with state.EvalResults(path, contract) as results:
        results.record(completed())
    value = json.loads(path.read_text())
    if bad == "duplicate":
        value["episodes"].append(copy.deepcopy(value["episodes"][0]))
    elif bad == "summary":
        value["summary"]["completed"] = 99
    else:
        value["episodes"][0]["initial_state_id"] = 1
    path.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Invalid|disagrees"), state.EvalResults(path, contract, resume=True):
        pass


def test_policy_identity_ignores_only_runtime_fields_and_tracks_local_manifest(tmp_path):
    checkpoint = tmp_path / "step_10000"
    checkpoint.mkdir()
    (checkpoint / "checkpoint.json").write_text('{"step":10000,"model_hash":"a"}')
    meta = {"checkpoint_path": str(checkpoint), "step": 10000, "pid": 1, "device": "cuda", "server_id": "a"}
    first = state.policy_identity(meta)
    assert first == state.policy_identity({**meta, "pid": 2, "device": "cpu", "server_id": "b"})
    assert first != state.policy_identity({**meta, "step": 20000})
    (checkpoint / "checkpoint.json").write_text('{"step":10000,"model_hash":"b"}')
    assert first != state.policy_identity(meta)
    with pytest.raises(ValueError, match="policy-id"):
        state.policy_identity({})
    assert state.policy_identity({}, "vanilla/checkpoint-abc")["policy_id"] == "vanilla/checkpoint-abc"


def make_legacy(tmp_path, *, count=3, error_at=None):
    video_root = tmp_path / "videos"
    timestamp = "2026_12_29-06_05_05"
    lines = [
        "INFO:root:Task suite: libero_spatial",
        f"INFO:root:Video output root: {video_root} (run timestamp: {timestamp})",
        "INFO:root:Evaluating on tasks: [0, 1]",
    ]
    for ordinal in range(1, count + 1):
        task, trial = divmod(ordinal - 1, 2)
        description = ("task zero", "task one")[task]
        folder = video_root / description.replace(" ", "_")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{timestamp}--episode={ordinal:03d}--success=False.mp4").write_bytes(b"saved video")
        lines.extend(
            ["\r 50%|progress\x1b[AINFO:root:", f"Task: {description}", f"INFO:root:Starting episode {trial + 1}..."]
        )
        if ordinal == error_at:
            lines.append("ERROR:root:Caught exception: server disconnected")
        lines.extend(["INFO:root:Success: False", f"INFO:root:# episodes completed so far: {ordinal}"])
    lines.extend(["INFO:root:\nTask: task one", "INFO:root:Starting episode 2..."])
    log = tmp_path / "legacy.log"
    log.write_text("\n".join(lines))
    return log, video_root


def test_legacy_import_only_adopts_confirmed_trials_and_retries_errors(tmp_path, contract):
    log, root = make_legacy(tmp_path, count=3, error_at=2)
    records, provenance = state.import_legacy(log, root, contract)
    assert len(records) == 3
    assert records[1]["status"] == "error"
    assert not provenance["original_policy_config_fingerprinted"]
    path = tmp_path / "results.json"
    with state.EvalResults(path, contract) as results:
        results.import_records(records, provenance)
        assert results.state["summary"]["completed"] == 2
        assert results.completed(1, 0)
        assert not results.completed(1, 1)


@pytest.mark.parametrize("bad", ["missing_video", "wrong_count", "wrong_suite", "multiple_runs"])
def test_ambiguous_legacy_input_is_rejected(tmp_path, contract, bad):
    log, root = make_legacy(tmp_path)
    if bad == "missing_video":
        next(root.glob("*/*.mp4")).unlink()
    elif bad == "wrong_count":
        contract["num_trials_per_task"] = 3
    elif bad == "wrong_suite":
        contract["task_suite_name"] = "libero_10"
    else:
        log.write_text(log.read_text() + "\n" + log.read_text())
    with pytest.raises(ValueError, match="legacy|Legacy|matching"):
        state.import_legacy(log, root, contract)
