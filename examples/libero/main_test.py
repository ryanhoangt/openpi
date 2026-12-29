import dataclasses
import json
from types import SimpleNamespace

import numpy as np
from openpi_client import websocket_client_policy
import pytest
import tyro

from examples.libero import main
from examples.libero import retrieval_trace
from examples.libero.eval_state_test import make_legacy
from examples.libero.retrieval_trace_test import metadata as trace_metadata
from examples.libero.retrieval_trace_test import response as trace_response


@pytest.fixture
def runner(tmp_path, monkeypatch):
    harness = SimpleNamespace(
        visits=[],
        environments=[],
        fail=None,
        failure=RuntimeError,
        invalid_actions=False,
        video_failure=False,
        trace_factory=None,
        step_interrupt=None,
        metadata={"checkpoint_path": "/test/checkpoint_10000", "step": 10000, "pid": 1},
        states={t: np.array([[t * 10], [t * 10 + 1]], dtype=np.float32) for t in (0, 1)},
    )
    bddl = tmp_path / "task.bddl"
    bddl.write_text("test task")

    class Suite:
        n_tasks = 2

        def get_task(self, task):
            return SimpleNamespace(language=("task zero", "task one")[task], task_id=task)

        def get_task_init_states(self, task):
            return harness.states[task]

    class Client:
        def get_server_metadata(self):
            return harness.metadata

        def infer(self, request):
            if harness.current == harness.fail:
                raise harness.failure("connection interrupted")
            chunk = np.zeros((5, 7), dtype=np.float32)
            if harness.invalid_actions:
                chunk[0, 0] = np.nan
            result = {"actions": chunk}
            if harness.trace_factory is not None:
                result["retrieval_trace"] = harness.trace_factory(request, chunk)
            return result

    class Environment:
        def __init__(self, task):
            self.task = task
            self.closed = False
            harness.environments.append(self)

        def reset(self):
            self.steps = 0

        def set_init_state(self, value):
            trial = int(value[0]) % 10
            self.trial = trial
            harness.current = (self.task, trial)
            harness.visits.append(harness.current)
            return self.observation()

        def observation(self):
            return {
                "agentview_image": np.zeros((8, 8, 3), dtype=np.uint8),
                "robot0_eye_in_hand_image": np.zeros((8, 8, 3), dtype=np.uint8),
                "robot0_eef_pos": np.zeros(3),
                "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
                "robot0_gripper_qpos": np.zeros(2),
            }

        def step(self, _):
            self.steps += 1
            if harness.step_interrupt == (self.task, self.trial, self.steps):
                raise KeyboardInterrupt("simulation interrupted")
            return self.observation(), 0, self.trial == 0 and self.steps >= 2, {}

        def close(self):
            self.closed = True

    def write_video(path, images, fps):
        if harness.video_failure:
            raise OSError("video disk unavailable")
        assert len(images) > 0
        assert fps == 10
        path.write_bytes(b"committed video")

    monkeypatch.setattr(main, "_get_suite", lambda _: Suite())
    monkeypatch.setattr(main, "_task_path", lambda _: bddl)
    monkeypatch.setattr(main, "_get_libero_env", lambda task, *_: (Environment(task.task_id), task.language))
    monkeypatch.setattr(websocket_client_policy, "WebsocketClientPolicy", lambda *_: Client())
    monkeypatch.setattr(main.imageio, "mimwrite", write_video)
    harness.args = main.Args(
        video_out_path=str(tmp_path / "videos"), resize_size=8, replan_steps=1, num_trials_per_task=2, num_steps_wait=1
    )
    harness.results = tmp_path / "videos/results.json"
    return harness


@pytest.mark.parametrize("interruption", [RuntimeError, KeyboardInterrupt])
def test_interrupted_run_resumes_exact_trial_ids_without_double_counting(runner, interruption):
    runner.fail, runner.failure = (0, 1), interruption
    with pytest.raises(interruption, match="connection interrupted"):
        main.eval_libero(runner.args)
    state = json.loads(runner.results.read_text())
    assert state["summary"]["completed"] == 1
    assert all(env.closed for env in runner.environments)
    runner.fail = None
    runner.visits.clear()
    runner.metadata["pid"] = 2  # Restarting a server process is allowed.
    main.eval_libero(dataclasses.replace(runner.args, resume=True))
    assert runner.visits == [(0, 1), (1, 0), (1, 1)]
    state = json.loads(runner.results.read_text())
    assert state["status"] == "complete"
    assert state["summary"]["completed"] == 4
    assert state["summary"]["success_rate"] == 0.5
    previous = runner.results.read_bytes()
    runner.visits.clear()
    main.eval_libero(dataclasses.replace(runner.args, resume=True))
    assert not runner.visits
    assert runner.results.read_bytes() == previous


@pytest.mark.parametrize("change", ["seed", "replan", "checkpoint", "memory", "init_states", "bddl"])
def test_changed_experiment_is_rejected_before_rollout(runner, change, monkeypatch, tmp_path):
    main.eval_libero(runner.args)
    args = dataclasses.replace(runner.args, resume=True)
    if change == "seed":
        args = dataclasses.replace(args, seed=8)
    elif change == "replan":
        args = dataclasses.replace(args, replan_steps=2)
    elif change == "checkpoint":
        runner.metadata["step"] = 20000
    elif change == "memory":
        runner.metadata["memory_identity"] = {"retriever": "changed"}
    elif change == "init_states":
        runner.states[0][0, 0] = 999
    else:
        task = tmp_path / "changed.bddl"
        task.write_text("changed task")
        monkeypatch.setattr(main, "_task_path", lambda _: task)
    runner.visits.clear()
    with pytest.raises(ValueError, match="contract mismatch"):
        main.eval_libero(args)
    assert not runner.visits


@pytest.mark.parametrize("failure", ["video", "actions"])
def test_infrastructure_error_is_not_a_completed_failure(runner, failure):
    runner.video_failure = failure == "video"
    runner.invalid_actions = failure == "actions"
    with pytest.raises((OSError, ValueError), match="disk unavailable|finite"):
        main.eval_libero(runner.args)
    result = json.loads(runner.results.read_text())
    assert result["summary"]["completed"] == 0
    assert result["episodes"][0]["status"] == "error"
    assert all(env.closed for env in runner.environments)


def test_import_only_does_not_run_simulator_and_can_resume(runner, tmp_path):
    log, root = make_legacy(tmp_path)
    args = dataclasses.replace(runner.args, video_out_path=str(root), import_legacy_log=str(log), import_only=True)
    main.eval_libero(args)
    assert not runner.visits
    assert not runner.environments
    assert json.loads(runner.results.read_text())["summary"]["completed"] == 3
    main.eval_libero(dataclasses.replace(args, import_legacy_log=None, import_only=False, resume=True))
    assert runner.visits == [(1, 1)]
    result = json.loads(runner.results.read_text())
    assert result["summary"]["completed"] == 4
    assert result["legacy_import"]["original_policy_config_fingerprinted"] is False


def test_resume_cli_flags_and_legacy_exclusion():
    args = tyro.cli(main.Args, args=["--resume", "--results-path", "results.json"])
    assert args.resume
    assert args.results_path == "results.json"
    with pytest.raises(ValueError, match="once"):
        main.Args(resume=True, import_legacy_log="old.log")


def test_unidentified_server_keeps_fresh_eval_usable_and_requires_id_for_resume(runner):
    runner.metadata = {}
    main.eval_libero(runner.args)
    assert json.loads(runner.results.read_text())["summary"]["completed"] == 4
    with pytest.raises(ValueError, match="policy-id"):
        main.eval_libero(dataclasses.replace(runner.args, resume=True))


@pytest.fixture
def traced_runner(runner):
    runner.metadata.update(trace_metadata())
    runner.args = dataclasses.replace(
        runner.args, retrieval_trace_dir=str(runner.results.parent / "traces"), replan_steps=3
    )

    def payload(request, actions):
        value = trace_response(request["prompt"], task_id=runner.current[0] + 7)
        value["actions"] = actions
        return value["retrieval_trace"]

    runner.trace_factory = payload
    return runner


def test_rollout_trace_references_and_early_termination(traced_runner):
    runner = traced_runner
    main.eval_libero(runner.args)
    state = json.loads(runner.results.read_text())
    for record in state["episodes"]:
        ref = record["retrieval_trace"]
        retrieval_trace.validate_reference(
            ref,
            run_id=state["run_id"],
            task_id=record["task_id"],
            trial_id=record["trial_id"],
            success=record["success"],
        )
        with np.load(ref["path"], allow_pickle=False) as payload:
            assert len(payload["executed_actions"]) == record["control_steps"]
            np.testing.assert_array_equal(
                payload["executed_actions"],
                payload["predicted_actions"][payload["executed_query_indices"], payload["executed_chunk_indices"]],
            )
            if record["trial_id"] == 0:
                assert payload["predicted_actions"].shape == (1, 5, 7)
                assert payload["executed_actions"].shape == (1, 7)
    assert state["summary"]["completed"] == 4


def test_interrupted_trace_is_not_reused_on_resume(traced_runner):
    runner = traced_runner
    runner.step_interrupt = (0, 1, 3)
    with pytest.raises(KeyboardInterrupt, match="simulation interrupted"):
        main.eval_libero(runner.args)
    state = json.loads(runner.results.read_text())
    partial = next(r["retrieval_trace"] for r in state["episodes"] if r["status"] == "error")
    assert partial["status"] == "interrupted"
    assert partial["executed_steps"] == 1
    assert state["summary"]["completed"] == 1
    runner.step_interrupt = None
    runner.visits.clear()
    main.eval_libero(dataclasses.replace(runner.args, resume=True))
    assert runner.visits == [(0, 1), (1, 0), (1, 1)]
    state = json.loads(runner.results.read_text())
    retry = next(r for r in state["episodes"] if (r["task_id"], r["trial_id"]) == (0, 1))
    assert retry["retrieval_trace"]["path"] != partial["path"]
    assert state["summary"]["completed"] == 4


def test_enabling_trace_on_resume_does_not_rerun_old_completed_trials(traced_runner):
    runner = traced_runner
    capability = runner.metadata.pop("retrieval_trace")
    runner.fail = (0, 1)
    untraced = dataclasses.replace(runner.args, retrieval_trace_dir=None)
    with pytest.raises(RuntimeError, match="connection interrupted"):
        main.eval_libero(untraced)
    runner.fail = None
    runner.metadata["retrieval_trace"] = capability
    runner.visits.clear()
    main.eval_libero(dataclasses.replace(runner.args, resume=True))
    assert runner.visits == [(0, 1), (1, 0), (1, 1)]
    state = json.loads(runner.results.read_text())
    assert sum("retrieval_trace" in r for r in state["episodes"]) == 3
    assert state["summary"]["completed"] == 4


@pytest.mark.parametrize("bad", ["corrupt_file", "changed_memory"])
def test_completed_trace_corruption_or_changed_provenance_prevents_resume(traced_runner, bad):
    runner = traced_runner
    main.eval_libero(runner.args)
    runner.visits.clear()
    if bad == "corrupt_file":
        record = json.loads(runner.results.read_text())["episodes"][0]
        from pathlib import Path

        path = Path(record["retrieval_trace"]["path"])
        path.write_bytes(path.read_bytes() + b"changed")
    else:
        runner.metadata["retrieval_trace"]["memory_index_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="changed|provenance/settings"):
        main.eval_libero(dataclasses.replace(runner.args, resume=True))
    assert not runner.visits


def test_missing_trace_capability_fails_before_any_rollout(runner):
    with pytest.raises(ValueError, match="retrieval-trace-top-k"):
        main.eval_libero(dataclasses.replace(runner.args, retrieval_trace_dir=str(runner.results.parent / "traces")))
    assert not runner.visits
    assert not runner.results.exists()


def test_trace_write_failure_does_not_count_an_episode(traced_runner, monkeypatch):
    def broken_write(*_, **__):
        raise OSError("trace disk unavailable")

    monkeypatch.setattr(retrieval_trace.np, "savez_compressed", broken_write)
    with pytest.raises(OSError, match="trace disk unavailable"):
        main.eval_libero(traced_runner.args)
    state = json.loads(traced_runner.results.read_text())
    assert state["summary"]["completed"] == 0
    assert state["episodes"][0]["status"] == "error"


def test_rollout_video_pairs_cameras_without_changing_policy_inputs():
    external = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    wrist = 255 - external
    requests = []
    observation = {
        "agentview_image": external,
        "robot0_eye_in_hand_image": wrist,
        "robot0_eef_pos": np.zeros(3),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0]),
        "robot0_gripper_qpos": np.zeros(2),
    }

    class Environment:
        def reset(self):
            self.steps = 0

        def set_init_state(self, _):
            return observation

        def step(self, _):
            self.steps += 1
            return observation, 0, self.steps == 4, {}

    class Client:
        def infer(self, request):
            requests.append(request)
            return {"actions": np.zeros((2, 7), dtype=np.float32)}

    args = main.Args(resize_size=8, num_steps_wait=2, replan_steps=2)
    success, steps, frames = main._rollout(args, Environment(), np.zeros(1), "task", Client(), 3)  # noqa: SLF001
    assert success
    assert steps == len(frames) == 2  # Warmup is excluded; only the two control frames are saved.
    assert len(requests) == 1
    expected_external = external[::-1, ::-1]
    expected_wrist = wrist[::-1, ::-1]
    for frame in frames:
        assert frame.shape == (8, 16, 3)
        assert frame.dtype == np.uint8
        np.testing.assert_array_equal(frame[:, :8], expected_external)
        np.testing.assert_array_equal(frame[:, 8:], expected_wrist)
    np.testing.assert_array_equal(requests[0]["observation/image"], expected_external)
    np.testing.assert_array_equal(requests[0]["observation/wrist_image"], expected_wrist)
