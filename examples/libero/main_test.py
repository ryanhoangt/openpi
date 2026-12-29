import dataclasses
import json
from types import SimpleNamespace

import numpy as np
from openpi_client import websocket_client_policy
import pytest
import tyro

from examples.libero import main
from examples.libero.eval_state_test import make_legacy


@pytest.fixture
def runner(tmp_path, monkeypatch):
    harness = SimpleNamespace(
        visits=[],
        environments=[],
        fail=None,
        failure=RuntimeError,
        invalid_actions=False,
        video_failure=False,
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

        def infer(self, _):
            if harness.current == harness.fail:
                raise harness.failure("connection interrupted")
            chunk = np.zeros((5, 7), dtype=np.float32)
            if harness.invalid_actions:
                chunk[0, 0] = np.nan
            return {"actions": chunk}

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
