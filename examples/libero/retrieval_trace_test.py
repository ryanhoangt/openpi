import copy
import json

import numpy as np
import pytest

from examples.libero import retrieval_trace as trace


def metadata():
    return {
        "retrieval_trace": {
            "schema_version": 1,
            "top_k": 10,
            "policy_k": 1,
            "policy_seed": 0,
            "memory_index_sha256": "a" * 64,
            "checkpoint_manifest_sha256": "b" * 64,
            "memory_identity": {"key_dim": 2},
            "memory_path": "/memory",
            "checkpoint_path": "/checkpoint",
        }
    }


def response(prompt="task zero", task_id=7):
    sources = [
        {"episode": {"dataset_id": "test/memory", "task_id": task_id, "episode_id": 12 + i}, "frame_id": i * 4}
        for i in range(2)
    ]
    return {
        "actions": np.arange(35, dtype=np.float32).reshape(5, 7) / 100,
        "retrieval_trace": {
            "schema_version": 1,
            "dataset_id": "test/memory",
            "task_id": task_id,
            "prompt": prompt,
            "memory_index_sha256": "a" * 64,
            "query_key": np.array([1, 0], dtype=np.float32),
            "selected_sources": sources[:1],
            "selected_scores": np.array([0.9], dtype=np.float32),
            "topk_sources": sources,
            "topk_indices": np.array([4, 2]),
            "topk_scores": np.array([0.9, 0.8], dtype=np.float32),
        },
    }


def request():
    return {
        "observation/image": np.arange(48, dtype=np.uint8).reshape(4, 4, 3),
        "observation/wrist_image": 255 - np.arange(48, dtype=np.uint8).reshape(4, 4, 3),
        "observation/state": np.arange(8, dtype=np.float32),
        "prompt": "task zero",
    }


@pytest.fixture
def trace_run(tmp_path):
    with trace.TraceRun(tmp_path / "trace", "run", {"num_steps_wait": 10, "replan_steps": 3}, metadata()) as run:
        yield run


@pytest.mark.parametrize("steps", [2, 4])
def test_lossless_query_alignment_and_truncated_action_chunks(trace_run, steps):
    episode = trace_run.episode(0, 1, "task zero")  # Benchmark task 0 is memory task 7.
    req, reply = request(), response()
    for step in range(steps):
        if step % 3 == 0:
            episode.query(req, reply, control_step=step, simulator_step=10 + step)
        episode.executed(reply["actions"][step % 3], simulator_step=10 + step, chunk_index=step % 3)
    ref = episode.finish(status="completed", success=False)
    trace.validate_reference(ref, run_id="run", task_id=0, trial_id=1, success=False)
    with np.load(ref["path"], allow_pickle=False) as payload:
        meta = json.loads(payload["metadata_json"].item())
        assert meta["retrieval_task"]["task_id"] == 7
        np.testing.assert_array_equal(payload["query_images"][0, 0], req["observation/image"])
        np.testing.assert_array_equal(payload["query_images"][0, 1], req["observation/wrist_image"])
        np.testing.assert_array_equal(payload["query_simulator_steps"], np.arange(0, steps, 3) + 10)
        np.testing.assert_array_equal(payload["executed_simulator_steps"], np.arange(steps) + 10)
        np.testing.assert_array_equal(payload["executed_chunk_indices"], np.arange(steps) % 3)
        np.testing.assert_array_equal(payload["executed_query_indices"], np.arange(steps) // 3)
        np.testing.assert_array_equal(payload["executed_actions"], reply["actions"][np.arange(steps) % 3])
        assert len(payload["predicted_actions"]) == (steps + 2) // 3
        assert "ground_truth_actions" not in payload


@pytest.mark.parametrize("bad", ["missing", "hash", "ranking", "key", "source", "indices", "actions", "timestep"])
def test_malformed_server_payloads_fail_without_publishing(trace_run, bad):
    episode = trace_run.episode(0, 0, "task zero")
    reply = response()
    if bad == "missing":
        del reply["retrieval_trace"]
    elif bad == "hash":
        reply["retrieval_trace"]["memory_index_sha256"] = "different"
    elif bad == "ranking":
        reply["retrieval_trace"]["selected_sources"] = reply["retrieval_trace"]["topk_sources"][1:]
    elif bad == "key":
        reply["retrieval_trace"]["query_key"] *= 2
    elif bad == "source":
        reply["retrieval_trace"]["topk_sources"][1]["episode"]["task_id"] = 999
    elif bad == "indices":
        reply["retrieval_trace"]["topk_indices"][:] = 2
    elif bad == "actions":
        reply["actions"][0, 0] = np.nan
    with pytest.raises(ValueError, match="payload|ranking|task|timestep"):
        episode.query(request(), reply, control_step=0, simulator_step=11 if bad == "timestep" else 10)
    assert not trace_run.manifest["episodes"]


def test_partial_attempts_are_separate_and_resume_guard_checks_provenance(tmp_path):
    directory = tmp_path / "trace"
    contract = {"num_steps_wait": 10, "replan_steps": 3}
    with trace.TraceRun(directory, "run", contract, metadata()) as run:
        episode = run.episode(0, 0, "task zero")
        episode.query(request(), response(), control_step=0, simulator_step=10)
        partial = episode.finish(status="interrupted", error="disconnected before execution")
        with np.load(partial["path"], allow_pickle=False) as payload:
            assert payload["executed_actions"].shape == (0, 7)
        with pytest.raises(ValueError, match="missing or changed"):
            trace.validate_reference(partial, run_id="run", task_id=0, trial_id=0, success=False)
    changed = copy.deepcopy(metadata())
    changed["retrieval_trace"]["memory_index_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="provenance/settings"), trace.TraceRun(directory, "run", contract, changed):
        pass
    with trace.TraceRun(directory, "run", contract, metadata()) as run:
        episode = run.episode(0, 0, "task zero")
        episode.query(request(), response(), control_step=0, simulator_step=10)
        episode.executed(response()["actions"][0], simulator_step=10, chunk_index=0)
        complete = episode.finish(status="completed", success=False)
        assert complete["path"] != partial["path"]
        assert len(run.manifest["episodes"]) == 1
        assert run.manifest["episodes"]["0:0"]["status"] == "completed"


def test_failed_trace_write_never_publishes_an_episode(trace_run, monkeypatch):
    episode = trace_run.episode(0, 0, "task zero")
    episode.query(request(), response(), control_step=0, simulator_step=10)
    episode.executed(response()["actions"][0], simulator_step=10, chunk_index=0)

    def broken_write(*_, **__):
        raise OSError("trace disk unavailable")

    monkeypatch.setattr(np, "savez_compressed", broken_write)
    with pytest.raises(OSError, match="disk unavailable"):
        episode.finish(status="completed", success=False)
    assert not list(trace_run.directory.glob("*.npz*"))
    assert not trace_run.manifest["episodes"]
