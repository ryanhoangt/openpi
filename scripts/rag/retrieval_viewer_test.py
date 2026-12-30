import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pytest

from scripts.rag import retrieval_viewer_data as data


@pytest.fixture
def viewer_cache(tmp_path):
    directory = tmp_path / "cache" / "evaluation"
    directory.mkdir(parents=True)
    entries = []
    for ordinal, (task, episode) in enumerate([(0, 0), (0, 1), (1, 2)]):
        query = {"dataset_id": "test/libero", "episode_id": episode, "task_id": task}
        sources = [{"episode": {**query, "episode_id": episode + 10 + i}, "frame_id": i} for i in range(3)]
        metadata = {
            "schema_version": 1,
            "kind": "pi05_dataset_retrieval",
            "fingerprint": "fixture",
            "query_episode": query,
            "prompt": f"task {task}",
            "partition": "evaluation",
            "effective_top_k": 2,
            "memory_candidates": 3,
            "candidate_sources": sources,
            "excluded_query_episode": True,
        }
        images = np.zeros((3, 2, 8, 8, 3), dtype=np.uint8)
        images[:, 0, :, :, 0] = 80
        images[:, 1, :, :, 2] = 160
        actions = np.zeros((3, 10, 32), dtype=np.float32)
        mask = np.zeros_like(actions, dtype=bool)
        mask[:, :2, :7] = True
        payload = {
            "metadata_json": np.array(json.dumps(metadata)),
            "frame_indices": np.array([0, 5, 10]),
            "topk_indices": np.array([[0, 1], [1, 2], [2, 0]]),
            "topk_scores": np.array([[0.9, 0.8], [0.8, 0.79], [0.9, 0.5]], dtype=np.float32),
            "candidate_indices": np.arange(3),
            "query_images": images,
            "candidate_images": images,
            "query_actions": actions,
            "candidate_actions": actions,
            "query_action_mask": mask,
            "candidate_action_mask": mask,
        }
        filename = f"episode_{ordinal:06d}.npz"
        path = directory / filename
        np.savez_compressed(path, **payload)
        entries.append(
            {
                "ordinal": ordinal,
                "episode": query,
                "file": filename,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "queries": 3,
                "prompt": f"task {task}",
            }
        )
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "pi05_dataset_retrieval",
                "fingerprint": "fixture",
                "status": "complete",
                "entries": entries,
            }
        )
    )
    return directory


def _episode(directory):
    run = data.read_run(directory)
    entry = run["entries"][0]
    return data.read_episode(entry["path"], entry["sha256"], run["manifest"]["fingerprint"])


def test_snapshots_camera_selection_sources_and_scores(viewer_cache):
    assert data.discover_runs(viewer_cache.parent) == [str(viewer_cache)]
    episode = _episode(viewer_cache)
    assert data.paired_views(episode["query_images"][0], "Both").shape == (8, 16, 3)
    assert data.paired_views(episode["query_images"][0], "External")[0, 0, 0] == 80
    assert data.paired_views(episode["query_images"][0], "Wrist")[0, 0, 2] == 160
    trace = data.score_trace(episode)
    assert np.argmin(trace["score_gap"]) == 1
    assert trace["top1_memory"].tolist() == [0, 1, 2]
    assert data.candidate_row(episode, 2) == 2
    assert "episode 10" in data.source_label(episode["metadata"]["candidate_sources"][0])


@pytest.mark.parametrize("corruption", ["hash", "ranking", "frame", "source", "identity"])
def test_changed_cache_and_bad_provenance_are_rejected(viewer_cache, corruption):
    path = viewer_cache / "episode_000000.npz"
    run = data.read_run(viewer_cache)
    entry = run["entries"][0]
    with np.load(path, allow_pickle=False) as cache:
        payload = dict(cache)
    meta = json.loads(payload["metadata_json"].item())
    if corruption == "ranking":
        payload["topk_indices"][0, 0] = 999
    elif corruption == "frame":
        payload["frame_indices"][1] = 0
    elif corruption == "source":
        meta["candidate_sources"][0]["episode"] = meta["query_episode"]
    elif corruption == "identity":
        meta["fingerprint"] = "other"
    payload["metadata_json"] = np.array(json.dumps(meta))
    np.savez_compressed(path, **payload)
    digest = entry["sha256"] if corruption == "hash" else hashlib.sha256(path.read_bytes()).hexdigest()
    if corruption == "hash":
        path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="changed|ranking|identity|exclusion"):
        data.read_episode(path, digest, "fixture")


def _widget(app, kind, label):
    return next(item for item in getattr(app, kind) if item.label == label)


def test_streamlit_navigation_camera_episode_task_and_action_plot(viewer_cache, monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(sys, "argv", ["retrieval_viewer.py", "--cache-root", str(viewer_cache)])
    app = app_test.from_file(str(Path(__file__).with_name("retrieval_viewer.py"))).run(timeout=45)
    assert not app.exception
    assert not app.error
    assert app.session_state["query"] == 0
    _widget(app, "button", "Next →").click().run()
    assert app.session_state["query"] == 1
    _widget(app, "radio", "Camera").set_value("Wrist").run()
    _widget(app, "selectbox", "Episode").select(1).run()
    assert app.session_state["query"] == 0
    _widget(app, "selectbox", "Task").select(("test/libero", 1)).run()
    assert app.session_state["query"] == 0
    _widget(app, "checkbox", "Compare with query ground-truth actions").check().run()
    assert not app.exception
    assert not app.error
    _widget(app, "selectbox", "Action dimension").select(6).run()
    assert not app.exception
    assert not app.error


def test_viewer_empty_directory(tmp_path, monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(sys, "argv", ["retrieval_viewer.py", "--cache-root", str(tmp_path)])
    app = app_test.from_file(str(Path(__file__).with_name("retrieval_viewer.py"))).run(timeout=30)
    assert not app.exception
    assert not app.error
    assert any("No dataset-retrieval caches" in item.value for item in app.info)


def test_single_query_and_single_candidate(viewer_cache, monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    path = viewer_cache / "episode_000000.npz"
    with np.load(path, allow_pickle=False) as cache:
        payload = dict(cache)
    metadata = json.loads(payload.pop("metadata_json").item())
    metadata["effective_top_k"] = 1
    metadata["candidate_sources"] = metadata["candidate_sources"][:1]
    payload = {name: value[:1] for name, value in payload.items()}
    payload["topk_scores"] = payload["topk_scores"][:, :1]
    payload["topk_indices"] = payload["topk_indices"][:, :1]
    np.savez_compressed(path, metadata_json=np.array(json.dumps(metadata)), **payload)
    manifest_path = viewer_cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    entry = manifest["entries"][0]
    entry.update(sha256=hashlib.sha256(path.read_bytes()).hexdigest(), queries=1)
    manifest["entries"] = [entry]
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["retrieval_viewer.py", "--cache-root", str(viewer_cache)])
    app = app_test.from_file(str(Path(__file__).with_name("retrieval_viewer.py"))).run(timeout=30)
    assert not app.exception
    assert not app.error
    assert not app.slider
    assert _widget(app, "metric", "Top-1 - top-2").value == "N/A"


@pytest.fixture
def rollout_cache(viewer_cache):
    manifest_path = viewer_cache / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["kind"] = data.ROLLOUT_KIND
    for i, entry in enumerate(manifest["entries"]):
        path = viewer_cache / entry["file"]
        with np.load(path, allow_pickle=False) as cache:
            payload = dict(cache)
        metadata = json.loads(payload.pop("metadata_json").item())
        source = metadata.pop("query_episode")
        rollout = {
            "task_suite_name": "libero_10",
            "task_id": source["task_id"] + 5,
            "trial_id": source["episode_id"],
            "success": i == 1,
            "control_steps": 11,
        }
        retrieval_task = {key: source[key] for key in ("dataset_id", "task_id")}
        metadata.update(
            kind=data.ROLLOUT_KIND,
            rollout=rollout,
            retrieval_task=retrieval_task,
            excluded_query_episode=False,
            is_original_retrieval_trace=False,
        )
        payload.pop("query_actions")
        payload.pop("query_action_mask")
        payload["simulator_steps"] = payload["frame_indices"] + 10
        np.savez_compressed(path, metadata_json=np.array(json.dumps(metadata)), **payload)
        entry.pop("episode")
        entry.update(
            rollout=rollout, retrieval_task=retrieval_task, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
        )
    manifest_path.write_text(json.dumps(manifest))
    return viewer_cache


def test_rollout_reader_keeps_benchmark_and_memory_tasks_distinct(rollout_cache):
    run = data.read_run(rollout_cache)
    entry = run["entries"][0]
    assert data.task_key(entry) == ("libero_10", 5)
    assert data.episode_id(entry) == 0
    episode = _episode(rollout_cache)
    assert episode["metadata"]["retrieval_task"]["task_id"] == 0
    assert "query_actions" not in episode
    np.testing.assert_array_equal(episode["simulator_steps"], [10, 15, 20])


def test_rollout_viewer_navigation_outcome_and_no_query_actions(rollout_cache, monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    monkeypatch.setattr(sys, "argv", ["retrieval_viewer.py", "--cache-root", str(rollout_cache)])
    app = app_test.from_file(str(Path(__file__).with_name("retrieval_viewer.py"))).run(timeout=45)
    assert not app.exception
    assert not app.error

    assert any("recomputed from compressed MP4" in item.value for item in app.info)
    assert all(item.label != "Compare with query ground-truth actions" for item in app.checkbox)
    _widget(app, "button", "Next →").click().run()
    assert _widget(app, "metric", "Video frame").value == "5"
    _widget(app, "radio", "Camera").set_value("Wrist").run()
    _widget(app, "selectbox", "Trial").select(1).run()
    assert app.session_state["query"] == 0
    _widget(app, "radio", "Outcome").set_value("Success").run()
    assert _widget(app, "selectbox", "Trial").value == 1
    _widget(app, "radio", "Outcome").set_value("Failure").run()
    assert _widget(app, "selectbox", "Trial").value == 0
    assert not app.exception
    assert not app.error


def test_rollout_outcome_without_cached_matches(rollout_cache, monkeypatch):
    app_test = pytest.importorskip("streamlit.testing.v1").AppTest
    path = rollout_cache / "manifest.json"
    manifest = json.loads(path.read_text())
    for entry in manifest["entries"]:
        entry["rollout"]["success"] = False
    path.write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", ["retrieval_viewer.py", "--cache-root", str(rollout_cache)])
    app = app_test.from_file(str(Path(__file__).with_name("retrieval_viewer.py"))).run(timeout=45)
    _widget(app, "radio", "Outcome").set_value("Success").run()
    assert not app.exception
    assert not app.error
    assert any("No cached trials match this outcome" in item.value for item in app.info)
