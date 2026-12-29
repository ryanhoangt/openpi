import dataclasses

import numpy as np
import pytest
from safetensors import safe_open
import torch
import tyro

from openpi.rag.data import EpisodeRef
from openpi.rag.memory_building import run_build
from openpi.rag.memory_building_test import trained as _trained
from openpi.rag.retrieval_diagnostics import ArgsConfig
from openpi.rag.retrieval_diagnostics import run_export
from scripts.rag import retrieval_viewer_data as viewer

trained = _trained


@pytest.fixture
def diagnostic(trained):
    memory = run_build(trained.args)
    args = ArgsConfig(
        retriever_path=trained.args.retriever_path,
        memory_path=trained.args.memory_path,
        output_dir=trained.args.memory_path.parent / "diagnostics",
        pretrained_model_path=trained.args.pretrained_model_path,
        frame_stride=2,
        include_support_queries=True,
        batch_size=2,
        device="cpu",
    )
    return args, memory, trained


def _cache(args):
    run = viewer.read_run(args.output_dir)
    entry = run["entries"][0]
    return viewer.read_episode(entry["path"], entry["sha256"], run["manifest"]["fingerprint"])


def test_export_matches_policy_ranking_and_raw_sources(diagnostic):
    args, memory, _ = diagnostic
    result = run_export(args)
    assert result["status"] == "complete"
    assert result["episodes"] == 2
    episode = _cache(args)
    meta = episode["metadata"]
    assert meta["effective_top_k"] < args.top_k  # Clipped after whole-episode exclusion.
    query_ep = meta["query_episode"]
    task = (query_ep["dataset_id"], query_ep["task_id"])
    reference = memory.retrieve(
        torch.from_numpy(episode["queries"]),
        [task] * len(episode["queries"]),
        k=meta["effective_top_k"],
        exclude_episodes=[EpisodeRef(**query_ep)] * len(episode["queries"]),
    )
    np.testing.assert_allclose(episode["topk_scores"], reference.scores.numpy(), atol=1e-6)
    for indices, refs in zip(episode["topk_indices"], reference.references, strict=True):
        for index, ref in zip(indices, refs, strict=True):
            row = viewer.candidate_row(episode, index)
            assert meta["candidate_sources"][row] == dataclasses.asdict(ref.source)
            assert meta["candidate_sources"][row]["episode"] != query_ep
    np.testing.assert_array_equal(episode["frame_indices"], [0, 2])
    assert episode["query_images"].shape == (2, 2, 224, 224, 3)
    # Fixture episode 0/frame 2 has external intensity 10 and wrist intensity 10.
    assert np.max(np.abs(episode["query_images"][1].astype(int) - 10)) <= 1
    assert episode["query_actions"].shape == (2, 10, 32)
    assert not episode["query_action_mask"][:, :, 7:].any()
    assert episode["candidate_action_mask"].dtype == bool


def test_rank_does_not_load_large_prefix_rows(diagnostic, monkeypatch):
    _, memory, _ = diagnostic
    task = memory.task_keys[0]
    episode = next(ep for ep in memory.support.episodes if (ep.dataset_id, ep.task_id) == task)
    record = next(r for r in memory.metadata["tasks"] if (r["dataset_id"], r["task_id"]) == task)
    with safe_open(memory.directory / record["file"], framework="pt") as f:
        query = f.get_tensor("keys")[:1]
    monkeypatch.setattr(memory, "_gather_context", lambda _: pytest.fail("Ranking must not load prefix rows"))
    result = memory.rank(query, [task], exclude_episodes=[episode])
    assert len(result[0][1]) == 1
    with pytest.raises(ValueError, match="explicit query episodes"):
        memory.rank(query, [task])


def test_cache_resume_skips_encoder_and_refuses_changed_settings(diagnostic):
    args, _, trained = diagnostic
    run_export(args)
    calls = len(trained.calls)
    first = (args.output_dir / "manifest.json").read_bytes()
    run_export(args)
    assert len(trained.calls) == calls
    assert (args.output_dir / "manifest.json").read_bytes() == first
    with pytest.raises(ValueError, match="settings/source mismatch"):
        run_export(dataclasses.replace(args, frame_stride=1))
    path = args.output_dir / "episode_000000.npz"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Cached episode changed"):
        run_export(args)


def test_dry_run_selection_and_bad_retriever_fail_before_encoder(diagnostic):
    args, _, trained = diagnostic
    count = len(trained.calls)
    assert run_export(dataclasses.replace(args, dry_run=True))["episodes"] == 2
    assert not args.output_dir.exists()
    assert len(trained.calls) == count
    with pytest.raises(ValueError, match="Unknown task"):
        run_export(dataclasses.replace(args, task_ids=(999,)))
    with pytest.raises(ValueError, match="No matching queries"):
        run_export(dataclasses.replace(args, include_support_queries=False))
    (args.retriever_path / "model.safetensors").write_bytes(b"different retriever")
    with pytest.raises(ValueError, match="Retriever artifact mismatch"):
        run_export(args)
    assert len(trained.calls) == count


def test_cli_keeps_debug_k_independent_of_policy(tmp_path):
    args = tyro.cli(
        ArgsConfig,
        args=[
            "--retriever-path",
            str(tmp_path),
            "--memory-path",
            str(tmp_path),
            "--output-dir",
            str(tmp_path),
            "--top-k",
            "10",
            "--task-ids",
            "0",
            "2",
            "--max-queries-per-episode",
            "3",
        ],
    )
    assert args.top_k == 10
    assert args.task_ids == (0, 2)
    assert args.max_queries_per_episode == 3
