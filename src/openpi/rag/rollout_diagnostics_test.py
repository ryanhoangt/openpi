import dataclasses
import json
from types import SimpleNamespace

import av
import numpy as np
import pytest
import torch
import tyro

from openpi.rag import policy
from openpi.rag.memory_building import run_build
from openpi.rag.memory_building_test import trained as _trained
from openpi.rag.retrieval_diagnostics import load_memory_datasets
from openpi.rag.retrieval_diagnostics import load_retrieval_models
from openpi.rag.rollout_diagnostics import ArgsConfig
from openpi.rag.rollout_diagnostics import VideoQueryEncoder
from openpi.rag.rollout_diagnostics import decode_queries
from openpi.rag.rollout_diagnostics import plan_rollouts
from openpi.rag.rollout_diagnostics import run_export
from scripts.rag import retrieval_viewer_data as viewer

trained = _trained


@pytest.fixture
def rollout(trained, tmp_path):
    memory = run_build(dataclasses.replace(trained.args, partition="evaluation", num_trajs_per_task=1, frame_stride=2))
    video = tmp_path / "rollout.mp4"
    with av.open(str(video), "w") as container:
        stream = container.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = 64, 32, "yuv420p"
        for i in range(6):
            pixels = np.zeros((32, 64, 3), dtype=np.uint8)
            pixels[:16, :32, 0] = 80 + i * 10  # Asymmetry catches accidental rotation.
            pixels[:, 32:, 2] = 180
            for packet in stream.encode(av.VideoFrame.from_ndarray(pixels, format="rgb24")):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    contract = {
        "task_suite_name": "libero_10",
        "task_ids": [0],  # Benchmark 0 resolves to memory task 2, by prompt.
        "tasks": [{"task_id": 0, "description": "turn on the stove"}],
        "resize_size": 32,
        "replan_steps": 2,
        "num_steps_wait": 10,
        "policy": {
            "server_metadata": {
                "memory_identity": dataclasses.asdict(memory.identity),
                "memory_partition": "evaluation",
            }
        },
    }
    results = tmp_path / "results.json"
    results.write_text(
        json.dumps(
            {
                "contract": contract,
                "episodes": [
                    {
                        "task_id": 0,
                        "trial_id": 4,
                        "status": "completed",
                        "success": False,
                        "control_steps": 6,
                        "video_path": str(video),
                        "video_layout": "external_left_wrist_right",
                    }
                ],
            }
        )
    )
    args = ArgsConfig(
        results_path=results,
        retriever_path=trained.args.retriever_path,
        memory_path=memory.directory,
        output_dir=tmp_path / "cache",
        pretrained_model_path=trained.args.pretrained_model_path,
        trial_ids=(4,),
        batch_size=2,
    )
    return args, memory, trained


def test_video_decode_alignment_camera_order_and_memory_mapping(rollout):
    args, memory, _ = rollout
    _, plans = plan_rollouts(args, memory)
    plan = plans[0]
    assert plan["rollout"]["task_id"] == 0
    assert plan["retrieval_task"]["task_id"] == 2
    assert plan["frame_indices"] == [0, 2, 4]
    views, fps = decode_queries(plan)
    assert views.shape == (3, 2, 32, 32, 3)
    assert fps == 10
    assert views[2, 0, :16, :, 0].mean() > views[0, 0, :16, :, 0].mean() + 30
    assert views[0, 0, 16:, :, 0].mean() < 5
    assert views[0, 1, :, :, 2].mean() > 170
    with pytest.raises(ValueError, match="alignment mismatch"):
        decode_queries({**plan, "rollout": {**plan["rollout"], "control_steps": 7}})


def test_video_query_matches_serving_without_robot_state(rollout):
    args, memory, _ = rollout
    value = json.loads(args.results_path.read_text())
    value["contract"]["tasks"][0]["description"] = " TURN ON THE STOVE "
    args.results_path.write_text(json.dumps(value))
    _, plans = plan_rollouts(args, memory)
    plan = plans[0]
    assert plan["prompt"] == "turn on the stove"  # Same canonical text as TaskCatalog.resolve().
    views, _ = decode_queries(plan)
    device = torch.device("cpu")
    encoder, head = load_retrieval_models(args, memory, device)
    dataset = load_memory_datasets(memory)[plan["retrieval_task"]["dataset_id"]]
    query_encoder = VideoQueryEncoder(dataset, encoder, head, device)
    actual = query_encoder(views, plan["prompt"])
    serving = SimpleNamespace(_input_transform=query_encoder.prepare, device=device)
    with torch.no_grad():
        expected = torch.cat(
            [
                head(
                    encoder(
                        policy.RAPi05Policy._observation(  # noqa: SLF001 — Verify the serving preprocessing path.
                            serving,
                            {
                                "observation/image": pair[0],
                                "observation/wrist_image": pair[1],
                                "observation/state": np.arange(8, dtype=np.float32),
                            },
                            plan["prompt"],
                        )
                    )
                )
                for pair in views
            ]
        )
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_export_matches_ranking_without_dataset_episode_exclusion_and_resumes(rollout):
    args, memory, trained = rollout
    result = run_export(args)
    assert result["episodes"] == 1
    assert result["queries"] == 3
    run = viewer.read_run(args.output_dir)
    entry = run["entries"][0]
    ep = viewer.read_episode(entry["path"], entry["sha256"], result["fingerprint"])
    assert viewer.task_key(entry) == ("libero_10", 0)
    assert viewer.episode_id(entry) == 4
    np.testing.assert_array_equal(ep["simulator_steps"], [10, 12, 14])
    assert "query_actions" not in ep
    assert "query_action_mask" not in ep
    assert ep["metadata"]["is_original_retrieval_trace"] is False
    # Trial 4 is not dataset episode 4. All memory entries remain eligible.
    expected = memory.rank(torch.from_numpy(ep["queries"]), [memory.task_keys[0]] * 3, k=2)
    np.testing.assert_array_equal(ep["topk_indices"], [row[1] for row in expected])
    np.testing.assert_allclose(ep["topk_scores"], np.stack([row[2].numpy() for row in expected]), atol=1e-6)
    assert all(s["episode"]["episode_id"] == 4 for s in ep["metadata"]["candidate_sources"])
    before = (args.output_dir / "manifest.json").read_bytes()
    calls = len(trained.calls)
    run_export(args)
    assert len(trained.calls) == calls
    assert (args.output_dir / "manifest.json").read_bytes() == before
    with pytest.raises(ValueError, match="settings/source mismatch"):
        run_export(dataclasses.replace(args, frame_stride=1))
    path = args.output_dir / entry["file"]
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Cached rollout changed"):
        run_export(args)


@pytest.mark.parametrize("corruption", ["camera", "instruction", "identity", "state"])
def test_bad_video_provenance_is_rejected_before_loading_encoder(rollout, corruption):
    args, memory, trained = rollout
    value = json.loads(args.results_path.read_text())
    if corruption == "camera":
        value["episodes"][0]["video_layout"] = "external_only"
    elif corruption == "instruction":
        value["contract"]["tasks"][0]["description"] = "unknown instruction"
    elif corruption == "identity":
        value["contract"]["policy"]["server_metadata"]["memory_identity"]["snapshot_id"] = "other"
    else:
        memory.metadata["model_config"]["discrete_state_input"] = True
    args.results_path.write_text(json.dumps(value))
    calls = len(trained.calls)
    with pytest.raises(ValueError, match="camera layout|instruction|identity|Video-only"):
        plan_rollouts(args, memory)
    assert len(trained.calls) == calls


def test_dry_run_and_cli_do_not_load_weights(rollout):
    args, _, trained = rollout
    calls = len(trained.calls)
    plan = run_export(dataclasses.replace(args, dry_run=True, max_queries_per_episode=1))
    assert plan["queries"] == 1
    assert not args.output_dir.exists()
    assert len(trained.calls) == calls
    cli = tyro.cli(
        ArgsConfig,
        args=[
            "--results-path",
            str(args.results_path),
            "--retriever-path",
            str(args.retriever_path),
            "--memory-path",
            str(args.memory_path),
            "--output-dir",
            str(args.output_dir),
            "--task-ids",
            "0",
            "2",
            "--trial-ids",
            "1",
            "--dry-run",
        ],
    )
    assert cli.task_ids == (0, 2)
    assert cli.trial_ids == (1,)
    assert cli.dry_run
