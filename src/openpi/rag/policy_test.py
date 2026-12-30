import asyncio
import copy
import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace
import urllib.request

import numpy as np
from openpi_client.websocket_client_policy import WebsocketClientPolicy
import pytest
import safetensors.torch
import torch
import tyro
import websockets.asyncio.server

from openpi import transforms
from openpi.rag import policy as policy_module
from openpi.rag.data import LiberoDataset
from openpi.rag.data import SplitManifest
from openpi.rag.data import collate_samples
from openpi.rag.data import load_norm_stats
from openpi.rag.memory import file_sha256
from openpi.rag.memory_building import ArgsConfig as BuildArgs
from openpi.rag.memory_building import run_build
from openpi.rag.objectives import RAObjectiveConfig
from openpi.rag.policy import ArgsConfig
from openpi.rag.policy import TaskCatalog
from openpi.rag.policy import create_policy
from openpi.rag.ravla_test import make_tiny_policy
from openpi.rag.training import run_training
from openpi.rag.training_test import make_training_fixture
from openpi.serving import websocket_policy_server
from openpi.training import config


@pytest.fixture
def artifacts(rag_data, tmp_path, monkeypatch, request):
    fixture = make_training_fixture(rag_data, tmp_path, monkeypatch)
    profile = getattr(request, "param", "full_ft")
    training_args = dataclasses.replace(fixture.args, profile=profile, num_steps=1)
    run_training(training_args)
    evaluation_path = tmp_path / "evaluation"
    run_build(
        BuildArgs(
            retriever_path=training_args.retriever_path,
            memory_path=evaluation_path,
            pretrained_model_path=training_args.pretrained_model_path,
            dataset_ids=training_args.dataset_ids,
            dataset_paths=training_args.dataset_paths,
            partition="evaluation",
            num_trajs_per_task=1,
            frame_stride=2,
            device="cpu",
            batch_size=1,
        )
    )
    evaluation = LiberoDataset.from_lerobot(
        dataset_id=fixture.dataset.dataset_id,
        root=rag_data.root,
        data_config=fixture.dataset.data_config,
        model_config=fixture.policy.config,
        manifest=rag_data.manifest,
        partition="evaluation",
    )
    loaded = []

    def factory(cfg):
        result = make_tiny_policy(monkeypatch)
        loaded.append(result)
        return result

    monkeypatch.setattr(policy_module, "PI0Pytorch", factory)
    return SimpleNamespace(
        fixture=fixture,
        evaluation=evaluation,
        loaded=loaded,
        args=ArgsConfig(
            retriever_path=training_args.retriever_path,
            memory_path=evaluation_path,
            checkpoint_path=training_args.vla_path,
            pretrained_model_path=training_args.pretrained_model_path,
            device="cpu",
            denoising_steps=2,
            debug_retrieval=True,
        ),
    )


def _request(dataset, *, episode=None, frame=0, explicit=False):
    episode = episode or dataset.episodes[0]
    start = int(dataset.dataset.episode_data_index["from"][episode.episode_id])
    raw = dataset.schema.canonicalize(dataset.dataset[start + frame])
    result = {
        "observation/state": np.asarray(raw["state"]),
        "observation/image": np.asarray(raw["image"]),
        "observation/wrist_image": np.asarray(raw["wrist_image"]),
        "prompt": dataset.dataset.meta.tasks[episode.task_id],
    }
    if explicit:
        result["task"] = dataclasses.asdict(episode)
    return result


def _checkpoint(args):
    return args.checkpoint_path / json.loads((args.checkpoint_path / "latest.json").read_text())["checkpoint"]


def _rehash(path, name):
    metadata_path = path / "checkpoint.json"
    value = json.loads(metadata_path.read_text())
    value["artifact_sha256"][name] = file_sha256(path / name)
    metadata_path.write_text(json.dumps(value))


def test_gaussian_checkpoint_serves_with_noise_and_retrieved_prefix(artifacts, monkeypatch):
    train_args = dataclasses.replace(
        artifacts.fixture.args,
        vla_path=artifacts.fixture.args.vla_path.parent / "gaussian_vla",
        profile="full_ft",
        num_steps=1,
        objective=RAObjectiveConfig(retrieved_initialization=False),
    )
    run_training(train_args)
    policy = create_policy(dataclasses.replace(artifacts.args, checkpoint_path=train_args.vla_path))
    assert policy.objective == train_args.objective
    assert policy.metadata["objective"] == dataclasses.asdict(train_args.objective)
    seen = []
    original = policy.model.velocity_from_cache

    def velocity(cache, x_t, timestep):
        if not seen:
            seen.append(x_t.clone())
        return original(cache, x_t, timestep)

    monkeypatch.setattr(policy.model, "velocity_from_cache", velocity)
    noise = np.full((3, 32), 0.5, dtype=np.float32)
    output = policy.infer(_request(artifacts.evaluation), noise=noise)
    torch.testing.assert_close(seen[0], torch.from_numpy(noise)[None], atol=0, rtol=0)
    assert np.isfinite(output["actions"]).all()
    assert policy.resolver.encoded_frames == 1
    assert len(output["retrieval"]["sources"]) == 1


@pytest.mark.parametrize("artifacts", ["frozen_vlm", "full_ft"], indirect=True)
def test_loading_serves_heldout_memory_and_preserves_fixed_retrieval(artifacts):
    policy = create_policy(artifacts.args)
    obs = _request(artifacts.evaluation)
    original = copy.deepcopy(obs)
    output = policy.infer(obs, noise=np.zeros((3, 32), dtype=np.float32))
    assert output["actions"].shape == (3, 7)
    assert output["actions"].dtype == np.float32
    assert np.isfinite(output["actions"]).all()
    assert all(value >= 0 for value in output["policy_timing"].values())
    assert output["retrieval"]["task_id"] == artifacts.evaluation.episodes[0].task_id
    assert len(output["retrieval"]["sources"]) == 1
    for key in obs:
        np.testing.assert_array_equal(obs[key], original[key])
    assert all(
        not p.requires_grad and p.grad is None
        for module in (policy.model, policy.encoder, policy.retriever)
        for p in module.parameters()
    )
    for key, value in policy.encoder.state_dict().items():
        torch.testing.assert_close(value, artifacts.fixture.encoder.state_dict()[key], atol=0, rtol=0)
    fixed = next(policy.encoder.projector.parameters())
    actor = next(policy.model.policy.paligemma_with_expert.paligemma.model.multi_modal_projector.parameters())
    if policy.profile == "full_ft":
        assert not torch.equal(fixed, actor)
        assert policy.resolver.encoded_frames == 1
    else:
        assert torch.equal(fixed, actor)
        assert policy.resolver is None
    assert policy.metadata["memory_partition"] == "evaluation"
    assert policy.metadata["action_shape"] == [3, 7]
    assert policy.metadata["step"] == 1


def test_preprocessing_sampler_and_unnormalization_match_training(artifacts, monkeypatch):
    policy = create_policy(artifacts.args)
    captured = {}
    original_sample = policy_module.sample_ra_actions

    def sample(model, device, observation, context, **kwargs):
        captured["observation"], captured["context"] = observation, context
        actions = original_sample(model, device, observation, context, **kwargs)
        captured["normalized"] = actions[0].cpu().numpy()
        return actions

    monkeypatch.setattr(policy_module, "sample_ra_actions", sample)
    result = policy.infer(_request(artifacts.evaluation))
    expected = collate_samples([artifacts.evaluation[0]]).observation
    for key in expected.images:
        torch.testing.assert_close(captured["observation"].images[key], expected.images[key], atol=0, rtol=0)
    torch.testing.assert_close(captured["observation"].state, expected.state, atol=0, rtol=0)
    torch.testing.assert_close(captured["observation"].tokenized_prompt, expected.tokenized_prompt, atol=0, rtol=0)
    stats = artifacts.evaluation.data_config.norm_stats
    manual = transforms.Unnormalize(stats, use_quantiles=True)(
        {"state": captured["observation"].state[0].numpy(), "actions": captured["normalized"]}
    )["actions"][:, :7]
    np.testing.assert_array_equal(result["actions"], manual.astype(np.float32))
    assert not np.array_equal(result["actions"], captured["normalized"][:, :7])
    ref = captured["context"].references[0][0]
    sample = artifacts.evaluation[artifacts.evaluation.episode_frames(ref.source.episode).start + ref.source.frame_id]
    prefix, _ = policy.model.encode_prefix(collate_samples([sample]).observation, train=False)
    torch.testing.assert_close(captured["context"].prefix_embeddings[0, 0], prefix.embeddings[0], atol=0, rtol=0)


def test_requests_do_not_share_prefix_caches_and_train_excludes_episode(artifacts):
    args = dataclasses.replace(artifacts.args, memory_path=artifacts.fixture.args.memory_path, partition="train")
    policy = create_policy(args)
    dataset = artifacts.fixture.dataset
    a = _request(dataset, episode=dataset.episodes[0], explicit=True)
    b = _request(dataset, episode=dataset.episodes[2], explicit=True)
    noise = np.zeros((3, 32), dtype=np.float32)
    first, other, again = [policy.infer(obs, noise=noise) for obs in (a, b, a)]
    np.testing.assert_array_equal(first["actions"], again["actions"])
    assert not np.array_equal(first["actions"], other["actions"])
    for request, output in ((a, first), (b, other)):
        for source in output["retrieval"]["sources"]:
            assert source["episode"]["dataset_id"] == request["task"]["dataset_id"]
            assert source["episode"]["task_id"] == request["task"]["task_id"]
            assert source["episode"]["episode_id"] != request["task"]["episode_id"]
    del a["task"]
    with pytest.raises(ValueError, match="episode_id"):
        policy.infer(a)


def test_task_resolution_requires_unambiguous_namespaced_identity():
    catalog = TaskCatalog(
        SimpleNamespace(
            metadata={
                "tasks": [
                    {"dataset_id": "suite/a", "task_id": 0, "prompt": "Pick up the cup"},
                    {"dataset_id": "suite/b", "task_id": 0, "prompt": "pick up the cup"},
                    {"dataset_id": "suite/b", "task_id": 1, "prompt": "Open drawer"},
                ]
            }
        )
    )
    assert catalog.resolve({"prompt": " OPEN  drawer "})[:2] == (("suite/b", 1), "Open drawer")
    assert catalog.resolve({}, default_prompt="Open drawer")[0] == ("suite/b", 1)
    explicit = {"dataset_id": "suite/a", "task_id": 0, "episode_id": 5}
    assert catalog.resolve({"task": explicit})[2].episode_id == 5
    with pytest.raises(ValueError, match="ambiguous"):
        catalog.resolve({"prompt": "pick up the cup"})
    with pytest.raises(ValueError, match="do not match"):
        catalog.resolve({"task": explicit, "prompt": "Open drawer"})
    with pytest.raises(ValueError, match="No memory"):
        catalog.resolve({"task": {"dataset_id": "suite/c", "task_id": 0}})
    with pytest.raises(ValueError, match="integer"):
        catalog.resolve({"task": {"dataset_id": "suite/b", "task_id": True}})
    with pytest.raises(ValueError, match="known prompt"):
        catalog.resolve({})


def test_reset_noise_validation_and_input_contract(artifacts):
    policy = create_policy(artifacts.args)
    obs = _request(artifacts.evaluation)
    result = policy.infer(obs)
    policy.reset()
    np.testing.assert_array_equal(policy.infer(obs)["actions"], result["actions"])
    cases = (
        ({**obs, "prompt": "unknown instruction"}, "Unknown"),
        ({**obs, "observation/state": np.zeros(9)}, "state"),
        ({**obs, "observation/image": np.full((8, 8, 3), np.nan)}, "Images"),
    )
    for bad, error in cases:
        with pytest.raises(ValueError, match=error):
            policy.infer(bad)
    with pytest.raises(ValueError, match="noise"):
        policy.infer(obs, noise=np.zeros((3, 7)))


@pytest.mark.parametrize("artifacts", ["frozen_vlm", "full_ft"], indirect=True)
@pytest.mark.parametrize("trace_k", [0, 10])
def test_actual_websocket_client_server_round_trip(artifacts, trace_k):
    args = dataclasses.replace(artifacts.args, retrieval_trace_top_k=trace_k)
    local, remote = create_policy(args), create_policy(args)
    requests = [_request(artifacts.evaluation, frame=frame) for frame in (0, 3, 0)]
    expected = [local.infer(obs) for obs in requests]
    server = websocket_policy_server.WebsocketPolicyServer(remote, metadata=remote.metadata)

    def exchange(port):
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=5) as response:
            assert response.status == 200
        client = WebsocketClientPolicy("127.0.0.1", port)
        try:
            assert client.get_server_metadata()["architecture"] == "RAPi05"
            assert client.get_server_metadata()["profile"] == remote.profile
            for obs, target in zip(requests, expected, strict=True):
                actual = client.infer(obs)
                np.testing.assert_array_equal(actual["actions"], target["actions"])
                np.testing.assert_array_equal(actual["retrieval"]["scores"], target["retrieval"]["scores"])
                assert actual["retrieval"]["sources"] == target["retrieval"]["sources"]
                if trace_k:
                    assert actual["retrieval_trace"]["selected_sources"] == target["retrieval"]["sources"]
                    np.testing.assert_array_equal(
                        actual["retrieval_trace"]["query_key"], target["retrieval_trace"]["query_key"]
                    )
                    np.testing.assert_array_equal(
                        actual["retrieval_trace"]["topk_scores"], target["retrieval_trace"]["topk_scores"]
                    )
                assert actual["server_timing"]["infer_ms"] >= 0
        finally:
            client._ws.close()  # noqa: SLF001

    async def exercise():
        async with websockets.asyncio.server.serve(
            server._handler,  # noqa: SLF001
            "127.0.0.1",
            0,
            compression=None,
            max_size=None,
            process_request=websocket_policy_server._health_check,  # noqa: SLF001
        ) as websocket:
            await asyncio.to_thread(exchange, websocket.sockets[0].getsockname()[1])

    asyncio.run(exercise())


@pytest.mark.parametrize("artifacts", ["frozen_vlm", "full_ft"], indirect=True)
def test_trace_reuses_query_encoder_and_does_not_change_actions(artifacts, monkeypatch):
    plain = create_policy(artifacts.args)
    traced = create_policy(dataclasses.replace(artifacts.args, retrieval_trace_top_k=10))
    count = []
    forward = traced.encoder.forward

    def record(observation):
        count.append(1)
        return forward(observation)

    monkeypatch.setattr(traced.encoder, "forward", record)
    obs = _request(artifacts.evaluation)
    noise = np.zeros((3, 32), dtype=np.float32)
    expected = plain.infer(obs, noise=noise)
    actual = traced.infer(obs, noise=noise)
    np.testing.assert_array_equal(actual["actions"], expected["actions"])
    assert len(count) == 1
    assert "retrieval_trace" not in expected
    assert "retrieval_trace" not in plain.metadata
    trace = actual["retrieval_trace"]
    assert len(trace["topk_sources"]) == 2  # Memory has two candidates; diagnostic top-10 is clipped.
    assert trace["selected_sources"] == expected["retrieval"]["sources"] == trace["topk_sources"][:1]
    assert traced.k == traced.metadata["retrieval_trace"]["policy_k"] == 1
    assert traced.metadata["retrieval_trace"]["memory_index_sha256"] == file_sha256(
        artifacts.args.memory_path / "memory.json"
    )
    _, indices, scores = traced.memory.rank(
        torch.from_numpy(trace["query_key"][None]), [(trace["dataset_id"], trace["task_id"])], k=2
    )[0]
    np.testing.assert_array_equal(trace["topk_indices"], indices)
    np.testing.assert_array_equal(trace["topk_scores"], scores.numpy())


@pytest.mark.parametrize("case", ["base", "retriever", "memory", "partition", "config", "raw_source", "k"])
def test_mismatched_artifacts_fail_before_actor_loading(artifacts, case):
    args = artifacts.args
    original = None
    if case == "base":
        (args.pretrained_model_path / "model.safetensors").write_bytes(b"other base")
    elif case == "retriever":
        with (args.retriever_path / "model.safetensors").open("ab") as stream:
            stream.write(b"corrupt")
    elif case == "memory":
        path = next(args.memory_path.glob("task_*.safetensors"))
        with path.open("ab") as stream:
            stream.write(b"corrupt")
    elif case == "partition":
        args = dataclasses.replace(args, partition="train")
    elif case == "config":
        path = _checkpoint(args) / "config.json"
        value = json.loads(path.read_text())
        value["objective"]["prefix_conditioning"] = False
        path.write_text(json.dumps(value))
        _rehash(path.parent, path.name)
    elif case == "raw_source":
        path = artifacts.evaluation.dataset.root / "meta/tasks.jsonl"
        original = path.read_text()
        path.write_text(original.replace("\n", " \n"))
    elif case == "k":
        args = dataclasses.replace(args, k=2)
    try:
        with pytest.raises(ValueError, match="mismatch|partition|capacity|snapshot"):
            create_policy(args)
    finally:
        if original is not None:
            path.write_text(original)
    assert artifacts.loaded == []


@pytest.mark.parametrize("artifacts", ["frozen_vlm"], indirect=True)
def test_changed_frozen_prefix_is_rejected(artifacts):
    checkpoint = _checkpoint(artifacts.args)
    model = artifacts.fixture.models[-1]
    with torch.no_grad():
        next(model.policy.paligemma_with_expert.paligemma.model.multi_modal_projector.parameters()).add_(0.1)
    safetensors.torch.save_model(model, checkpoint / "model.safetensors")
    _rehash(checkpoint, "model.safetensors")
    with pytest.raises(ValueError, match="changed image/text"):
        create_policy(artifacts.args)


def test_vanilla_checkpoint_cannot_be_mistaken_for_ra(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"vanilla")
    args = ArgsConfig(retriever_path=tmp_path, memory_path=tmp_path, checkpoint_path=tmp_path)
    with pytest.raises(ValueError, match="RA step directory"):
        create_policy(args)


def test_script4_original_style_flags(tmp_path):
    args = tyro.cli(
        ArgsConfig,
        args=[
            "--retriever-path",
            str(tmp_path),
            "--memory-path",
            str(tmp_path),
            "--checkpoint-path",
            str(tmp_path),
            "--device",
            "cpu",
            "--k",
            "1",
            "--denoising-steps",
            "4",
            "--host",
            "127.0.0.1",
            "--port",
            "8071",
            "--debug-retrieval",
        ],
    )
    assert args.denoising_steps == 4
    assert args.k == 1
    assert args.debug_retrieval


@pytest.mark.manual
@pytest.mark.skipif(
    not all(
        os.environ.get(name)
        for name in (
            "OPENPI_RAG_POLICY_CHECKPOINT",
            "OPENPI_RAG_SERVING_MEMORY_PATH",
            "OPENPI_RAG_RETRIEVER_CHECKPOINT",
            "OPENPI_PI05_TORCH_CHECKPOINT",
        )
    ),
    reason="Requires an RA checkpoint, held-out memory, completed retriever and original base weights",
)
def test_real_checkpoint_serving_smoke(tmp_path):
    args = ArgsConfig(
        checkpoint_path=Path(os.environ["OPENPI_RAG_POLICY_CHECKPOINT"]),
        memory_path=Path(os.environ["OPENPI_RAG_SERVING_MEMORY_PATH"]),
        retriever_path=Path(os.environ["OPENPI_RAG_RETRIEVER_CHECKPOINT"]),
        pretrained_model_path=Path(os.environ["OPENPI_PI05_TORCH_CHECKPOINT"]),
        device=os.environ.get("OPENPI_RAG_SERVING_DEVICE", "auto"),
        denoising_steps=2,
        debug_retrieval=True,
    )
    policy = create_policy(args)
    checkpoint = Path(policy.metadata["checkpoint_path"])
    manifest = SplitManifest.load(checkpoint / "split.json")
    record = policy.memory.metadata["tasks"][0]
    data_config = config.LeRobotLiberoDataConfig(assets=config.AssetsConfig(asset_id=".")).create(
        checkpoint, policy.model.config
    )
    dataset = LiberoDataset.from_lerobot(
        dataset_id=record["dataset_id"],
        root=record["dataset_root"],
        data_config=dataclasses.replace(data_config, norm_stats=load_norm_stats(checkpoint, manifest=manifest)),
        model_config=policy.model.config,
        manifest=manifest,
        partition="evaluation",
    )
    episode = next(
        ep for ep in dataset.episodes if ep.task_id == record["task_id"] and ep not in policy.memory.support.episodes
    )
    obs = _request(dataset, episode=episode)
    first = policy.infer(obs)
    policy.reset()
    repeated = policy.infer(obs)
    np.testing.assert_array_equal(first["actions"], repeated["actions"])
    assert first["actions"].shape == (policy.model.config.action_horizon, 7)
    assert np.isfinite(first["actions"]).all()
    assert all(
        source["episode"]["dataset_id"] == episode.dataset_id
        and source["episode"]["task_id"] == episode.task_id
        and source["episode"]["episode_id"] != episode.episode_id
        for source in first["retrieval"]["sources"]
    )
    assert all(
        not p.requires_grad and p.grad is None
        for module in (policy.model, policy.encoder, policy.retriever)
        for p in module.parameters()
    )
    report_path = Path(os.environ.get("OPENPI_RAG_SERVING_REPORT", str(tmp_path / "validation.json")))
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "profile": policy.profile,
                "device": str(policy.device),
                "checkpoint": str(checkpoint),
                "query": dataclasses.asdict(episode),
                "sources": first["retrieval"]["sources"],
                "action_shape": list(first["actions"].shape),
                "timing": first["policy_timing"],
                "repeat_exact": True,
                "all_frozen": True,
            },
            indent=2,
        )
        + "\n"
    )
