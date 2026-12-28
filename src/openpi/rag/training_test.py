import copy
import dataclasses
import json
import random
from types import SimpleNamespace

import numpy as np
import pytest
import safetensors.torch
import torch
import tyro

from openpi.rag import training
from openpi.rag.data import LiberoDataset
from openpi.rag.data import collate_samples
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import file_sha256
from openpi.rag.memory_building import ArgsConfig as BuildArgs
from openpi.rag.memory_building import run_build
from openpi.rag.objectives import context_tasks
from openpi.rag.ravla import RAPi05
from openpi.rag.ravla_test import make_tiny_policy
from openpi.rag.retriever_training import ArgsConfig as RetrieverArgs
from openpi.rag.retriever_training import train_retriever
from openpi.rag.training import ArgsConfig
from openpi.rag.training import RawDemoResolver
from openpi.rag.training import TrainingBatchSampler
from openpi.rag.training import run_training
from openpi.rag.training import training_negative_context
from openpi.training import config


@pytest.fixture
def prepared(rag_data, tmp_path, monkeypatch):
    return make_training_fixture(rag_data, tmp_path, monkeypatch)


def make_training_fixture(rag_data, tmp_path, monkeypatch):
    """Real tiny patched two-expert model, trained retriever, LeRobot data/memory."""
    policy = make_tiny_policy(monkeypatch)
    model_config = policy.config
    policy.paligemma_with_expert.to_bfloat16_for_selected_params(model_config.dtype)
    monkeypatch.setattr(config, "get_config", lambda name: SimpleNamespace(model=model_config))
    base = tmp_path / "base"
    base.mkdir()
    safetensors.torch.save_model(policy, base / "model.safetensors")
    encoder = FrozenPi05Encoder.from_model(policy, snapshot_id="sha256:" + file_sha256(base / "model.safetensors"))
    dataset = LiberoDataset.from_lerobot(
        dataset_id="test/rag-libero",
        root=rag_data.root,
        data_config=rag_data.data_config,
        model_config=model_config,
        manifest=rag_data.manifest,
    )
    retriever_path = tmp_path / "retriever"
    train_retriever(
        [dataset],
        encoder,
        RetrieverArgs(
            manifest_path=rag_data.manifest_path,
            norm_stats_path=rag_data.norm_path,
            dataset_ids=(dataset.dataset_id,),
            dataset_paths=(rag_data.root,),
            retriever_path=retriever_path,
            num_iterations=2,
            num_trajs=2,
            num_frames=2,
            num_workers=0,
            device="cpu",
            hidden_size=16,
            num_attention_heads=2,
            intermediate_size=32,
            num_hidden_layers=1,
            dropout=0,
        ),
        metadata={
            "base_weights_sha256": file_sha256(base / "model.safetensors"),
            "model_config": dataclasses.asdict(model_config),
            "preprocessing": {"image_resolution": [224, 224], "random_augmentation": False},
            "video_backend": "pyav",
            "use_quantile_norm": True,
            "dataset_schemas": {dataset.dataset_id: dataclasses.asdict(dataset.schema)},
        },
    )
    memory_path = tmp_path / "memory"
    run_build(
        BuildArgs(
            retriever_path=retriever_path,
            memory_path=memory_path,
            dataset_ids=(dataset.dataset_id,),
            dataset_paths=(rag_data.root,),
            pretrained_model_path=base,
            num_trajs_per_task=2,
            frame_stride=2,
            batch_size=2,
            device="cpu",
        )
    )
    policies, snapshots, models = [], [], []

    def factory(cfg):
        model = make_tiny_policy(monkeypatch)
        policies.append(model)
        return model

    original_copy = FrozenPi05Encoder.from_model

    def copy_encoder(model, *, snapshot_id):
        result = original_copy(model, snapshot_id=snapshot_id)
        snapshots.append(result)
        return result

    monkeypatch.setattr(training, "PI0Pytorch", factory)
    monkeypatch.setattr(FrozenPi05Encoder, "from_model", copy_encoder)

    def ra_factory(policy, prefix_config):
        result = RAPi05(policy, prefix_config)
        models.append(result)
        return result

    monkeypatch.setattr(training, "RAPi05", ra_factory)
    return SimpleNamespace(
        args=ArgsConfig(
            retriever_path=retriever_path,
            memory_path=memory_path,
            vla_path=tmp_path / "vla",
            dataset_ids=(dataset.dataset_id,),
            dataset_paths=(rag_data.root,),
            pretrained_model_path=base,
            device="cpu",
            batch_size=1,
            gradient_accumulation=2,
            num_steps=4,
            num_workers=0,
            print_interval=1,
            save_interval=20,
        ),
        dataset=dataset,
        policy=policy,
        encoder=encoder,
        policies=policies,
        snapshots=snapshots,
        models=models,
    )


def _latest(args):
    return args.vla_path / json.loads((args.vla_path / "latest.json").read_text())["checkpoint"]


def _metrics(args):
    return [json.loads(line) for line in (args.vla_path / "metrics.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("profile", ["frozen_vlm", "full_ft"])
def test_training_profiles_and_self_describing_checkpoint(prepared, profile):
    args = dataclasses.replace(prepared.args, profile=profile, num_steps=2)
    result = run_training(args)
    assert result["optimizer_steps"] == 2
    assert result["completed"]
    assert result["effective_batch_size"] == 2
    assert result["policy_vlm_had_gradients"] == (profile == "full_ft")
    assert not result["retrieval_has_gradients"]
    changes = result["weight_max_abs_change"]
    assert changes["demo_action"] > 0
    assert changes["action_expert"] > 0
    assert (changes["policy_projector"] > 0) == (profile == "full_ft")
    assert changes["retrieval_projector"] == changes["retriever"] == 0
    assert (result["live_demo_encoded_frames"] > 0) == (profile == "full_ft")
    base_vlm = prepared.policy.paligemma_with_expert.paligemma.state_dict()
    trained_vlm = prepared.policies[-1].paligemma_with_expert.paligemma.state_dict()
    if profile == "frozen_vlm":
        for name, value in base_vlm.items():
            torch.testing.assert_close(trained_vlm[name], value, atol=0, rtol=0)
    else:
        assert not torch.equal(
            trained_vlm["model.language_model.embed_tokens.weight"],
            base_vlm["model.language_model.embed_tokens.weight"],
        )
    assert [record["step"] for record in _metrics(args)] == [1, 2]
    for record in _metrics(args):
        assert all(np.isfinite(record[key]) for key in ("loss", "mse_loss", "margin_loss", "grad_norm"))
        for query, positive, negative in zip(record["queries"], record["relevant"], record["irrelevant"], strict=True):
            assert query["episode"] != positive[0]["episode"]
            assert query["episode"]["task_id"] == positive[0]["episode"]["task_id"]
            assert query["episode"]["task_id"] != negative[0]["episode"]["task_id"]
    path = _latest(args)
    cfg = json.loads((path / "config.json").read_text())
    assert cfg["architecture"] == "RAPi05"
    assert cfg["model"]["action_horizon"] == 3
    assert cfg["profile"] == profile
    metadata = json.loads((path / "checkpoint.json").read_text())
    assert metadata["contract"]["memory_identity"]["snapshot_id"] == prepared.encoder.snapshot_id
    assert all(file_sha256(path / name) == digest for name, digest in metadata["artifact_sha256"].items())
    restored = RAPi05(copy.deepcopy(prepared.policy))
    safetensors.torch.load_model(restored, path / "model.safetensors")
    # Strict loading checks all new modules, then a deterministic velocity checks
    # that the complete native policy tensors were also saved.
    expected = prepared.models[-1]
    observation = collate_samples([prepared.dataset[0]]).observation
    memory = DemonstrationMemory.load(args.memory_path)
    context = memory.sample_context(memory.task_keys[:1], rng=random.Random(0))
    prefix, state = restored.eval().encode_prefix(observation, context)
    other_prefix, other_state = expected.eval().encode_prefix(observation, context)
    actions, timestep = torch.zeros(1, 3, 32), torch.tensor([0.5])
    torch.testing.assert_close(
        restored.velocity_from_prefix(prefix, state, actions, timestep),
        expected.velocity_from_prefix(other_prefix, other_state, actions, timestep),
        atol=0,
        rtol=0,
    )
    snapshot = prepared.snapshots[-1]
    for name, value in snapshot.state_dict().items():
        torch.testing.assert_close(value, prepared.encoder.state_dict()[name], atol=0, rtol=0)


@pytest.mark.parametrize("profile", ["frozen_vlm", "full_ft"])
def test_resume_exactly_matches_uninterrupted_training(prepared, profile):
    args = dataclasses.replace(prepared.args, profile=profile)
    run_training(args)
    full_path = _latest(args)
    partial = dataclasses.replace(
        args,
        vla_path=args.vla_path.parent / "resume",
        stop_after_steps=2,
        num_workers=1 if profile == "frozen_vlm" else 0,
    )
    stopped = run_training(partial)
    assert not stopped["completed"]
    assert not (partial.vla_path / "completed.json").exists()
    result = run_training(dataclasses.replace(partial, resume=True, stop_after_steps=None, num_workers=0))
    assert result["resumed_from_step"] == 2
    resumed_path = _latest(partial)
    full = safetensors.torch.load_file(full_path / "model.safetensors")
    resumed = safetensors.torch.load_file(resumed_path / "model.safetensors")
    for key in full:
        torch.testing.assert_close(resumed[key], full[key], atol=0, rtol=0)
    full_metrics, resumed_metrics = _metrics(args), _metrics(partial)
    for expected, actual in zip(full_metrics, resumed_metrics, strict=True):
        assert {k: v for k, v in expected.items() if k != "seconds"} == {
            k: v for k, v in actual.items() if k != "seconds"
        }
    assert [record["step"] for record in resumed_metrics] == [1, 2, 3, 4]
    for snapshot in prepared.snapshots:
        for name, value in snapshot.state_dict().items():
            torch.testing.assert_close(value, prepared.encoder.state_dict()[name], atol=0, rtol=0)


def test_raw_reencoding_tracks_policy_and_keeps_gradients(prepared):
    memory = DemonstrationMemory.load(prepared.args.memory_path)
    context = memory.sample_context([memory.task_keys[0]], rng=random.Random(1))
    model = RAPi05(copy.deepcopy(prepared.policy)).train()
    resolver = RawDemoResolver([prepared.dataset], capacity=1)
    before = resolver.encode(model, [context], "cpu")[0]
    with torch.no_grad():
        model.policy.paligemma_with_expert.paligemma.model.multi_modal_projector.weight.add_(0.1)
    after = resolver.encode(model, [context], "cpu")[0]
    assert not torch.equal(before.prefix_embeddings, after.prefix_embeddings)
    after.prefix_embeddings.sum().backward()
    assert model.policy.paligemma_with_expert.paligemma.model.multi_modal_projector.weight.grad is not None
    assert len(resolver.cache) == 1
    assert before.references == after.references == context.references


def test_negatives_singleton_and_in_batch(prepared):
    memory = DemonstrationMemory.load(prepared.args.memory_path)
    contexts = memory.sample_context(memory.task_keys, rng=random.Random(0))
    negative = training_negative_context(contexts, memory, random.Random(1))
    assert context_tasks(negative) == tuple(reversed(context_tasks(contexts)))
    singleton = memory.sample_context(memory.task_keys[:1], rng=random.Random(0))
    negative = training_negative_context(singleton, memory, random.Random(1))
    assert context_tasks(negative)[0] != context_tasks(singleton)[0]
    assert singleton.references[0] != negative.references[0]
    # Sampling returns matching complete tensor/reference rows, as retrieval does.
    for context in (contexts, singleton, negative):
        for row, refs in enumerate(context.references):
            for demo, ref in enumerate(refs):
                sample = prepared.dataset[
                    prepared.dataset.episode_frames(ref.source.episode).start + ref.source.frame_id
                ]
                np.testing.assert_array_equal(context.actions[row, demo].numpy(), sample.actions)


@pytest.mark.parametrize("case", ["schedule", "profile", "corrupt", "source", "base", "evaluation"])
def test_invalid_resume_or_sources_rejected_before_policy_load(prepared, case):
    args = dataclasses.replace(prepared.args, stop_after_steps=1)
    run_training(args)
    count = len(prepared.policies)
    args = dataclasses.replace(args, resume=True, stop_after_steps=None)
    if case == "schedule":
        args = dataclasses.replace(args, num_steps=5)
    elif case == "profile":
        args = dataclasses.replace(args, profile="full_ft")
    elif case == "corrupt":
        with (_latest(args) / "training_state.pt").open("ab") as stream:
            stream.write(b"corrupt")
    elif case == "source":
        path = args.dataset_paths[0] / "meta" / "tasks.jsonl"
        original = path.read_text()
        path.write_text(original.replace("\n", " \n"))
    elif case == "base":
        (args.pretrained_model_path / "model.safetensors").write_bytes(b"wrong base")
    elif case == "evaluation":
        path = args.memory_path / "memory.json"
        value = json.loads(path.read_text())
        value["partition"] = "evaluation"
        path.write_text(json.dumps(value))
    try:
        with pytest.raises(ValueError, match="mismatch|snapshot|partition"):
            run_training(args)
    finally:
        if case == "source":
            path.write_text(original)
    assert len(prepared.policies) == count


def test_output_protection_and_partial_checkpoint_ignored(prepared):
    args = dataclasses.replace(prepared.args, stop_after_steps=1)
    run_training(args)
    with pytest.raises(ValueError, match="Output already exists"):
        run_training(args)
    pending = args.vla_path / ".checkpoint_interrupted"
    pending.mkdir()
    (pending / "training_state.pt").write_bytes(b"partial write")
    with (args.vla_path / "metrics.jsonl").open("a") as stream:
        stream.write(json.dumps({"step": 2, "loss": 123}) + "\n")
        stream.write('{"step": 3, "loss": ')
    run_training(dataclasses.replace(args, resume=True, stop_after_steps=2))
    assert [record["step"] for record in _metrics(args)] == [1, 2]
    assert (args.vla_path / "uncheckpointed_metrics.json").is_file()
    assert (args.vla_path / "incomplete_metrics.json").is_file()
    assert pending.exists()


def test_sampler_is_stateless_and_drops_incomplete_effective_batch(tmp_path):
    args = ArgsConfig(
        retriever_path=tmp_path,
        memory_path=tmp_path,
        vla_path=tmp_path,
        dataset_ids=("test",),
        dataset_paths=(tmp_path,),
        batch_size=2,
        gradient_accumulation=2,
    )
    full = list(TrainingBatchSampler(10, args, 0, 5))
    assert len(full) == 10
    assert full[4:] == list(TrainingBatchSampler(10, args, 2, 5))
    assert len({index for batch in full[:4] for index in batch}) == 8
    assert full[:4] != full[4:8]


def test_script3_flags(tmp_path):
    args = tyro.cli(
        ArgsConfig,
        args=[
            "--retriever-path",
            str(tmp_path),
            "--memory-path",
            str(tmp_path),
            "--vla-path",
            str(tmp_path),
            "--dataset-ids",
            "test/libero",
            "--dataset-paths",
            str(tmp_path),
            "--profile",
            "full_ft",
            "--batch-size",
            "1",
            "--gradient-accumulation",
            "4",
            "--num-steps",
            "2",
            "--objective.no-adherence",
        ],
    )
    assert args.profile == "full_ft"
    assert args.batch_size * args.gradient_accumulation == 4
    assert not args.objective.adherence
