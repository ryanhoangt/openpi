import dataclasses
import json
import os
from pathlib import Path
import random

import pytest
import safetensors.torch
import torch

from openpi.rag.data import EpisodeRef
from openpi.rag.data import LiberoDataset
from openpi.rag.data import SampleId
from openpi.rag.data import SplitManifest
from openpi.rag.data import collate_samples
from openpi.rag.data import load_norm_stats
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import RawObservationRef
from openpi.rag.memory import file_sha256
from openpi.rag.objectives import RAObjectiveConfig
from openpi.rag.objectives import compute_ra_loss
from openpi.rag.objectives import context_tasks
from openpi.rag.objectives import masked_mse_per_example
from openpi.rag.objectives import retrieved_action_source
from openpi.rag.objectives import sample_negative_context
from openpi.rag.objectives import sample_ra_actions
from openpi.rag.objectives import select_context_rows
from openpi.rag.ravla import RAPi05
from openpi.rag.ravla_test import _observation
from openpi.rag.ravla_test import make_demo_context
from openpi.rag.ravla_test import make_tiny_policy
from openpi.rag.retriever import ActionAwareRetriever


@pytest.fixture
def tiny_policy(monkeypatch):
    return make_tiny_policy(monkeypatch)


@pytest.fixture
def demos(tiny_policy):
    context = make_demo_context()
    references = tuple(
        (RawObservationRef(SampleId(EpisodeRef("test/libero", i, i), 0), "/fixture", f"task {i}"),) for i in range(2)
    )
    return dataclasses.replace(context, references=references)


def _mask():
    mask = torch.zeros(2, 3, 32, dtype=torch.bool)
    mask[:, :, :7] = True
    mask[1, 2] = False
    return mask


def test_masked_mse_ignores_nan_padding_and_weights_examples_equally():
    prediction = torch.tensor(
        [[[1.0, 3.0, float("nan")], [100.0, 100.0, 100.0]], [[2.0, 2.0, 100.0], [2.0, 2.0, float("nan")]]],
        requires_grad=True,
    )
    mask = torch.tensor([[[True, True, False], [False, False, False]], [[True, True, False], [True, True, False]]])
    actual = masked_mse_per_example(prediction, torch.zeros_like(prediction), mask)
    torch.testing.assert_close(actual, torch.tensor([5.0, 4.0]))
    actual.mean().backward()
    assert torch.isfinite(prediction.grad).all()
    assert not prediction.grad.masked_select(~mask).any()
    with pytest.raises(ValueError, match="valid target"):
        masked_mse_per_example(prediction, torch.zeros_like(prediction), mask & False)


def test_retrieved_source_averages_only_valid_demos_and_uses_noise_for_gaps(demos):
    actions = torch.tensor(
        [[[[2.0, 4.0], [6.0, float("nan")]], [[4.0, float("nan")], [float("nan"), float("nan")]]]], requires_grad=True
    )
    mask = torch.tensor([[[[True, True], [True, False]], [[True, False], [False, False]]]])
    ctx = dataclasses.replace(demos, actions=actions, action_mask=mask)
    noise = torch.full((1, 2, 2), 99.0)
    prior = retrieved_action_source(ctx, noise)
    torch.testing.assert_close(prior.actions, torch.tensor([[[3.0, 4.0], [6.0, 99.0]]]))
    assert not prior.retrieved_mask[0, 1, 1]
    assert not prior.actions.requires_grad
    target_mask = torch.ones_like(noise, dtype=torch.bool)
    target_mask[0, 1, 1] = False
    prior = retrieved_action_source(ctx, noise, target_mask=target_mask)
    assert prior.actions[0, 1, 1] == 0


def test_negative_sampler_prefers_other_tasks_and_keeps_every_field_paired(demos):
    pool = select_context_rows(demos, [0, 0, 1])
    first = sample_negative_context(pool, rng=random.Random(2))
    second = sample_negative_context(pool, rng=random.Random(2))
    torch.testing.assert_close(first.indices, second.indices)
    assert first.indices[:2].tolist() == [2, 2]
    expected = select_context_rows(pool, first.indices.tolist())
    for field in dataclasses.fields(expected):
        if field.name != "references":
            torch.testing.assert_close(getattr(first.context, field.name), getattr(expected, field.name))
    assert first.context.references == expected.references
    for task, negative_task in zip(context_tasks(pool), context_tasks(first.context), strict=True):
        assert task != negative_task


def test_negative_singleton_requires_external_pool_and_duplicates_are_rejected(demos):
    single = select_context_rows(demos, [0])
    with pytest.raises(ValueError, match="external negative"):
        sample_negative_context(single)
    result = sample_negative_context(single, pool=demos, rng=random.Random(0))
    assert result.indices.tolist() == [1]
    with pytest.raises(ValueError, match="distinct negative"):
        sample_negative_context(select_context_rows(demos, [0, 0]))


def test_negative_sampler_allows_distinct_same_task_as_fallback(demos):
    second = RawObservationRef(SampleId(EpisodeRef("test/libero", 5, 0), 3), "/fixture", "task 0")
    demos = dataclasses.replace(demos, references=(demos.references[0], (second,)))
    result = sample_negative_context(demos, rng=random.Random(0))
    assert result.indices.tolist() == [1, 0]


def test_flow_endpoints_target_and_relevant_source_do_not_depend_on_negative(tiny_policy, demos):
    model = RAPi05(tiny_policy).eval()
    target, noise, mask = torch.randn(2, 3, 32), torch.randn(2, 3, 32), _mask()
    result = compute_ra_loss(
        model,
        _observation(),
        target,
        mask,
        demos,
        config=RAObjectiveConfig(prefix_conditioning=False, adherence=False),
        noise=noise,
        time=torch.tensor([0.0, 1.0]),
        train=False,
    )
    clean = target.masked_fill(~mask, 0)
    torch.testing.assert_close(result.noisy_actions[0], clean[0])
    torch.testing.assert_close(result.noisy_actions[1], result.source[1])
    torch.testing.assert_close(result.target_velocity, result.source - clean)


def test_two_branches_share_current_prefix_time_and_noisy_actions(tiny_policy, demos, monkeypatch):
    model = RAPi05(tiny_policy).eval()
    tiny_policy.paligemma_with_expert.paligemma.requires_grad_(requires_grad=False)
    encoded, conditioned, inputs = [], [], []
    encode, condition, velocity = model.encode_prefix, model.condition_prefix, model.velocity_from_prefix

    def encode_once(*args, **kwargs):
        result = encode(*args, **kwargs)
        encoded.append(result)
        return result

    def attach(prefix, context=None):
        if context is not None:
            conditioned.append(prefix)
        return condition(prefix, context)

    def predict(prefix, state, noisy, time):
        inputs.append((state, noisy, time))
        return velocity(prefix, state, noisy, time)

    monkeypatch.setattr(model, "encode_prefix", encode_once)
    monkeypatch.setattr(model, "condition_prefix", attach)
    monkeypatch.setattr(model, "velocity_from_prefix", predict)
    result = compute_ra_loss(
        model,
        _observation(),
        torch.randn(2, 3, 32),
        _mask(),
        demos,
        config=RAObjectiveConfig(margin=100.0, adherence_weight=0.2),
        noise=torch.randn(2, 3, 32),
        time=torch.tensor([0.3, 0.7]),
        rng=random.Random(0),
        train=False,
    )
    assert len(encoded) == 1
    assert len(conditioned) == 2
    assert conditioned[0] is conditioned[1]
    assert inputs[0][0] is inputs[1][0]
    assert inputs[0][1] is inputs[1][1]
    assert inputs[0][2] is inputs[1][2]
    positive_grad, negative_grad = torch.autograd.grad(
        result.loss, (result.relevant_mse, result.irrelevant_mse), retain_graph=True
    )
    torch.testing.assert_close(positive_grad, torch.full((2,), 0.6))
    torch.testing.assert_close(negative_grad, torch.full((2,), -0.1))
    result.loss.backward()
    assert model.demo_action_proj.weight.grad.abs().sum() > 0
    assert all(param.grad is None for param in tiny_policy.paligemma_with_expert.paligemma.parameters())
    assert set(result.metrics()) == {"loss", "mse_loss", "margin_loss", "irrelevant_mse"}


def test_negative_context_changes_do_not_change_flow_source_or_target(tiny_policy, demos):
    model = RAPi05(tiny_policy).eval()
    negative = select_context_rows(demos, [1, 0])
    changed = dataclasses.replace(negative, actions=negative.actions + 20)
    observation, target, noise, time = (
        _observation(),
        torch.randn(2, 3, 32),
        torch.randn(2, 3, 32),
        torch.tensor([0.4, 0.6]),
    )
    first = compute_ra_loss(
        model, observation, target, _mask(), demos, negative_context=negative, noise=noise, time=time, train=False
    )
    second = compute_ra_loss(
        model, observation, target, _mask(), demos, negative_context=changed, noise=noise, time=time, train=False
    )
    for key in ("source", "noisy_actions", "target_velocity", "timestep", "relevant_mse"):
        torch.testing.assert_close(getattr(first, key), getattr(second, key), atol=0, rtol=0)


def test_zero_weight_skips_negative_forward_for_singleton(tiny_policy, demos):
    model = RAPi05(tiny_policy).eval()
    result = compute_ra_loss(
        model,
        _observation(1),
        torch.randn(1, 3, 32),
        _mask()[:1],
        select_context_rows(demos, [0]),
        config=RAObjectiveConfig(adherence_weight=0),
        train=False,
    )
    assert result.irrelevant_mse is None
    assert result.margin_loss == 0
    torch.testing.assert_close(result.loss, result.mse_loss)


def test_gaussian_baseline_ablation_matches_native_masked_loss(tiny_policy):
    model = RAPi05(tiny_policy).eval()
    observation, actions, noise, time, mask = (
        _observation(),
        torch.randn(2, 3, 32),
        torch.randn(2, 3, 32),
        torch.tensor([0.3, 0.7]),
        _mask(),
    )
    cfg = RAObjectiveConfig(prefix_conditioning=False, retrieved_initialization=False, adherence=False)
    torch.manual_seed(11)
    result = compute_ra_loss(model, observation, actions, mask, None, config=cfg, noise=noise, time=time)
    torch.manual_seed(11)
    native = tiny_policy(observation, actions.masked_fill(~mask, 0), noise=noise, time=time)
    expected = (native.masked_fill(~mask, 0).sum((1, 2)) / mask.sum((1, 2))).mean()
    torch.testing.assert_close(result.loss, expected, atol=1e-6, rtol=1e-6)


def test_gaussian_flow_keeps_retrieval_conditioning_and_adherence(tiny_policy, demos, monkeypatch):
    model = RAPi05(tiny_policy).eval()
    observation, actions, noise, time, mask = (
        _observation(),
        torch.randn(2, 3, 32),
        torch.randn(2, 3, 32),
        torch.tensor([0.3, 0.7]),
        _mask(),
    )
    cfg = RAObjectiveConfig(retrieved_initialization=False, margin=100)
    contexts, inputs = [], []
    condition, velocity = model.condition_prefix, model.velocity_from_prefix

    def condition_prefix(prefix, context):
        contexts.append(context)
        return condition(prefix, context)

    def predict(prefix, state, x_t, timestep):
        inputs.append((x_t, timestep))
        return velocity(prefix, state, x_t, timestep)

    monkeypatch.setattr(model, "condition_prefix", condition_prefix)
    monkeypatch.setattr(model, "velocity_from_prefix", predict)
    output = compute_ra_loss(model, observation, actions, mask, demos, config=cfg, noise=noise, time=time, train=False)
    clean = actions.masked_fill(~mask, 0)
    torch.testing.assert_close(output.source, noise, atol=0, rtol=0)
    assert not output.source_retrieved_mask.any()
    torch.testing.assert_close(output.noisy_actions, time[:, None, None] * noise + (1 - time[:, None, None]) * clean)
    torch.testing.assert_close(output.target_velocity, noise - clean)
    assert contexts[0] is None  # Current observation is encoded before attaching either demo prefix.
    assert contexts[1] is demos
    assert contexts[2] is not None
    assert contexts[2] is not demos
    assert inputs[0][0] is inputs[1][0]
    assert inputs[0][1] is inputs[1][1]
    assert output.irrelevant_mse is not None
    assert output.margin_loss > 0  # Large test-only margin exercises both branches.
    output.loss.backward()
    assert model.demo_action_proj.weight.grad.abs().sum() > 0


def test_gaussian_sampler_uses_noise_and_keeps_demo_prefix(tiny_policy, demos, monkeypatch):
    model = RAPi05(tiny_policy).eval()
    noise, target = torch.randn(2, 3, 32), torch.randn(2, 3, 32)
    cfg = RAObjectiveConfig(retrieved_initialization=False)
    seen, contexts = [], []
    build_cache = model.build_cache

    def cache(observation, context):
        contexts.append(context)
        return build_cache(observation, context)

    def velocity(_cache, x_t, timestep):
        seen.append((x_t.clone(), timestep.clone()))
        return noise - target

    monkeypatch.setattr(model, "build_cache", cache)
    monkeypatch.setattr(model, "velocity_from_cache", velocity)
    sample = sample_ra_actions(model, torch.device("cpu"), _observation(), demos, config=cfg, noise=noise, num_steps=4)
    assert contexts[0] is demos
    torch.testing.assert_close(seen[0][0], noise, atol=0, rtol=0)
    torch.testing.assert_close(seen[0][1], torch.ones(2), atol=0, rtol=0)
    torch.testing.assert_close(sample, target, atol=1e-6, rtol=1e-6)
    # Changing the sampled Gaussian changes the initial flow state.
    sample_ra_actions(model, torch.device("cpu"), _observation(), demos, config=cfg, noise=noise + 1, num_steps=1)
    torch.testing.assert_close(seen[4][0], noise + 1, atol=0, rtol=0)


def test_retrieved_sampler_starts_at_mean_and_integrates_toward_target(tiny_policy, demos, monkeypatch):
    model = RAPi05(tiny_policy).eval()
    noise, target, mask = torch.randn(2, 3, 32), torch.randn(2, 3, 32), _mask()
    source = retrieved_action_source(demos, noise, target_mask=mask).actions
    target = target.masked_fill(~mask, 0)
    seen = []

    def velocity(_cache, x_t, timestep):
        seen.append((x_t.clone(), timestep.clone()))
        return source - target

    monkeypatch.setattr(model, "velocity_from_cache", velocity)
    actual = sample_ra_actions(
        model, torch.device("cpu"), _observation(), demos, noise=noise, action_mask=mask, num_steps=4
    )
    torch.testing.assert_close(seen[0][0], source, atol=0, rtol=0)
    torch.testing.assert_close(seen[0][1], torch.ones(2), atol=0, rtol=0)
    torch.testing.assert_close(actual, target, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    ("prefix", "prior", "adherence"), [(True, False, False), (False, True, False), (True, False, True)]
)
def test_objective_components_can_be_ablated(tiny_policy, demos, prefix, prior, adherence):
    result = compute_ra_loss(
        RAPi05(tiny_policy).eval(),
        _observation(),
        torch.randn(2, 3, 32),
        _mask(),
        demos,
        config=RAObjectiveConfig(prefix_conditioning=prefix, retrieved_initialization=prior, adherence=adherence),
        train=False,
    )
    assert torch.isfinite(result.loss)
    assert (result.irrelevant_mse is not None) == adherence


def test_invalid_masks_contexts_and_config_are_rejected(tiny_policy, demos):
    model = RAPi05(tiny_policy).eval()
    with pytest.raises(ValueError, match="requires a relevant"):
        compute_ra_loss(model, _observation(), torch.randn(2, 3, 32), _mask(), None)
    with pytest.raises(ValueError, match="distinct"):
        compute_ra_loss(model, _observation(), torch.randn(2, 3, 32), _mask(), demos, negative_context=demos)
    with pytest.raises(ValueError, match="prefix conditioning"):
        RAObjectiveConfig(prefix_conditioning=False)
    with pytest.raises(ValueError, match="finite"):
        RAObjectiveConfig(margin=float("nan"))


def test_margin_is_zero_when_irrelevant_mse_exceeds_margin(tiny_policy, demos, monkeypatch):
    model = RAPi05(tiny_policy).eval()
    predictions = [torch.zeros(2, 3, 32, requires_grad=True), torch.full((2, 3, 32), 2.0, requires_grad=True)]
    calls = iter(predictions)
    monkeypatch.setattr(model, "velocity_from_prefix", lambda *args: next(calls))
    result = compute_ra_loss(
        model,
        _observation(),
        torch.zeros(2, 3, 32),
        _mask(),
        demos,
        config=RAObjectiveConfig(retrieved_initialization=False),
        noise=torch.zeros(2, 3, 32),
        time=torch.tensor([0.3, 0.7]),
        train=False,
    )
    assert result.margin_loss == 0
    assert result.loss == 0
    gradient = torch.autograd.grad(result.loss, result.irrelevant_mse)[0]
    assert not gradient.any()


def test_context_identity_ignores_fully_padded_demos(demos):
    padded = dataclasses.replace(
        demos,
        prefix_embeddings=torch.cat([demos.prefix_embeddings, demos.prefix_embeddings], dim=1),
        token_mask=torch.cat([demos.token_mask, torch.zeros_like(demos.token_mask)], dim=1),
        actions=torch.cat([demos.actions, demos.actions], dim=1),
        action_mask=torch.cat([demos.action_mask, torch.zeros_like(demos.action_mask)], dim=1),
        references=tuple((row[0], demos.references[1 - i][0]) for i, row in enumerate(demos.references)),
    )
    assert context_tasks(padded) == context_tasks(demos)


@pytest.mark.manual
@pytest.mark.skipif(
    not os.environ.get("OPENPI_PI05_TORCH_CHECKPOINT")
    or not os.environ.get("OPENPI_RAG_MEMORY_PATH")
    or not os.environ.get("OPENPI_RAG_RETRIEVER_CHECKPOINT")
    or not torch.cuda.is_available(),
    reason="Requires allocated GPU, pi05_base, trained retriever and full train memory",
)
def test_real_ra_objective_gpu_smoke(tmp_path, monkeypatch):
    from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
    from openpi.training import config

    torch.manual_seed(0)
    checkpoint = Path(os.environ["OPENPI_PI05_TORCH_CHECKPOINT"])
    retriever_path = Path(os.environ["OPENPI_RAG_RETRIEVER_CHECKPOINT"])
    memory_path = Path(os.environ["OPENPI_RAG_MEMORY_PATH"])
    memory = DemonstrationMemory.load(memory_path, expected_partition="train", verify_hashes=False)
    assert memory.identity.base_weights_sha256 == file_sha256(checkpoint / "model.safetensors")
    assert memory.identity.retriever_weights_sha256 == file_sha256(retriever_path / "model.safetensors")
    model_config = config.get_config("pi05_libero").model
    policy = PI0Pytorch(model_config)
    safetensors.torch.load_model(policy, checkpoint / "model.safetensors")
    policy.paligemma_with_expert.to_bfloat16_for_selected_params(model_config.dtype)
    model = RAPi05(policy.to("cuda")).eval()
    policy.paligemma_with_expert.paligemma.requires_grad_(requires_grad=False)
    manifest = SplitManifest.load(memory_path / "split.json")
    stats = load_norm_stats(memory_path, manifest=manifest)
    records = memory.metadata["tasks"][:2]
    assert records[0]["dataset_id"] == records[1]["dataset_id"]
    dataset_id = records[0]["dataset_id"]
    data_config = config.LeRobotLiberoDataConfig(repo_id=dataset_id, assets=config.AssetsConfig(asset_id=".")).create(
        memory_path, model_config
    )
    dataset = LiberoDataset.from_lerobot(
        dataset_id=dataset_id,
        root=records[0]["dataset_root"],
        data_config=dataclasses.replace(data_config, norm_stats=stats),
        model_config=model_config,
        manifest=manifest,
    )
    episodes = [
        next(ep for ep in memory.support.episodes if (ep.dataset_id, ep.task_id) == (row["dataset_id"], row["task_id"]))
        for row in records
    ]
    batch = collate_samples([dataset[dataset.episode_frames(ep).start] for ep in episodes]).to("cuda")
    retriever = ActionAwareRetriever.from_pretrained(retriever_path, device="cuda")
    from openpi.rag.encoding import EncodedPrefix

    with torch.no_grad():
        prefix, _ = model.encode_prefix(batch.observation)
        keys = retriever(EncodedPrefix(prefix.embeddings, prefix.pad_mask))
    context = memory.retrieve(keys, [(ep.dataset_id, ep.task_id) for ep in episodes], exclude_episodes=episodes)
    noise, time = torch.randn_like(batch.actions), torch.tensor([0.35, 0.65], device="cuda")
    # Large margin makes the gradient probe's hinge active on both real examples;
    # it is not the proposed training hyperparameter (default margin remains .01).
    cfg = RAObjectiveConfig(margin=100.0)
    output = compute_ra_loss(
        model,
        batch.observation,
        batch.actions,
        batch.action_mask,
        context,
        config=cfg,
        noise=noise,
        time=time,
        rng=random.Random(0),
        train=False,
    )
    positive_grad, negative_grad = torch.autograd.grad(
        output.loss, (output.relevant_mse, output.irrelevant_mse), retain_graph=True
    )
    torch.testing.assert_close(positive_grad, torch.full((2,), 0.55, device="cuda"))
    torch.testing.assert_close(negative_grad, torch.full((2,), -0.05, device="cuda"))
    output.loss.backward()
    assert torch.isfinite(output.loss)
    assert torch.isfinite(model.demo_action_proj.weight.grad).all()
    assert model.demo_action_proj.weight.grad.abs().sum() > 0
    assert all(param.grad is None for param in policy.paligemma_with_expert.paligemma.parameters())
    observed = []
    original = model.velocity_from_cache

    def velocity(cache, x_t, timestep):
        if not observed:
            observed.append(x_t.clone())
        return original(cache, x_t, timestep)

    monkeypatch.setattr(model, "velocity_from_cache", velocity)
    sampled = sample_ra_actions(
        model, torch.device("cuda"), batch.observation, context, noise=noise, action_mask=batch.action_mask, num_steps=2
    )
    torch.testing.assert_close(observed[0], output.source, atol=0, rtol=0)
    assert torch.isfinite(sampled).all()
    report = {
        **output.metrics(),
        "gpu": torch.cuda.get_device_name(),
        "gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "margin_for_gradient_probe": cfg.margin,
        "default_margin": RAObjectiveConfig().margin,
        "negative_indices": output.negative_indices.tolist(),
        "real_queries": 2,
        "retrieved_source_start_max_abs_error": float((observed[0] - output.source).abs().max()),
        "projection_gradient_abs_sum": float(model.demo_action_proj.weight.grad.abs().sum()),
        "frozen_vlm_has_gradients": False,
        "sampling_finite": True,
    }
    (tmp_path / "real_objective_smoke.json").write_text(json.dumps(report, indent=2) + "\n")
