import dataclasses
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from torch import nn
from transformers import GemmaConfig
from transformers import GemmaForCausalLM
from transformers.models.gemma.modeling_gemma import GemmaModel

from openpi.models import gemma
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch.gemma_pytorch import PaliGemmaWithExpertModel
from openpi.rag.data import LiberoDataset
from openpi.rag.data import collate_samples
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.memory import DemoContextBatch
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import MemoryIdentity
from openpi.rag.memory import file_sha256
from openpi.rag.memory import json_sha256
from openpi.rag.memory import select_support
from openpi.rag.memory_building import build_memory
from openpi.rag.ravla import DemoPrefixConfig
from openpi.rag.ravla import RAPi05
from openpi.rag.retriever import ActionAwareRetriever
from openpi.rag.retriever import RetrieverConfig


class _TinyVision(nn.Module):
    def forward(self, image):
        return SimpleNamespace(
            last_hidden_state=torch.nn.functional.adaptive_avg_pool2d(image, (2, 2)).flatten(2).transpose(1, 2)
        )


class _TinyMultimodal(nn.Module):
    def __init__(self, language_model):
        super().__init__()
        self.language_model = language_model
        self.vision_tower = _TinyVision()
        self.multi_modal_projector = nn.Linear(3, language_model.config.hidden_size)

    def get_image_features(self, image):
        hidden = self.vision_tower(image).last_hidden_state.to(self.multi_modal_projector.weight.dtype)
        return self.multi_modal_projector(hidden)


class _TinyPaliGemma(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.model = _TinyMultimodal(GemmaModel(cfg))
        self.config = SimpleNamespace(text_config=cfg)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def vision_tower(self):
        return self.model.vision_tower


class _TinyExperts(PaliGemmaWithExpertModel):
    """Native patched Gemma and native joint-attention code; only vision is tiny."""

    def __init__(self, vlm_config, action_expert_config, use_adarms, precision):
        nn.Module.__init__(self)

        def config(cfg, adarms):
            result = GemmaConfig(
                hidden_size=cfg.width,
                intermediate_size=cfg.mlp_dim,
                num_hidden_layers=cfg.depth,
                num_attention_heads=8,
                num_key_value_heads=1,
                head_dim=8,
                vocab_size=32,
                hidden_activation="gelu_pytorch_tanh",
                use_adarms=adarms,
                adarms_cond_dim=cfg.width if adarms else None,
                attention_dropout=0.0,
            )
            result._attn_implementation = "eager"  # noqa: SLF001
            return result

        self.paligemma = _TinyPaliGemma(config(vlm_config, use_adarms[0]))
        self.gemma_expert = GemmaForCausalLM(config(action_expert_config, use_adarms[1]))
        self.gemma_expert.model.embed_tokens = None


def _observation(batch_size=2, token_len=4):
    return _model.Observation(
        images={key: torch.rand(batch_size, 3, 224, 224) * 2 - 1 for key in _model.IMAGE_KEYS},
        image_masks={
            key: torch.full((batch_size,), key != "right_wrist_0_rgb", dtype=torch.bool) for key in _model.IMAGE_KEYS
        },
        state=torch.zeros(batch_size, 32),
        tokenized_prompt=torch.ones(batch_size, token_len, dtype=torch.long),
        tokenized_prompt_mask=torch.tensor([[True, True] + [False] * (token_len - 2)] * batch_size),
    )


@pytest.fixture
def tiny_policy(monkeypatch):
    return make_tiny_policy(monkeypatch)


def make_tiny_policy(monkeypatch):
    def get_config(variant):
        width = 64 if variant == "gemma_2b" else 32
        return gemma.Config(width=width, depth=2, mlp_dim=width * 2, num_heads=8, num_kv_heads=1, head_dim=8)

    monkeypatch.setattr(gemma, "get_config", get_config)
    monkeypatch.setattr(pi0_pytorch, "PaliGemmaWithExpertModel", _TinyExperts)
    monkeypatch.setattr(torch, "compile", lambda function, **_kwargs: function)
    torch.manual_seed(3)
    cfg = pi0_config.Pi0Config(
        pi05=True, dtype="float32", action_horizon=3, max_token_len=4, discrete_state_input=False
    )
    return pi0_pytorch.PI0Pytorch(cfg).eval()


@pytest.fixture
def context(tiny_policy):
    return make_demo_context()


def make_demo_context():
    prefix = torch.randn(2, 1, 6, 64)
    token_mask = torch.tensor([[[True, True, True, False, False, False]]] * 2)
    actions = torch.randn(2, 1, 3, 32)
    action_mask = torch.zeros_like(actions, dtype=torch.bool)
    action_mask[:, :, :2, :7] = True
    token_mask[1, 0, 2] = False
    action_mask[1, 0, 1] = False
    return DemoContextBatch(prefix, token_mask, actions, action_mask, torch.ones(2, 1, 16), torch.ones(2, 1), ((), ()))


def test_no_context_training_loss_and_sampling_match_base(tiny_policy):
    model = RAPi05(tiny_policy).eval()
    observation = _observation()
    actions, noise, time = torch.randn(2, 3, 32), torch.randn(2, 3, 32), torch.tensor([0.3, 0.7])
    torch.manual_seed(100)
    expected = tiny_policy(observation, actions, noise=noise, time=time)
    torch.manual_seed(100)
    actual = model(observation, actions, noise=noise, time=time)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    expected_actions = pi0_pytorch.PI0Pytorch.sample_actions(
        tiny_policy, torch.device("cpu"), observation, noise=noise, num_steps=3
    )
    actual_actions = model.sample_actions(torch.device("cpu"), observation, noise=noise, num_steps=3)
    torch.testing.assert_close(actual_actions, expected_actions, atol=0, rtol=0)


def test_prefix_layout_masks_and_original_prompt_length(tiny_policy, context):
    model = RAPi05(tiny_policy).eval()
    observation = _observation()
    baseline, _ = model.encode_prefix(observation)
    augmented, _ = model.encode_prefix(observation, context)
    assert augmented.embeddings.shape == (2, 25, 64)  # 6 demo obs + 3 demo action + 16 current tokens.
    torch.testing.assert_close(augmented.pad_mask[:, :6], context.token_mask[:, 0])
    torch.testing.assert_close(augmented.pad_mask[:, 6:9], context.action_mask[:, 0].any(-1))
    torch.testing.assert_close(augmented.pad_mask[:, 9:], baseline.pad_mask)
    assert not augmented.attention_groups.any()
    attention = pi0_pytorch.make_att_2d_masks(augmented.pad_mask, augmented.attention_groups)
    assert attention[0, 0, 9]  # Demo and current tokens can attend in both directions.
    assert attention[0, 9, 0]
    assert not attention[:, :, 3:6].any()


def test_masked_payload_values_do_not_affect_predictions(tiny_policy, context):
    model = RAPi05(tiny_policy).eval()
    observation, noise, time = _observation(), torch.randn(2, 3, 32), torch.tensor([0.4, 0.6])
    modified = dataclasses.replace(
        context,
        prefix_embeddings=context.prefix_embeddings.masked_fill(~context.token_mask[..., None], float("nan")),
        actions=context.actions.masked_fill(~context.action_mask, float("nan")),
    )
    with torch.no_grad():
        expected = model.predict_velocity(observation, noise, time, context)
        actual = model.predict_velocity(observation, noise, time, modified)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_demo_context_changes_velocity(tiny_policy, context):
    model = RAPi05(tiny_policy).eval()
    observation, noise, time = _observation(), torch.randn(2, 3, 32), torch.tensor([0.4, 0.6])
    with torch.no_grad():
        first = model.predict_velocity(observation, noise, time, context)
        changed = model.predict_velocity(
            observation, noise, time, dataclasses.replace(context, actions=context.actions + 3)
        )
    assert (first - changed).abs().max() > 1e-7


def test_demo_projection_gradients_pass_through_frozen_vlm(tiny_policy, context):
    model = RAPi05(tiny_policy).train()
    tiny_policy.paligemma_with_expert.paligemma.requires_grad_(requires_grad=False)
    prefixes = context.prefix_embeddings.clone().requires_grad_()
    context = dataclasses.replace(context, prefix_embeddings=prefixes)
    loss = model(
        _observation(),
        torch.randn(2, 3, 32),
        noise=torch.randn(2, 3, 32),
        time=torch.tensor([0.3, 0.7]),
        context=context,
    )
    loss.mean().backward()
    for parameter in (
        model.demo_action_proj.weight,
        model.temporal_embedding.weight,
        model.role_embedding.weight,
        model.demo_embedding.weight,
    ):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all()
        assert parameter.grad.abs().sum() > 0
    assert prefixes.grad is not None
    assert prefixes.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in tiny_policy.paligemma_with_expert.paligemma.parameters())
    assert tiny_policy.action_in_proj.weight.grad.abs().sum() > 0


def test_joint_forward_and_cached_velocity_match_and_cache_is_immutable(tiny_policy, context):
    model = RAPi05(tiny_policy).eval()
    observation, noise, time = _observation(), torch.randn(2, 3, 32), torch.tensor([0.4, 0.6])
    with torch.no_grad():
        expected = model.predict_velocity(observation, noise, time, context)
        cache = model.build_cache(observation, context)
        before = [(key.clone(), value.clone()) for key, value in cache.key_values]
        actual = model.velocity_from_cache(cache, noise, time)
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-5)
        for _ in range(3):
            model.velocity_from_cache(cache, noise, time)
        for (key, value), (old_key, old_value) in zip(cache.key_values, before, strict=True):
            torch.testing.assert_close(key, old_key, atol=0, rtol=0)
            torch.testing.assert_close(value, old_value, atol=0, rtol=0)
    assert cache.key_values.get_seq_length() == 25


def test_sample_actions_encodes_prefix_once_and_keeps_gaussian_flow(tiny_policy, context, monkeypatch):
    model = RAPi05(tiny_policy).eval()
    observation, noise = _observation(), torch.randn(2, 3, 32)
    calls = []
    original = model.build_cache

    def build(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(model, "build_cache", build)
    result = model.sample_actions(torch.device("cpu"), observation, noise=noise.clone(), num_steps=3, context=context)
    assert len(calls) == 1
    assert result.shape == noise.shape
    assert torch.isfinite(result).all()


def test_context_validation_and_eval_only_cache(tiny_policy, context):
    model = RAPi05(tiny_policy)
    observation = _observation()
    with pytest.raises(ValueError, match="eval mode"):
        model.build_cache(observation, context)
    model.eval()
    with pytest.raises(ValueError, match="horizon"):
        model.encode_prefix(observation, dataclasses.replace(context, actions=context.actions[:, :, :1]))
    with pytest.raises(ValueError, match="finite"):
        model.encode_prefix(
            observation, dataclasses.replace(context, actions=torch.full_like(context.actions, float("nan")))
        )
    with pytest.raises(ValueError, match="positive integer"):
        model.sample_actions(torch.device("cpu"), observation, num_steps=0)


def test_sampler_uses_supplied_gaussian_source_and_euler_direction(tiny_policy, context, monkeypatch):
    model = RAPi05(tiny_policy).eval()
    noise = torch.randn(2, 3, 32)
    seen = []

    def velocity(_cache, x_t, timestep):
        seen.append(x_t.clone())
        return torch.ones_like(x_t)

    monkeypatch.setattr(model, "velocity_from_cache", velocity)
    result = model.sample_actions(
        torch.device("cpu"), _observation(), noise=noise.clone(), num_steps=4, context=context
    )
    torch.testing.assert_close(seen[0], noise, atol=0, rtol=0)
    torch.testing.assert_close(result, noise - 1, atol=5e-7, rtol=1e-6)


def test_padded_second_demo_and_all_padded_context_have_no_effect(tiny_policy, context):
    model = RAPi05(tiny_policy, DemoPrefixConfig(max_demos=2)).eval()
    padded = dataclasses.replace(
        context,
        prefix_embeddings=torch.cat(
            [context.prefix_embeddings, torch.full_like(context.prefix_embeddings, float("nan"))], dim=1
        ),
        token_mask=torch.cat([context.token_mask, torch.zeros_like(context.token_mask)], dim=1),
        actions=torch.cat([context.actions, torch.full_like(context.actions, float("nan"))], dim=1),
        action_mask=torch.cat([context.action_mask, torch.zeros_like(context.action_mask)], dim=1),
    )
    observation, noise, time = _observation(), torch.randn(2, 3, 32), torch.tensor([0.4, 0.6])
    with torch.no_grad():
        expected = model.predict_velocity(observation, noise, time, context)
        torch.testing.assert_close(
            model.predict_velocity(observation, noise, time, padded), expected, atol=2e-6, rtol=2e-5
        )
        empty = dataclasses.replace(
            context, token_mask=torch.zeros_like(context.token_mask), action_mask=torch.zeros_like(context.action_mask)
        )
        baseline = model.predict_velocity(observation, noise, time)
        torch.testing.assert_close(
            model.predict_velocity(observation, noise, time, empty), baseline, atol=2e-6, rtol=2e-5
        )


def test_bfloat16_backbone_accepts_fp32_demo_actions(tiny_policy, context):
    tiny_policy.paligemma_with_expert.to_bfloat16_for_selected_params("bfloat16")
    model = RAPi05(tiny_policy).eval()
    velocity = model.predict_velocity(_observation(), torch.randn(2, 3, 32), torch.tensor([0.4, 0.6]), context)
    assert velocity.dtype == torch.float32
    assert torch.isfinite(velocity).all()
    velocity.square().mean().backward()
    assert model.demo_action_proj.weight.grad is not None
    assert torch.isfinite(model.demo_action_proj.weight.grad).all()


def test_wrapper_state_dict_round_trip(tiny_policy, context, tmp_path):
    model = RAPi05(tiny_policy).eval()
    observation, noise, time = _observation(), torch.randn(2, 3, 32), torch.tensor([0.4, 0.6])
    with torch.no_grad():
        expected = model.predict_velocity(observation, noise, time, context)
    safetensors.torch.save_model(model, tmp_path / "model.safetensors")
    with torch.no_grad():
        model.demo_action_proj.weight.add_(1)
    safetensors.torch.load_model(model, tmp_path / "model.safetensors")
    with torch.no_grad():
        torch.testing.assert_close(model.predict_velocity(observation, noise, time, context), expected, atol=0, rtol=0)


def test_construction_keeps_base_weights_and_trainability(tiny_policy):
    before = {name: (param.data_ptr(), param.requires_grad) for name, param in tiny_policy.named_parameters()}
    model = RAPi05(tiny_policy)
    assert model.policy is tiny_policy
    assert before == {name: (param.data_ptr(), param.requires_grad) for name, param in tiny_policy.named_parameters()}
    with pytest.raises(ValueError, match="max_demos"):
        DemoPrefixConfig(max_demos=0)


def test_lerobot_to_memory_retrieval_to_native_policy(tiny_policy, rag_data, tmp_path):
    dataset = LiberoDataset.from_lerobot(
        dataset_id="test/rag-libero",
        root=rag_data.root,
        data_config=rag_data.data_config,
        model_config=tiny_policy.config,
        manifest=rag_data.manifest,
    )
    encoder = FrozenPi05Encoder.from_model(tiny_policy, snapshot_id="tiny-native")
    retriever = ActionAwareRetriever(
        RetrieverConfig(
            input_dim=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, dropout=0
        )
    )
    retriever.save_pretrained(tmp_path / "head")
    identity = MemoryIdentity(
        snapshot_id=encoder.snapshot_id,
        base_weights_sha256=json_sha256("tiny-native"),
        retriever_weights_sha256=file_sha256(tmp_path / "head/model.safetensors"),
        retriever_config_sha256=file_sha256(tmp_path / "head/config.json"),
        norm_stats_sha256=file_sha256(rag_data.norm_path / "norm_stats.json"),
        split_sha256=file_sha256(rag_data.manifest_path),
        model_config_sha256=json_sha256(dataclasses.asdict(tiny_policy.config)),
        preprocessing_sha256=json_sha256(
            {
                "preprocessing": {"image_resolution": [224, 224], "random_augmentation": False},
                "use_quantile_norm": True,
                "video_backend": "pyav",
            }
        ),
        action_horizon=3,
        action_dim=32,
        prefix_dim=64,
        key_dim=16,
    )
    memory = build_memory(
        [dataset],
        encoder,
        retriever,
        memory_path=tmp_path / "memory",
        identity=identity,
        support=select_support([dataset], num_trajs_per_task=2, frame_stride=2),
        batch_size=2,
    )
    query = collate_samples([dataset[0]])
    with torch.no_grad():
        keys = retriever(encoder(query.observation))
    context = memory.retrieve(keys, [("test/rag-libero", 0)], exclude_episodes=[query.sources[0].episode])
    model = RAPi05(tiny_policy).eval()
    tiny_policy.paligemma_with_expert.paligemma.requires_grad_(requires_grad=False)
    noise, time = torch.randn(1, 3, 32), torch.tensor([0.5])
    velocity = model.predict_velocity(query.observation, noise, time, context)
    velocity.square().mean().backward()
    assert model.demo_action_proj.weight.grad.abs().sum() > 0
    assert context.references[0][0].source.episode != query.sources[0].episode
    with torch.no_grad():
        cache = model.build_cache(query.observation, context)
        torch.testing.assert_close(
            model.velocity_from_cache(cache, noise, time), velocity.detach(), atol=2e-6, rtol=2e-5
        )


@pytest.mark.manual
@pytest.mark.skipif(
    not os.environ.get("OPENPI_PI05_TORCH_CHECKPOINT")
    or not os.environ.get("OPENPI_RAG_MEMORY_PATH")
    or not torch.cuda.is_available(),
    reason="Requires an allocated GPU, real pi05 checkpoint and built memory",
)
def test_real_pi05_memory_prefix_gpu_smoke(tmp_path):
    from openpi.training import config

    torch.manual_seed(0)
    checkpoint = Path(os.environ["OPENPI_PI05_TORCH_CHECKPOINT"])
    memory = DemonstrationMemory.load(
        os.environ["OPENPI_RAG_MEMORY_PATH"], expected_partition="train", verify_hashes=False
    )
    assert memory.identity.base_weights_sha256 == file_sha256(checkpoint / "model.safetensors")
    model_config = config.get_config("pi05_libero").model
    policy = pi0_pytorch.PI0Pytorch(model_config)
    safetensors.torch.load_model(policy, checkpoint / "model.safetensors")
    policy.paligemma_with_expert.to_bfloat16_for_selected_params(model_config.dtype)
    model = RAPi05(policy.to("cuda")).eval()
    policy.paligemma_with_expert.paligemma.requires_grad_(requires_grad=False)
    observation = _observation(batch_size=1, token_len=model_config.max_token_len)
    observation = dataclasses.replace(
        observation,
        images={key: value.cuda() for key, value in observation.images.items()},
        image_masks={key: value.cuda() for key, value in observation.image_masks.items()},
        state=observation.state.cuda(),
        tokenized_prompt=observation.tokenized_prompt.cuda(),
        tokenized_prompt_mask=observation.tokenized_prompt_mask.cuda(),
    )
    record = memory.metadata["tasks"][0]
    excluded = next(
        ep for ep in memory.support.episodes if (ep.dataset_id, ep.task_id) == (record["dataset_id"], record["task_id"])
    )
    context = memory.retrieve(
        torch.ones(1, memory.identity.key_dim), [(record["dataset_id"], record["task_id"])], exclude_episodes=[excluded]
    ).to("cuda")
    noise, time = torch.randn(1, 10, 32, device="cuda"), torch.tensor([0.5], device="cuda")
    full = model.predict_velocity(observation, noise, time, context)
    full.square().mean().backward()
    gradient_sums = {}
    for name in ("demo_action_proj", "temporal_embedding", "role_embedding", "demo_embedding"):
        gradient = getattr(model, name).weight.grad
        assert gradient is not None
        assert gradient.abs().sum() > 0
        assert torch.isfinite(gradient).all()
        gradient_sums[name] = float(gradient.abs().sum())
    assert all(parameter.grad is None for parameter in policy.paligemma_with_expert.paligemma.parameters())
    full = full.detach()
    with torch.no_grad():
        cache = model.build_cache(observation, context)
        original_kv = [(key.clone(), value.clone()) for key, value in cache.key_values]
        cached = model.velocity_from_cache(cache, noise, time)
        # Native joint and cached attention use different GEMM shapes. In BF16
        # this also drifts for the unmodified baseline; use normalized RMSE and
        # a baseline control, then a stricter FP32 oracle below for mask/logic parity.
        relative_rmse = float((full - cached).square().mean().sqrt() / full.square().mean().sqrt())
        assert relative_rmse < 0.01
        bf16_max_abs_error = float((full - cached).abs().max())
        for _ in range(2):
            model.velocity_from_cache(cache, noise, time)
        for (key, value), (old_key, old_value) in zip(cache.key_values, original_kv, strict=True):
            assert torch.equal(key, old_key)
            assert torch.equal(value, old_value)
        assert torch.isfinite(
            model.sample_actions(torch.device("cuda"), observation, noise=noise, num_steps=2, context=context)
        ).all()
        baseline = pi0_pytorch.PI0Pytorch.sample_actions(
            policy, torch.device("cuda"), observation, noise=noise, num_steps=2
        )
        no_context = model.sample_actions(torch.device("cuda"), observation, noise=noise, num_steps=2)
        torch.testing.assert_close(no_context, baseline, atol=0, rtol=0)
        baseline_full = model.predict_velocity(observation, noise, time)
        baseline_cache = model.build_cache(observation)
        baseline_cached = model.velocity_from_cache(baseline_cache, noise, time)
        baseline_relative_rmse = float(
            (baseline_full - baseline_cached).square().mean().sqrt() / baseline_full.square().mean().sqrt()
        )
        assert baseline_relative_rmse < 0.01
    report = {
        "full_cached_max_abs_error": bf16_max_abs_error,
        "full_cached_relative_rmse": relative_rmse,
        "baseline_full_cached_max_abs_error": float((baseline_full - baseline_cached).abs().max()),
        "baseline_full_cached_relative_rmse": baseline_relative_rmse,
        "bf16_gpu_peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "prefix_tokens": cache.pad_mask.shape[1],
        "projection_gradient_abs_sum": gradient_sums["demo_action_proj"],
        "gradient_abs_sums": gradient_sums,
        "no_context_sampling_max_abs_error": float((no_context - baseline).abs().max()),
        "cache_immutable": True,
        "frozen_vlm_has_gradients": False,
        "sampling_finite": True,
        "seed": 0,
        "gpu": torch.cuda.get_device_name(),
    }
    model.zero_grad(set_to_none=True)
    del cache, baseline_cache, original_kv, cached
    previous_precision = torch.get_float32_matmul_precision()
    try:
        with torch.no_grad():
            policy.paligemma_with_expert.to(dtype=torch.float32)
            torch.set_float32_matmul_precision("highest")
            fp32_full = model.predict_velocity(observation, noise, time, context)
            fp32_cache = model.build_cache(observation, context)
            fp32_cached = model.velocity_from_cache(fp32_cache, noise, time)
            torch.testing.assert_close(fp32_cached, fp32_full, atol=1e-4, rtol=1e-4)
            report["fp32_full_cached_max_abs_error"] = float((fp32_full - fp32_cached).abs().max())
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    report["gpu_peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 1024**3
    (tmp_path / "real_prefix_smoke.json").write_text(json.dumps(report, indent=2) + "\n")
