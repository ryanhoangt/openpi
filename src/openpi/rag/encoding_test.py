import dataclasses
import os
from types import SimpleNamespace

import pytest
import safetensors.torch
import torch
from torch import nn

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import preprocessing_pytorch
from openpi.rag.encoding import FrozenPi05Encoder


class _Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.proj = nn.Linear(3, 4)
        self.dropout = nn.Dropout(0.5)

    def forward(self, image):
        tokens = self.pool(image).flatten(2).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=self.dropout(self.proj(tokens)))


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.paligemma = nn.Module()
        self.paligemma.model = nn.Module()
        self.paligemma.model.vision_tower = _Vision()
        self.paligemma.model.multi_modal_projector = nn.Linear(4, 8)
        self.paligemma.language_model = nn.Module()
        self.paligemma.language_model.embed_tokens = nn.Embedding(16, 8)

    def embed_image(self, image):
        hidden = self.paligemma.model.vision_tower(image).last_hidden_state
        return self.paligemma.model.multi_modal_projector(hidden)

    def embed_language_tokens(self, tokens):
        return self.paligemma.language_model.embed_tokens(tokens)

    def to_bfloat16_for_selected_params(self, precision):
        self.to(dtype=getattr(torch, precision))


class _Policy(nn.Module):
    embed_prefix = pi0_pytorch.PI0Pytorch.embed_prefix

    def __init__(self):
        super().__init__()
        self.pi05 = True
        self.paligemma_with_expert = _Backbone()
        self.action_expert = nn.Linear(8, 8)

    def _apply_checkpoint(self, func, *args):
        return func(*args)


def _observation(device="cpu", *, max_tokens=4):
    tokens = torch.zeros((2, max_tokens), dtype=torch.int32, device=device)
    tokens[:, :2] = torch.tensor([[1, 2], [3, 4]], device=device)
    masks = torch.zeros_like(tokens, dtype=torch.bool)
    masks[:, :2] = True
    return _model.Observation(
        images={key: torch.rand(2, 3, 224, 224, device=device) * 2 - 1 for key in _model.IMAGE_KEYS},
        image_masks={
            key: torch.full((2,), key != "right_wrist_0_rgb", dtype=torch.bool, device=device)
            for key in _model.IMAGE_KEYS
        },
        state=torch.zeros(2, 32, device=device),
        tokenized_prompt=tokens,
        tokenized_prompt_mask=masks,
    )


def _baseline_prefix(model, observation):
    observation = preprocessing_pytorch.preprocess_observation_pytorch(observation, train=False)
    return model.embed_prefix(
        list(observation.images.values()),
        list(observation.image_masks.values()),
        observation.tokenized_prompt,
        observation.tokenized_prompt_mask,
    )


def test_matches_original_prefix_scaling_order_and_masks():
    model = _Policy().eval()
    encoder = FrozenPi05Encoder.from_model(model, snapshot_id="test-base")
    observation = _observation()
    expected, expected_mask, ar_mask = _baseline_prefix(model, observation)
    actual = encoder(observation)
    torch.testing.assert_close(actual.embeddings, expected)
    torch.testing.assert_close(actual.token_mask, expected_mask)
    assert not ar_mask.any()
    assert actual.embeddings.shape == (2, 16, 8)
    assert actual.token_mask.sum(dim=1).tolist() == [10, 10]
    assert not actual.token_mask[:, 8:12].any()  # Missing right wrist.
    assert not actual.token_mask[:, -2:].any()  # Text padding.


def test_snapshot_does_not_freeze_or_share_policy_weights():
    model = _Policy().train()
    encoder = FrozenPi05Encoder.from_model(model, snapshot_id="test-base")
    assert model.training
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert not any(parameter.requires_grad for parameter in encoder.parameters())
    policy_ptrs = {parameter.data_ptr() for parameter in model.parameters()}
    assert all(parameter.data_ptr() not in policy_ptrs for parameter in encoder.parameters())
    observation = _observation()
    before = encoder(observation).embeddings.clone()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1)
    torch.testing.assert_close(encoder(observation).embeddings, before)


def test_snapshot_stays_in_eval_and_can_feed_trainable_retriever():
    encoder = FrozenPi05Encoder.from_model(_Policy(), snapshot_id="test-base")
    encoder.train()
    assert not any(module.training for module in encoder.modules())
    observation = _observation()
    prefix = encoder(observation)
    assert not prefix.embeddings.requires_grad
    torch.testing.assert_close(encoder(observation).embeddings, prefix.embeddings)
    head = nn.Linear(8, 2)
    pooled = (prefix.embeddings * prefix.token_mask[..., None]).sum(dim=1)
    head(pooled).square().mean().backward()
    assert head.weight.grad is not None
    assert head.weight.grad.abs().sum() > 0
    assert all(parameter.grad is None for parameter in encoder.parameters())


def test_channels_last_and_channels_first_observations_match():
    encoder = FrozenPi05Encoder.from_model(_Policy(), snapshot_id="test-base")
    observation = _observation()
    channels_last = dataclasses.replace(
        observation, images={key: image.permute(0, 2, 3, 1) for key, image in observation.images.items()}
    )
    torch.testing.assert_close(encoder(observation).embeddings, encoder(channels_last).embeddings)


def test_missing_prompt_is_rejected():
    encoder = FrozenPi05Encoder.from_model(_Policy(), snapshot_id="test-base")
    observation = dataclasses.replace(_observation(), tokenized_prompt=None, tokenized_prompt_mask=None)
    with pytest.raises(ValueError, match="Tokenized prompt"):
        encoder(observation)


def test_converted_checkpoint_loader_with_small_model(tmp_path, monkeypatch):
    model = _Policy().eval()
    safetensors.torch.save_model(model, tmp_path / "model.safetensors")
    monkeypatch.setattr(pi0_pytorch, "PI0Pytorch", lambda config: _Policy())
    restored = FrozenPi05Encoder.from_checkpoint(
        tmp_path, model_config=pi0_config.Pi0Config(pi05=True, dtype="float32")
    )
    expected = FrozenPi05Encoder.from_model(model, snapshot_id="test-base")
    observation = _observation()
    torch.testing.assert_close(restored(observation).embeddings, expected(observation).embeddings)
    assert restored.snapshot_id == str(tmp_path.resolve())


def test_checkpoint_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="converted OpenPI PyTorch"):
        FrozenPi05Encoder.from_checkpoint(tmp_path, model_config=pi0_config.Pi0Config(pi05=True))
    with pytest.raises(ValueError, match="pi0.5 config"):
        FrozenPi05Encoder.from_checkpoint(tmp_path, model_config=pi0_config.Pi0Config())


@pytest.mark.manual
@pytest.mark.skipif(not os.environ.get("OPENPI_PI05_TORCH_CHECKPOINT"), reason="Requires a converted pi05 checkpoint")
def test_pretrained_pi05_prefix_parity():
    """Run explicitly with real weights and patches; use allocated CUDA when available."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = os.environ["OPENPI_PI05_TORCH_CHECKPOINT"]
    model_config = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False)
    model = pi0_pytorch.PI0Pytorch(model_config)
    safetensors.torch.load_model(model, os.path.join(checkpoint, "model.safetensors"))
    model.paligemma_with_expert.to_bfloat16_for_selected_params(model_config.dtype)
    model = model.to(device).eval()
    encoder = FrozenPi05Encoder.from_model(model, snapshot_id=checkpoint)
    observation = _observation(device, max_tokens=model_config.max_token_len)
    with torch.no_grad():
        expected, expected_mask, _ = _baseline_prefix(model, observation)
    actual = encoder(observation)
    torch.testing.assert_close(actual.embeddings, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual.token_mask, expected_mask)
    assert actual.embeddings.shape == (2, 968, 2048)
    assert actual.token_mask.sum(dim=1).tolist() == [514, 514]
    restored = FrozenPi05Encoder.from_checkpoint(checkpoint, model_config=model_config, device=device)
    torch.testing.assert_close(restored(observation).embeddings, actual.embeddings, rtol=0, atol=0)
