import math

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from openpi.rag.encoding import EncodedPrefix
from openpi.rag.retriever import ActionAwareRetriever
from openpi.rag.retriever import RetrieverConfig
from openpi.rag.retriever import simclr_loss


def _model():
    return ActionAwareRetriever(
        RetrieverConfig(input_dim=8, hidden_size=16, num_attention_heads=2, intermediate_size=32, dropout=0)
    ).eval()


def _prefix():
    return EncodedPrefix(
        torch.randn(4, 5, 8),
        torch.tensor([[True, True, False, False, False], [True, True, True, False, False]] * 2),
    )


def test_retriever_outputs_unit_norm_embeddings():
    model = _model()
    prefix = _prefix()
    result = model(prefix)
    assert result.shape == (4, 16)
    torch.testing.assert_close(result.norm(dim=1), torch.ones(4))
    assert model(EncodedPrefix(prefix.embeddings.bfloat16(), prefix.token_mask)).dtype == torch.float32


def test_masked_tokens_do_not_change_retrieval_embedding():
    model = _model()
    prefix = _prefix()
    modified = prefix.embeddings.clone()
    modified[~prefix.token_mask] = float("nan")
    padded = EncodedPrefix(
        torch.cat([modified, torch.full((4, 7, 8), 1e6)], dim=1),
        torch.cat([prefix.token_mask, torch.zeros(4, 7, dtype=torch.bool)], dim=1),
    )
    torch.testing.assert_close(model(prefix), model(padded))


def test_empty_observation_mask_is_rejected():
    with pytest.raises(ValueError, match="at least one valid"):
        _model()(EncodedPrefix(torch.randn(4, 5, 8), torch.zeros(4, 5, dtype=torch.bool)))


def test_simclr_positive_mapping_and_self_exclusion():
    embeddings = torch.eye(2).repeat(2, 1)
    actual = simclr_loss(embeddings, temperature=0.5)
    expected = math.log1p(2 * math.exp(-2))
    assert actual.item() == pytest.approx(expected)
    shuffled = embeddings[[0, 1, 3, 2]]
    assert simclr_loss(shuffled, temperature=0.5) > actual


def test_simclr_has_gradients_and_float32_logits():
    embeddings = torch.randn(6, 8, requires_grad=True)
    normalized = F.normalize(embeddings, dim=-1).bfloat16()
    loss = simclr_loss(normalized, temperature=0.1)
    assert loss.dtype == torch.float32
    loss.backward()
    assert embeddings.grad is not None
    assert torch.isfinite(embeddings.grad).all()
    assert embeddings.grad.abs().sum() > 0


@pytest.mark.parametrize("temperature", [0, -0.1, float("nan"), float("inf")])
def test_simclr_rejects_invalid_temperature(temperature):
    with pytest.raises(ValueError, match="finite and positive"):
        simclr_loss(torch.randn(4, 8), temperature=temperature)


@pytest.mark.parametrize("count", [0, 2, 3, 5])
def test_simclr_requires_two_halves_with_negatives(count):
    with pytest.raises(ValueError, match="two equal halves"):
        simclr_loss(torch.randn(count, 8))


def test_checkpoint_restores_config_and_embeddings(tmp_path):
    model = _model()
    prefix = _prefix()
    expected = model(prefix)
    model.save_pretrained(tmp_path)
    restored = ActionAwareRetriever.from_pretrained(tmp_path)
    assert restored.config == model.config
    assert not restored.training
    torch.testing.assert_close(restored(prefix), expected, rtol=0, atol=0)


def test_config_rejects_incompatible_attention_dimensions():
    with pytest.raises(ValueError, match="divisible"):
        RetrieverConfig(hidden_size=15, num_attention_heads=2)
