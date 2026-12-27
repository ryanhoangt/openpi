"""RA-VLA action-aware retriever over frozen pi0.5 prefix embeddings."""

import dataclasses
import json
import math
import pathlib

import safetensors.torch
import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812
from transformers import BertConfig
from transformers.models.bert.modeling_bert import BertEncoder

from openpi.rag.encoding import EncodedPrefix


@dataclasses.dataclass(frozen=True)
class RetrieverConfig:
    input_dim: int = 2048
    hidden_size: int = 512
    num_hidden_layers: int = 2
    num_attention_heads: int = 8
    intermediate_size: int = 1024
    dropout: float = 0.1

    def __post_init__(self):
        if (
            min(
                self.input_dim,
                self.hidden_size,
                self.num_hidden_layers,
                self.num_attention_heads,
                self.intermediate_size,
            )
            < 1
        ):
            raise ValueError("Retriever dimensions and layer counts must be positive")
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0, 1)")


class ActionAwareRetriever(nn.Module):
    """Projection → BERT encoder → masked mean pooling → L2 normalization.

    BertEncoder is used directly, as in the RA-VLA implementation: there is no
    added BERT vocabulary, CLS token or learned positional embedding layer.
    """

    def __init__(self, config: RetrieverConfig | None = None):
        super().__init__()
        config = config or RetrieverConfig()
        self.config = config
        self.linear = nn.Linear(config.input_dim, config.hidden_size)
        bert_config = BertConfig(
            hidden_size=config.hidden_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=config.num_attention_heads,
            intermediate_size=config.intermediate_size,
            hidden_dropout_prob=config.dropout,
            attention_probs_dropout_prob=config.dropout,
        )
        bert_config._attn_implementation = "eager"  # noqa: SLF001
        self.encoder = BertEncoder(bert_config)

    def forward(self, prefix: EncodedPrefix) -> torch.Tensor:
        embeddings, mask = prefix.embeddings, prefix.token_mask
        if embeddings.ndim != 3 or embeddings.shape[-1] != self.config.input_dim:
            raise ValueError(f"Expected prefix embeddings [batch, tokens, {self.config.input_dim}]")
        if mask.shape != embeddings.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected a boolean prefix mask [batch, tokens]")
        if not mask.any(dim=1).all():
            raise ValueError("Each observation must contain at least one valid prefix token")
        # All-masked columns (missing cameras/text padding) carry no information.
        # Removing them is equivalent here because BertEncoder adds no positions.
        keep = mask.any(dim=0)
        mask = mask[:, keep]
        embeddings = embeddings[:, keep].to(dtype=self.linear.weight.dtype)
        embeddings = embeddings.masked_fill(~mask[..., None], 0)
        hidden = self.linear(embeddings)
        attention_mask = (~mask[:, None, None, :]).to(hidden.dtype) * torch.finfo(hidden.dtype).min
        hidden = self.encoder(hidden, attention_mask=attention_mask, return_dict=True).last_hidden_state
        pooled = hidden.masked_fill(~mask[..., None], 0).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        return F.normalize(pooled, p=2, dim=-1)

    def save_pretrained(self, directory: str | pathlib.Path) -> None:
        directory = pathlib.Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "config.json").write_text(
            json.dumps({"schema_version": 1, **dataclasses.asdict(self.config)}, indent=2) + "\n"
        )
        safetensors.torch.save_model(self, directory / "model.safetensors")

    @classmethod
    def from_pretrained(
        cls, directory: str | pathlib.Path, *, device: str | torch.device = "cpu"
    ) -> "ActionAwareRetriever":
        directory = pathlib.Path(directory)
        config = json.loads((directory / "config.json").read_text())
        if config.pop("schema_version") != 1:
            raise ValueError("Unsupported retriever checkpoint schema")
        model = cls(RetrieverConfig(**config)).to(device)
        safetensors.torch.load_model(model, directory / "model.safetensors", device=str(device))
        return model.eval()


def simclr_loss(embeddings: torch.Tensor, *, temperature: float = 0.01) -> torch.Tensor:
    """Symmetric in-batch contrastive loss for [anchors, matching positives]."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive")
    if embeddings.ndim != 2 or len(embeddings) < 4 or len(embeddings) % 2:
        raise ValueError("Expected two equal halves containing at least two positive pairs")
    logits = (embeddings.float() @ embeddings.float().T) / temperature
    logits = logits.masked_fill(torch.eye(len(embeddings), device=embeddings.device, dtype=torch.bool), -torch.inf)
    labels = torch.arange(len(embeddings), device=embeddings.device).roll(len(embeddings) // 2)
    return F.cross_entropy(logits, labels)
