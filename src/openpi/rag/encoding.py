"""Independent, frozen pre-LLM image/text snapshots for retrieval."""

import copy
import dataclasses
import math
import pathlib

import safetensors.torch
import torch
from torch import nn

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models_pytorch import pi0_pytorch
from openpi.models_pytorch import preprocessing_pytorch


@dataclasses.dataclass(frozen=True)
class EncodedPrefix:
    embeddings: torch.Tensor  # [batch, tokens, width], before PaliGemma transformer layers
    token_mask: torch.Tensor  # [batch, tokens], excludes missing cameras and text padding


class FrozenPi05Encoder(nn.Module):
    """SigLIP, multimodal projector and text embeddings from one fixed snapshot.

    No LLM layers or action expert are needed for retrieval. ``from_model`` copies
    only these three components: it does not freeze, change mode, or share weights
    with the policy. ``no_grad`` outputs remain usable by a trainable retriever
    (unlike inference-mode tensors). This is independent of whether the policy
    itself is subsequently frozen or fully fine-tuned.
    """

    def __init__(self, vision_tower: nn.Module, projector: nn.Module, text_embedding: nn.Module, *, snapshot_id: str):
        super().__init__()
        if not snapshot_id:
            raise ValueError("snapshot_id must identify the source checkpoint")
        self.vision_tower = vision_tower
        self.projector = projector
        self.text_embedding = text_embedding
        self.snapshot_id = snapshot_id
        self.requires_grad_(requires_grad=False)
        self.eval()

    @classmethod
    def from_model(cls, model: pi0_pytorch.PI0Pytorch, *, snapshot_id: str) -> "FrozenPi05Encoder":
        if not model.pi05:
            raise ValueError("Expected a pi0.5 model")
        paligemma = model.paligemma_with_expert.paligemma
        return cls(
            copy.deepcopy(paligemma.model.vision_tower),
            copy.deepcopy(paligemma.model.multi_modal_projector),
            copy.deepcopy(paligemma.language_model.embed_tokens),
            snapshot_id=snapshot_id,
        )

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str | pathlib.Path,
        *,
        model_config: pi0_config.Pi0Config,
        device: str | torch.device = "cpu",
        snapshot_id: str | None = None,
    ) -> "FrozenPi05Encoder":
        """Load an OpenPI PyTorch conversion, releasing unused LLM/action weights.

        Convert JAX/Orbax checkpoints with examples/convert_jax_model_to_pytorch.py
        first. Transformers patches required by PI0Pytorch must be installed.
        """
        if not model_config.pi05:
            raise ValueError("Expected a pi0.5 config")
        checkpoint_dir = pathlib.Path(checkpoint_dir)
        weights = checkpoint_dir / "model.safetensors"
        if not weights.is_file():
            raise FileNotFoundError(f"Expected a converted OpenPI PyTorch checkpoint at {weights}")
        model = pi0_pytorch.PI0Pytorch(model_config)
        safetensors.torch.load_model(model, weights)
        model.paligemma_with_expert.to_bfloat16_for_selected_params(model_config.dtype)
        paligemma = model.paligemma_with_expert.paligemma
        # This model was created here, so transfer ownership rather than copy it.
        return cls(
            paligemma.model.vision_tower,
            paligemma.model.multi_modal_projector,
            paligemma.language_model.embed_tokens,
            snapshot_id=snapshot_id or str(checkpoint_dir.resolve()),
        ).to(device)

    def train(self, mode: bool = True) -> "FrozenPi05Encoder":  # noqa: FBT001, FBT002
        # A retriever's .train() must never turn on snapshot dropout.
        return super().train(mode=False)

    @torch.no_grad()
    def forward(self, observation: _model.Observation) -> EncodedPrefix:
        if observation.tokenized_prompt is None or observation.tokenized_prompt_mask is None:
            raise ValueError("Tokenized prompt and prompt mask are required")
        observation = preprocessing_pytorch.preprocess_observation_pytorch(observation, train=False)
        embeddings, masks = [], []
        # Keep the same camera order and scaling as PI0Pytorch.embed_prefix().
        for key, image in observation.images.items():
            pixels = image.permute(0, 3, 1, 2) if image.shape[-1] == 3 else image
            hidden = self.vision_tower(pixels).last_hidden_state
            image_tokens = self.projector(hidden)
            embeddings.append(image_tokens)
            masks.append(observation.image_masks[key][:, None].expand(-1, image_tokens.shape[1]))
        text_tokens = self.text_embedding(observation.tokenized_prompt)
        text_tokens = text_tokens * math.sqrt(text_tokens.shape[-1])
        embeddings.append(text_tokens)
        masks.append(observation.tokenized_prompt_mask)
        return EncodedPrefix(torch.cat(embeddings, dim=1), torch.cat(masks, dim=1).bool())
