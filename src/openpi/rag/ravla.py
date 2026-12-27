"""Demo-prefix conditioning for native PyTorch pi0.5 (Gaussian flow objective)."""

import dataclasses
import math

import torch
from torch import nn
import torch.nn.functional as F  # noqa: N812
from transformers.cache_utils import Cache

from openpi.models import model as _model
from openpi.models_pytorch.pi0_pytorch import PI0Pytorch
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
from openpi.rag.memory import DemoContextBatch


@dataclasses.dataclass(frozen=True)
class DemoPrefixConfig:
    max_demos: int = 1
    embedding_init_std: float = 0.02

    def __post_init__(self):
        if self.max_demos < 1 or not math.isfinite(self.embedding_init_std) or self.embedding_init_std <= 0:
            raise ValueError("Expected positive max_demos and finite positive embedding_init_std")


@dataclasses.dataclass(frozen=True)
class PrefixEmbeddings:
    embeddings: torch.Tensor
    pad_mask: torch.Tensor
    attention_groups: torch.Tensor


@dataclasses.dataclass(frozen=True)
class PrefixCache:
    state: torch.Tensor
    pad_mask: torch.Tensor
    key_values: Cache


class RAPi05(nn.Module):
    """Own a base policy and add demo tokens before its image/text prefix.

    This wrapper changes no base weights or trainability settings at construction.
    Cached demo features are valid only while policy vision/text embeddings match
    that snapshot. With changing embeddings, callers must re-encode raw demos and
    supply live prefix tensors; this module never detaches those tensors.

    Sampling is eager. The base constructor's compiled sample_actions attribute is
    deliberately bypassed by calling the native class method for context=None.
    """

    def __init__(self, policy: PI0Pytorch, prefix_config: DemoPrefixConfig | None = None):
        super().__init__()
        if not policy.pi05 or policy.config.action_dim != 32:
            raise ValueError("Expected a native pi0.5 policy with action_dim=32")
        self.policy = policy
        self.config = policy.config
        self.prefix_config = prefix_config or DemoPrefixConfig()
        embedding = policy.paligemma_with_expert.paligemma.language_model.embed_tokens
        self.prefix_dim = embedding.weight.shape[1]
        # Keep the new modules FP32 even when the policy's VLM is BF16.
        self.demo_action_proj = nn.Linear(self.config.action_dim, self.prefix_dim)
        self.temporal_embedding = nn.Embedding(self.config.action_horizon, self.prefix_dim)
        self.role_embedding = nn.Embedding(3, self.prefix_dim)  # demo observation, demo action, current observation
        self.demo_embedding = nn.Embedding(self.prefix_config.max_demos, self.prefix_dim)
        for module in (self.temporal_embedding, self.role_embedding, self.demo_embedding):
            nn.init.normal_(module.weight, std=self.prefix_config.embedding_init_std)
        self.to(device=embedding.weight.device)

    def gradient_checkpointing_enable(self):
        self.policy.gradient_checkpointing_enable()

    def gradient_checkpointing_disable(self):
        self.policy.gradient_checkpointing_disable()

    def _demo_tokens(self, context: DemoContextBatch, *, batch_size: int, device, dtype):
        prefix, token_mask, actions, action_mask = (
            context.prefix_embeddings,
            context.token_mask,
            context.actions,
            context.action_mask,
        )
        if prefix.ndim != 4 or prefix.shape[0] != batch_size or prefix.shape[-1] != self.prefix_dim:
            raise ValueError("Expected demo prefix [batch, demos, tokens, policy_prefix_dim]")
        _, num_demos, num_tokens, _ = prefix.shape
        if not 1 <= num_demos <= self.prefix_config.max_demos or num_tokens < 1:
            raise ValueError("Demo count/tokens exceed the prefix configuration")
        if token_mask.shape != prefix.shape[:3] or token_mask.dtype != torch.bool:
            raise ValueError("Expected boolean demo token mask [batch, demos, tokens]")
        if actions.shape != (batch_size, num_demos, self.config.action_horizon, self.config.action_dim):
            raise ValueError("Demo action horizon/dimensions do not match the policy")
        if action_mask.shape != actions.shape or action_mask.dtype != torch.bool:
            raise ValueError("Expected a boolean demo action mask matching actions")
        if any(value.device != device for value in (prefix, token_mask, actions, action_mask)):
            raise ValueError("Move demo context and observations to the same device")
        if (
            not torch.isfinite(prefix.masked_select(token_mask[..., None])).all()
            or not torch.isfinite(actions.masked_select(action_mask)).all()
        ):
            raise ValueError("Valid demo tokens/actions must be finite")
        prefix = prefix.masked_fill(~token_mask[..., None], 0).to(dtype)
        actions = actions.masked_fill(~action_mask, 0).to(self.demo_action_proj.weight.dtype)
        action_tokens = self.demo_action_proj(actions).to(dtype)
        action_valid = action_mask.any(dim=-1)
        segment = self.demo_embedding.weight[:num_demos].to(dtype)[None, :, None, :]
        prefix = prefix + segment + self.role_embedding.weight[0].to(dtype)
        action_tokens = (
            action_tokens
            + segment
            + self.role_embedding.weight[1].to(dtype)
            + self.temporal_embedding.weight.to(dtype)[None, None, :, :]
        )
        prefix = prefix.masked_fill(~token_mask[..., None], 0)
        action_tokens = action_tokens.masked_fill(~action_valid[..., None], 0)
        return (
            torch.cat([prefix, action_tokens], dim=2).flatten(1, 2),
            torch.cat([token_mask, action_valid], dim=2).flatten(1, 2),
        )

    def embed_prefix(
        self, images, image_masks, tokens, token_masks, *, context: DemoContextBatch | None = None
    ) -> PrefixEmbeddings:
        embeddings, pad_mask, attention_groups = self.policy.embed_prefix(images, image_masks, tokens, token_masks)
        return self.condition_prefix(PrefixEmbeddings(embeddings, pad_mask, attention_groups), context)

    def condition_prefix(self, prefix: PrefixEmbeddings, context: DemoContextBatch | None = None) -> PrefixEmbeddings:
        """Attach demos to an already encoded current observation, without mutating it."""
        if context is None:
            return prefix
        embeddings, pad_mask = prefix.embeddings, prefix.pad_mask
        demos, demo_mask = self._demo_tokens(
            context, batch_size=len(embeddings), device=embeddings.device, dtype=embeddings.dtype
        )
        # A fully padded demo has no effect on the current role, allowing padded K.
        has_demo = demo_mask.any(dim=1)[:, None, None]
        embeddings = embeddings + has_demo * self.role_embedding.weight[2].to(embeddings.dtype)
        embeddings = torch.cat([demos, embeddings], dim=1)
        pad_mask = torch.cat([demo_mask, pad_mask], dim=1)
        # Demo/current prefixes have one bidirectional attention group. The action
        # expert suffix starts its own group using the unchanged native mask.
        return PrefixEmbeddings(embeddings, pad_mask, torch.zeros_like(pad_mask))

    def encode_prefix(
        self, observation: _model.Observation, context: DemoContextBatch | None = None, *, train: bool = False
    ):
        images, image_masks, tokens, token_masks, state = self.policy._preprocess_observation(observation, train=train)  # noqa: SLF001
        return self.embed_prefix(images, image_masks, tokens, token_masks, context=context), state

    def velocity_from_prefix(self, prefix: PrefixEmbeddings, state, noisy_actions, timestep):
        """Joint native two-expert forward; also reusable by later RA objectives."""
        suffix, suffix_mask, suffix_groups, adarms_cond = self.policy.embed_suffix(state, noisy_actions, timestep)
        dtype = self.policy.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        prefix_embeddings, suffix = prefix.embeddings.to(dtype), suffix.to(dtype)
        pad_mask = torch.cat([prefix.pad_mask, suffix_mask], dim=1)
        groups = torch.cat([prefix.attention_groups, suffix_groups], dim=1)
        attention = self.policy._prepare_attention_masks_4d(make_att_2d_masks(pad_mask, groups))  # noqa: SLF001
        positions = torch.cumsum(pad_mask, dim=1) - 1

        def transformer(prefix_embeddings, suffix, attention, positions, adarms_cond):
            (_, output), _ = self.policy.paligemma_with_expert(
                attention_mask=attention,
                position_ids=positions,
                past_key_values=None,
                inputs_embeds=[prefix_embeddings, suffix],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return output

        # No no_grad/detach around the VLM: even frozen LLM weights must propagate
        # gradients back to learned demo actions/role/segment embeddings.
        output = self.policy._apply_checkpoint(  # noqa: SLF001
            transformer, prefix_embeddings, suffix, attention, positions, adarms_cond
        )
        output = output[:, -self.config.action_horizon :].float()
        return self.policy._apply_checkpoint(self.policy.action_out_proj, output)  # noqa: SLF001

    def predict_velocity(
        self, observation, noisy_actions, timestep, context: DemoContextBatch | None = None, *, train: bool = False
    ):
        prefix, state = self.encode_prefix(observation, context, train=train)
        return self.velocity_from_prefix(prefix, state, noisy_actions, timestep)

    def forward(self, observation, actions, noise=None, time=None, *, context: DemoContextBatch | None = None):
        if context is None:
            return self.policy(observation, actions, noise=noise, time=time)
        if noise is None:
            noise = self.policy.sample_noise(actions.shape, actions.device)
        if time is None:
            time = self.policy.sample_time(len(actions), actions.device)
        x_t = time[:, None, None] * noise + (1 - time[:, None, None]) * actions
        velocity = self.predict_velocity(observation, x_t, time, context, train=True)
        return F.mse_loss(noise - actions, velocity, reduction="none")

    @torch.no_grad()
    def build_cache(self, observation, context: DemoContextBatch | None = None) -> PrefixCache:
        if self.training:
            raise ValueError("Build inference caches in eval mode")
        prefix, state = self.encode_prefix(observation, context, train=False)
        attention = self.policy._prepare_attention_masks_4d(make_att_2d_masks(prefix.pad_mask, prefix.attention_groups))  # noqa: SLF001
        self.policy.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        _, cache = self.policy.paligemma_with_expert(
            attention_mask=attention,
            position_ids=torch.cumsum(prefix.pad_mask, dim=1) - 1,
            past_key_values=None,
            inputs_embeds=[prefix.embeddings, None],
            use_cache=True,
        )
        return PrefixCache(state, prefix.pad_mask, cache)

    def velocity_from_cache(self, cache: PrefixCache, noisy_actions, timestep):
        if self.training:
            raise ValueError("Use inference caches in eval mode")
        if noisy_actions.shape != (
            len(cache.state),
            self.config.action_horizon,
            self.config.action_dim,
        ) or timestep.shape != (len(cache.state),):
            raise ValueError("Cached velocity inputs must match batch, horizon, action dim and timestep")
        expected_length = cache.pad_mask.shape[1]
        if cache.key_values.get_seq_length() != expected_length:
            raise ValueError("Prefix KV cache length does not match its mask")
        result = self.policy.denoise_step(cache.state, cache.pad_mask, cache.key_values, noisy_actions, timestep)
        if cache.key_values.get_seq_length() != expected_length:
            raise RuntimeError("Denoising mutated the prefix KV cache; check Transformers patches")
        return result

    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=10, *, context: DemoContextBatch | None = None):
        if isinstance(num_steps, bool) or not isinstance(num_steps, int) or num_steps < 1:
            raise ValueError("num_steps must be a positive integer")
        if context is None:
            return PI0Pytorch.sample_actions(self.policy, device, observation, noise=noise, num_steps=num_steps)
        cache = self.build_cache(observation, context)
        if noise is None:
            noise = self.policy.sample_noise(
                (len(cache.state), self.config.action_horizon, self.config.action_dim), device
            )
        dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
        time = torch.tensor(1.0, dtype=torch.float32, device=device)
        x_t = noise
        while time >= -dt / 2:
            velocity = self.velocity_from_cache(cache, x_t, time.expand(len(cache.state)))
            x_t = x_t + dt * velocity
            time += dt
        return x_t
