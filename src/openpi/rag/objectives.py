"""Retrieved-action flow source and context-adherence objective for pi0.5."""

from collections.abc import Sequence
import dataclasses
import math
import random
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F  # noqa: N812

from openpi.rag.memory import DemoContextBatch

if TYPE_CHECKING:
    from openpi.rag.ravla import RAPi05


@dataclasses.dataclass(frozen=True)
class RAObjectiveConfig:
    """Independent RA components, saved with checkpoints for matching inference.

    Set retrieved_initialization=False for Gaussian flow with retrieved prefix
    conditioning and adherence still enabled. This does not remove demo actions
    from the conditioning prefix.
    """

    prefix_conditioning: bool = True
    retrieved_initialization: bool = True
    adherence: bool = True
    margin: float = 0.01
    adherence_weight: float = 0.1

    def __post_init__(self):
        if not all(math.isfinite(value) and value >= 0 for value in (self.margin, self.adherence_weight)):
            raise ValueError("margin and adherence_weight must be finite and nonnegative")
        if self.adherence and self.adherence_weight > 0 and not self.prefix_conditioning:
            raise ValueError("Adherence requires prefix conditioning; disable adherence for the prior-only ablation")


@dataclasses.dataclass(frozen=True)
class FlowSource:
    actions: torch.Tensor
    retrieved_mask: torch.Tensor


@dataclasses.dataclass(frozen=True)
class NegativeContext:
    context: DemoContextBatch
    indices: torch.Tensor


@dataclasses.dataclass(frozen=True)
class RALossOutput:
    loss: torch.Tensor
    mse_loss: torch.Tensor
    margin_loss: torch.Tensor
    relevant_mse: torch.Tensor
    irrelevant_mse: torch.Tensor | None
    source: torch.Tensor
    noisy_actions: torch.Tensor
    target_velocity: torch.Tensor
    timestep: torch.Tensor
    source_retrieved_mask: torch.Tensor
    negative_indices: torch.Tensor | None

    def metrics(self) -> dict[str, float]:
        values = {"loss": self.loss, "mse_loss": self.mse_loss, "margin_loss": self.margin_loss}
        if self.irrelevant_mse is not None:
            values["irrelevant_mse"] = self.irrelevant_mse.mean()
        return {key: float(value.detach()) for key, value in values.items()}


def _validate_action_mask(mask: torch.Tensor, shape) -> None:
    if mask.shape != shape or mask.dtype != torch.bool or not len(mask) or not mask.flatten(1).any(dim=1).all():
        raise ValueError("Each example needs a boolean action mask with at least one valid target")


def masked_mse_per_example(prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    if (
        prediction.ndim != 3
        or prediction.shape != target.shape
        or prediction.device != target.device
        or mask.device != prediction.device
    ):
        raise ValueError("Expected matching prediction/target [batch, horizon, action_dim] and device")
    _validate_action_mask(mask, prediction.shape)
    if not torch.isfinite(prediction.masked_select(mask)).all() or not torch.isfinite(target.masked_select(mask)).all():
        raise ValueError("Valid prediction/target values must be finite")
    # Mask before squaring: zero * NaN would otherwise contaminate loss/gradients.
    delta = prediction.masked_fill(~mask, 0).float() - target.masked_fill(~mask, 0).float()
    return delta.square().sum(dim=(1, 2)) / mask.sum(dim=(1, 2))


@torch.no_grad()
def retrieved_action_source(
    context: DemoContextBatch, fallback_noise: torch.Tensor, *, target_mask: torch.Tensor | None = None
) -> FlowSource:
    actions, mask = context.actions, context.action_mask
    if actions.ndim != 4 or actions.shape[1] < 1 or mask.shape != actions.shape or mask.dtype != torch.bool:
        raise ValueError("Expected demo actions/masks [batch, demos, horizon, action_dim]")
    if (
        fallback_noise.shape != (actions.shape[0], *actions.shape[2:])
        or fallback_noise.device != actions.device
        or mask.device != actions.device
    ):
        raise ValueError("Fallback noise must match demo batch, horizon, action dimensions and device")
    if not torch.isfinite(fallback_noise).all() or not torch.isfinite(actions.masked_select(mask)).all():
        raise ValueError("Source actions/noise must be finite at valid positions")
    if not mask.flatten(1).any(dim=1).all():
        raise ValueError("Retrieved initialization requires at least one valid demo action per example")
    if target_mask is None:
        # Infer physical action dimensions from the demos, without query futures.
        target_mask = mask.any(dim=(1, 2))[:, None, :].expand_as(fallback_noise)
    if target_mask.device != actions.device:
        raise ValueError("Target mask must be on the source device")
    _validate_action_mask(target_mask, fallback_noise.shape)
    counts = mask.sum(dim=1)
    values = actions.masked_fill(~mask, 0).float().sum(dim=1) / counts.clamp_min(1)
    coverage = (counts > 0) & target_mask
    source = torch.where(coverage, values, fallback_noise.float()).masked_fill(~target_mask, 0)
    return FlowSource(source, coverage)


def context_tasks(context: DemoContextBatch) -> tuple[tuple[str, int], ...]:
    if (
        context.actions.ndim != 4
        or context.prefix_embeddings.ndim != 4
        or context.token_mask.ndim != 3
        or context.token_mask.shape != context.prefix_embeddings.shape[:3]
        or context.token_mask.shape[:2] != context.actions.shape[:2]
        or context.token_mask.dtype != torch.bool
        or context.action_mask.dtype != torch.bool
        or context.token_mask.device != context.action_mask.device
        or context.action_mask.shape != context.actions.shape
    ):
        raise ValueError("Expected batched demo actions and token/action masks")
    batch_size, num_demos = context.actions.shape[:2]
    if len(context.references) != batch_size or any(len(row) != num_demos for row in context.references):
        raise ValueError("Adherence needs source references for every demo in each context")
    tasks = []
    active = context.token_mask.any(dim=-1) | context.action_mask.any(dim=(2, 3))
    for references, present in zip(context.references, active.tolist(), strict=True):
        identities = {
            (ref.source.episode.dataset_id, ref.source.episode.task_id)
            for ref, valid in zip(references, present, strict=True)
            if valid
        }
        if len(identities) != 1:
            raise ValueError("Every retrieved context must belong to one dataset-local task")
        tasks.append(next(iter(identities)))
    return tuple(tasks)


def _context_signatures(context: DemoContextBatch):
    context_tasks(context)
    active = context.token_mask.any(dim=-1) | context.action_mask.any(dim=(2, 3))
    return [
        frozenset(ref.source for ref, valid in zip(row, present, strict=True) if valid)
        for row, present in zip(context.references, active.tolist(), strict=True)
    ]


def select_context_rows(context: DemoContextBatch, indices: Sequence[int]) -> DemoContextBatch:
    if not indices or any(index < 0 or index >= len(context.actions) for index in indices):
        raise ValueError("Expected nonempty valid context row indices")
    tensors = {
        field.name: getattr(context, field.name).index_select(
            0, torch.tensor(indices, dtype=torch.long, device=getattr(context, field.name).device)
        )
        for field in dataclasses.fields(context)
        if field.name != "references"
    }
    return DemoContextBatch(**tensors, references=tuple(context.references[index] for index in indices))


def sample_negative_context(
    context: DemoContextBatch, *, pool: DemoContextBatch | None = None, rng: random.Random | None = None
) -> NegativeContext:
    """Choose a different complete context, preferring another task; never self-pair."""
    pool = context if pool is None else pool
    tasks, pool_tasks = context_tasks(context), context_tasks(pool)
    signatures, pool_signatures = _context_signatures(context), _context_signatures(pool)
    rng = random if rng is None else rng
    indices = []
    for task, signature in zip(tasks, signatures, strict=True):
        candidates = [index for index, candidate in enumerate(pool_signatures) if candidate != signature]
        preferred = [index for index in candidates if pool_tasks[index] != task]
        if not candidates:
            raise ValueError(
                "No distinct negative context; provide an external negative pool/context for singleton or duplicate batches"
            )
        indices.append(rng.choice(preferred or candidates))
    return NegativeContext(select_context_rows(pool, indices), torch.tensor(indices, dtype=torch.long))


def _validate_negative(context: DemoContextBatch, negative: DemoContextBatch) -> None:
    if len(context.actions) != len(negative.actions):
        raise ValueError("Provide one negative context per query")
    positive_ids, negative_ids = _context_signatures(context), _context_signatures(negative)
    if any(first == second for first, second in zip(positive_ids, negative_ids, strict=True)):
        raise ValueError("Relevant and irrelevant demo contexts must be distinct")


def compute_ra_loss(
    model: "RAPi05",
    observation,
    actions: torch.Tensor,
    action_mask: torch.Tensor,
    context: DemoContextBatch | None,
    *,
    config: RAObjectiveConfig | None = None,
    negative_context: DemoContextBatch | None = None,
    negative_pool: DemoContextBatch | None = None,
    noise: torch.Tensor | None = None,
    time: torch.Tensor | None = None,
    rng: random.Random | None = None,
    train: bool = True,
) -> RALossOutput:
    """Relevant/irrelevant forwards share one current prefix, x_t, time and target.

    Uses pi0.5's time convention: x_t=t*b+(1-t)*a, target=b-a, inference 1→0.
    The base MSE is a mean of per-example valid-position MSEs. This differs from
    weighting examples by their number of unpadded timesteps.
    """
    cfg = config or RAObjectiveConfig()
    if (
        actions.ndim != 3
        or actions.shape[1:] != (model.config.action_horizon, model.config.action_dim)
        or action_mask.device != actions.device
    ):
        raise ValueError("Actions/mask must match the policy horizon, dimensions and device")
    _validate_action_mask(action_mask, actions.shape)
    if not torch.isfinite(actions.masked_select(action_mask)).all():
        raise ValueError("Valid target actions must be finite")
    if (cfg.prefix_conditioning or cfg.retrieved_initialization) and context is None:
        raise ValueError("The selected RA objective requires a relevant demo context")
    enabled_adherence = cfg.adherence and cfg.adherence_weight > 0
    negative_indices = None
    if enabled_adherence:
        if negative_context is not None and negative_pool is not None:
            raise ValueError("Supply negative_context or negative_pool, not both")
        if negative_context is None:
            sampled = sample_negative_context(context, pool=negative_pool, rng=rng)
            negative_context, negative_indices = sampled.context, sampled.indices
        _validate_negative(context, negative_context)
    # Augment/encode current observations once for both branches, before drawing
    # source/time as the native training forward does.
    current_prefix, state = model.encode_prefix(observation, train=train)
    if noise is None:
        noise = model.policy.sample_noise(actions.shape, actions.device)
    if noise.shape != actions.shape or noise.device != actions.device or not torch.isfinite(noise).all():
        raise ValueError("Noise must be finite and match action shape/device")
    if time is None:
        time = model.policy.sample_time(len(actions), actions.device)
    if (
        time.shape != (len(actions),)
        or time.device != actions.device
        or not torch.isfinite(time).all()
        or ((time < 0) | (time > 1)).any()
    ):
        raise ValueError("Timesteps must be finite [batch] values in [0, 1] on the action device")
    if cfg.retrieved_initialization:
        prior = retrieved_action_source(context, noise, target_mask=action_mask)
    else:
        prior = FlowSource(noise.float(), torch.zeros_like(action_mask))
    clean_actions = actions.masked_fill(~action_mask, 0).float()
    x_t = time[:, None, None] * prior.actions + (1 - time[:, None, None]) * clean_actions
    target = prior.actions - clean_actions
    relevant_prefix = model.condition_prefix(current_prefix, context if cfg.prefix_conditioning else None)
    relevant_prediction = model.velocity_from_prefix(relevant_prefix, state, x_t, time)
    relevant_mse = masked_mse_per_example(relevant_prediction, target, action_mask)
    irrelevant_mse = None
    margin_loss = relevant_mse.new_zeros(())
    if enabled_adherence:
        irrelevant_prefix = model.condition_prefix(current_prefix, negative_context)
        irrelevant_prediction = model.velocity_from_prefix(irrelevant_prefix, state, x_t, time)
        irrelevant_mse = masked_mse_per_example(irrelevant_prediction, target, action_mask)
        margin_loss = F.relu(cfg.margin + relevant_mse - irrelevant_mse).mean()
    mse_loss = relevant_mse.mean()
    return RALossOutput(
        mse_loss + cfg.adherence_weight * margin_loss,
        mse_loss,
        margin_loss,
        relevant_mse,
        irrelevant_mse,
        prior.actions,
        x_t,
        target,
        time,
        prior.retrieved_mask,
        negative_indices,
    )


@torch.no_grad()
def sample_ra_actions(
    model: "RAPi05",
    device,
    observation,
    context: DemoContextBatch | None,
    *,
    config: RAObjectiveConfig | None = None,
    noise: torch.Tensor | None = None,
    num_steps: int = 10,
    action_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    cfg = config or RAObjectiveConfig()
    if (cfg.prefix_conditioning or cfg.retrieved_initialization) and context is None:
        raise ValueError("The selected RA sampler requires a relevant demo context")
    source = noise
    if cfg.retrieved_initialization:
        if source is None:
            source = model.policy.sample_noise(
                (len(observation.state), model.config.action_horizon, model.config.action_dim), device
            )
        source = retrieved_action_source(context, source, target_mask=action_mask).actions
    return model.sample_actions(
        device, observation, noise=source, num_steps=num_steps, context=context if cfg.prefix_conditioning else None
    )
