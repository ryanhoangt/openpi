"""LIBERO samples with explicit split membership and action padding masks."""

from collections.abc import Iterator, Mapping, Sequence
import dataclasses
import json
import operator
import pathlib
from typing import Literal

import jax
import numpy as np
import torch

from openpi import transforms
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.shared import normalize
from openpi.training import config as _config

Partition = Literal["train", "evaluation"]


@dataclasses.dataclass(frozen=True)
class LiberoSchema:
    """Column aliases and the RA-VLA gripper convention; stored images are preserved."""

    image: str = "image"
    wrist_image: str = "wrist_image"
    state: str = "state"
    actions: str = "actions"
    convert_gripper: bool = False

    @classmethod
    def from_features(cls, features: Mapping) -> "LiberoSchema":
        candidates = (
            cls(),
            cls(
                "observation.images.image",
                "observation.images.wrist_image",
                "observation.state",
                "action",
                convert_gripper=True,
            ),
        )
        matches = [
            schema
            for schema in candidates
            if {schema.image, schema.wrist_image, schema.state, schema.actions} <= features.keys()
        ]
        if len(matches) != 1:
            raise ValueError("Expected exactly one supported OpenPI or RA-VLA LIBERO column schema")
        schema = matches[0]
        if tuple(features[schema.state]["shape"]) != (8,) or tuple(features[schema.actions]["shape"]) != (7,):
            raise ValueError("Expected LIBERO state [8] and actions [7]")
        return schema

    def canonicalize(self, raw: dict) -> dict:
        raw = dict(raw)
        for canonical in ("image", "wrist_image", "state", "actions"):
            column = getattr(self, canonical)
            if column in raw:
                raw[canonical] = raw[column]
        if "actions" in raw:
            raw["actions"] = self.prepare_actions(raw["actions"])
        if f"{self.actions}_is_pad" in raw:
            raw["actions_is_pad"] = raw[f"{self.actions}_is_pad"]
        return raw

    def prepare_actions(self, actions) -> np.ndarray:
        """Map GR00T's gripper [0, 1] to simulator/OpenPI [+1, -1]."""
        actions = np.asarray(actions)
        if self.convert_gripper:
            if np.any((actions[..., -1] < 0) | (actions[..., -1] > 1)):
                raise ValueError("Expected RA-VLA gripper actions in [0, 1]")
            actions = actions.copy()
            actions[..., -1] = 1 - 2 * actions[..., -1]
        return actions


@dataclasses.dataclass(frozen=True)
class EpisodeRef:
    """Episode identity; task IDs are local to a LeRobot dataset."""

    dataset_id: str
    episode_id: int
    task_id: int

    def __post_init__(self):
        if not self.dataset_id:
            raise ValueError("dataset_id must not be empty")
        for value in (self.episode_id, self.task_id):
            if isinstance(value, bool) or operator.index(value) < 0:
                raise ValueError("Episode and task IDs must be nonnegative integers")


@dataclasses.dataclass(frozen=True)
class SampleId:
    episode: EpisodeRef
    frame_id: int

    def __post_init__(self):
        if isinstance(self.frame_id, bool) or operator.index(self.frame_id) < 0:
            raise ValueError("frame_id must be a nonnegative integer")


@dataclasses.dataclass(frozen=True)
class SplitManifest:
    """Explicit episodes for a task-disjoint train/evaluation split."""

    train: tuple[EpisodeRef, ...]
    evaluation: tuple[EpisodeRef, ...] = ()

    def __post_init__(self):
        if not self.train:
            raise ValueError("The train split must contain at least one episode")
        for episodes in (self.train, self.evaluation):
            identities = {(ep.dataset_id, ep.episode_id) for ep in episodes}
            if len(identities) != len(episodes):
                raise ValueError("Duplicate episode in split manifest")
        train_episodes = {(ep.dataset_id, ep.episode_id) for ep in self.train}
        eval_episodes = {(ep.dataset_id, ep.episode_id) for ep in self.evaluation}
        train_tasks = {(ep.dataset_id, ep.task_id) for ep in self.train}
        eval_tasks = {(ep.dataset_id, ep.task_id) for ep in self.evaluation}
        if train_episodes & eval_episodes or train_tasks & eval_tasks:
            raise ValueError("Train and evaluation must have disjoint episodes and tasks")

    def episodes(self, partition: Partition, dataset_id: str) -> tuple[EpisodeRef, ...]:
        if partition not in ("train", "evaluation"):
            raise ValueError(f"Unknown partition: {partition}")
        return tuple(ep for ep in getattr(self, partition) if ep.dataset_id == dataset_id)

    def save(self, path: str | pathlib.Path) -> None:
        path = pathlib.Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(dataclasses.asdict(self), indent=2) + "\n")

    @classmethod
    def load(cls, path: str | pathlib.Path) -> "SplitManifest":
        data = json.loads(pathlib.Path(path).read_text())
        return cls(**{key: tuple(EpisodeRef(**ep) for ep in data[key]) for key in ("train", "evaluation")})


@dataclasses.dataclass(frozen=True)
class LiberoSample:
    observation: _model.Observation
    actions: np.ndarray
    action_mask: np.ndarray
    source: SampleId
    prompt: str


@dataclasses.dataclass(frozen=True)
class LiberoBatch:
    observation: _model.Observation
    actions: torch.Tensor
    action_mask: torch.Tensor
    sources: tuple[SampleId, ...]
    prompts: tuple[str, ...]

    def to(self, device: str | torch.device) -> "LiberoBatch":
        return dataclasses.replace(
            self,
            observation=jax.tree.map(lambda x: x.to(device), self.observation),
            actions=self.actions.to(device),
            action_mask=self.action_mask.to(device),
        )


def collate_samples(samples: Sequence[LiberoSample]) -> LiberoBatch:
    """Collate model tensors without sending source metadata through Observation."""
    if not samples:
        raise ValueError("Cannot collate an empty batch")
    observation = jax.tree.map(lambda *xs: torch.from_numpy(np.stack(xs)), *(sample.observation for sample in samples))
    # Samples follow OpenPI's NumPy HWC convention; SigLIP consumes PyTorch BCHW.
    observation = dataclasses.replace(
        observation, images={key: image.permute(0, 3, 1, 2).contiguous() for key, image in observation.images.items()}
    )
    return LiberoBatch(
        observation=observation,
        actions=torch.from_numpy(np.stack([sample.actions for sample in samples])),
        action_mask=torch.from_numpy(np.stack([sample.action_mask for sample in samples])),
        sources=tuple(sample.source for sample in samples),
        prompts=tuple(sample.prompt for sample in samples),
    )


class LiberoDataset(torch.utils.data.Dataset):
    """Wrap an unfiltered LeRobot dataset using the standard OpenPI transforms.

    The wrapped dataset must expose ``meta`` and ``episode_data_index`` as LeRobot
    does. Selection happens here rather than passing sparse episode IDs to older
    LeRobot versions, whose delta lookup indexes episodes by their original IDs.
    Norm stats are supplied explicitly in data_config; they are never taken from
    LeRobot's aggregate metadata (which could include held-out tasks).
    """

    def __init__(
        self,
        dataset,
        *,
        dataset_id: str,
        data_config: _config.DataConfig,
        model_config: pi0_config.Pi0Config,
        manifest: SplitManifest,
        partition: Partition = "train",
    ):
        if not model_config.pi05 or model_config.action_dim != 32:
            raise ValueError("Expected a pi0.5 model with action_dim=32")
        if model_config.action_horizon < 1:
            raise ValueError("action_horizon must be positive")
        if data_config.norm_stats is not None and not {"state", "actions"} <= data_config.norm_stats.keys():
            raise ValueError("Normalization statistics must include state and actions")
        self.dataset = dataset
        features = getattr(dataset.meta, "features", None)
        self.schema = LiberoSchema.from_features(features) if features is not None else LiberoSchema()
        self.dataset_id = dataset_id
        self.data_config = data_config
        self.model_config = model_config
        self.manifest = manifest
        self.partition = partition
        episodes = manifest.episodes(partition, dataset_id)
        if not episodes:
            raise ValueError(f"No episodes for {dataset_id} in {partition}")
        self._episodes = {ep.episode_id: ep for ep in episodes}
        self._indices = []
        self._episode_frames = {}
        for episode in episodes:
            metadata = dataset.meta.episodes[episode.episode_id]
            if dataset.meta.tasks[episode.task_id] not in metadata["tasks"]:
                raise ValueError(f"Task does not match episode metadata: {episode}")
            start = int(dataset.episode_data_index["from"][episode.episode_id])
            stop = int(dataset.episode_data_index["to"][episode.episode_id])
            self._episode_frames[episode] = range(len(self._indices), len(self._indices) + stop - start)
            self._indices.extend(range(start, stop))
        self._prepare = transforms.compose([*data_config.repack_transforms.inputs, *data_config.data_transforms.inputs])
        self._normalize = transforms.Normalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm)
        self._model_transform = transforms.compose(data_config.model_transforms.inputs)

    @classmethod
    def from_lerobot(
        cls,
        *,
        dataset_id: str,
        data_config: _config.DataConfig,
        model_config: pi0_config.Pi0Config,
        manifest: SplitManifest,
        partition: Partition = "train",
        root: str | pathlib.Path | None = None,
    ) -> "LiberoDataset":
        from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
        from lerobot.common.datasets.lerobot_dataset import LeRobotDatasetMetadata

        meta = LeRobotDatasetMetadata(dataset_id, root=root)
        schema = LiberoSchema.from_features(meta.features)
        dataset = LeRobotDataset(
            dataset_id,
            root=root,
            delta_timestamps={schema.actions: [i / meta.fps for i in range(model_config.action_horizon)]},
            video_backend="pyav",
        )
        return cls(
            dataset,
            dataset_id=dataset_id,
            data_config=data_config,
            model_config=model_config,
            manifest=manifest,
            partition=partition,
        )

    def __len__(self) -> int:
        return len(self._indices)

    @property
    def episodes(self) -> tuple[EpisodeRef, ...]:
        return tuple(self._episode_frames)

    def episode_frames(self, episode: EpisodeRef) -> range:
        """Indices into this selected dataset, not the underlying LeRobot table."""
        return self._episode_frames[episode]

    def episode_actions(self, episode: EpisodeRef) -> np.ndarray:
        """Read raw [time, 7] actions for DTW, without decoding images when possible."""
        frames = self.episode_frames(episode)
        table = getattr(self.dataset, "hf_dataset", None)
        if table is not None:
            indices = self._indices[frames.start : frames.stop]
            values = table.select_columns([self.schema.actions]).select(indices)[self.schema.actions]
        else:
            values = [self._read(index)[0][self.schema.actions][0] for index in frames]
        actions = np.ascontiguousarray(np.stack([np.asarray(value) for value in values]), dtype=np.float64)
        if actions.shape != (len(frames), 7) or not np.isfinite(actions).all():
            raise ValueError(f"Expected finite raw LIBERO actions [time, 7] for {episode}")
        return actions

    def _read(self, index: int) -> tuple[dict, SampleId, str, np.ndarray]:
        raw = self.schema.canonicalize(self.dataset[self._indices[index]])
        episode = self._episodes[int(raw["episode_index"])]
        frame_id, task_id = int(raw["frame_index"]), int(raw["task_index"])
        if task_id != episode.task_id:
            raise ValueError(f"Sample task does not match split manifest: {episode}, frame {frame_id}")
        prompt = self.dataset.meta.tasks[task_id]
        raw["prompt"] = prompt
        actions = np.asarray(raw["actions"])
        if actions.shape != (self.model_config.action_horizon, 7):
            raise ValueError(f"Expected LIBERO actions [horizon, 7], got {actions.shape}")
        if "actions_is_pad" not in raw:
            raise ValueError("Missing actions_is_pad; configure LeRobot delta_timestamps for actions")
        is_pad = np.asarray(raw["actions_is_pad"], dtype=bool)
        if is_pad.shape != (self.model_config.action_horizon,):
            raise ValueError("actions_is_pad must have one entry per action timestep")
        return raw, SampleId(episode, frame_id), prompt, is_pad

    def __getitem__(self, index: int) -> LiberoSample:
        if self.data_config.norm_stats is None:
            raise ValueError("Supply train-only norm stats before reading normalized samples")
        raw, source, prompt, is_pad = self._read(index)
        data = self._model_transform(self._normalize(self._prepare(raw)))
        data["state"] = np.asarray(data["state"], dtype=np.float32)
        data["image_mask"] = {key: np.asarray(value, dtype=bool) for key, value in data["image_mask"].items()}
        actions = np.asarray(data["actions"], dtype=np.float32)
        expected_shape = (self.model_config.action_horizon, self.model_config.action_dim)
        if actions.shape != expected_shape:
            raise ValueError(f"Model transforms must pad actions to {expected_shape}, got {actions.shape}")
        action_mask = np.zeros(expected_shape, dtype=bool)
        action_mask[:, :7] = ~is_pad[:, None]
        return LiberoSample(
            observation=_model.Observation.from_dict(data),
            actions=actions,
            action_mask=action_mask,
            source=source,
            prompt=prompt,
        )

    def compute_norm_stats(self) -> dict[str, normalize.NormStats]:
        """Fit on selected train frames, counting each current action once.

        Future chunk targets overlap across samples. Using only the current action
        avoids overweighting the same frame or LeRobot's repeated terminal action.
        For a multi-dataset manifest, use compute_norm_stats([dataset_a, dataset_b,
        ...]) to fit one shared set of statistics across all train datasets.
        """
        return compute_norm_stats([self])

    def normalization_batches(self, batch_size: int = 4096) -> Iterator[dict[str, np.ndarray]]:
        """Prepare current numeric values once per frame, without reading images.

        The normal repack/data transforms still run, using dummy images that are
        discarded. Normalization and model transforms (resize/tokenize/pad) do not.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        table = getattr(self.dataset, "hf_dataset", None)
        if table is not None:
            table = table.select_columns([self.schema.state, self.schema.actions, "task_index", "episode_index"])
            table = table.with_format("numpy")
        dummy_image = np.zeros((1, 1, 3), dtype=np.uint8)
        for start in range(0, len(self), batch_size):
            prepared = []
            if table is None:
                for index in range(start, min(start + batch_size, len(self))):
                    raw, _, _, is_pad = self._read(index)
                    if is_pad[0]:
                        raise ValueError("The current action cannot be padding")
                    prepared.append(self._prepare(raw))
            else:
                rows = table.select(self._indices[start : start + batch_size])[:]
                for i in range(len(rows[self.schema.state])):
                    episode = self._episodes[int(rows["episode_index"][i])]
                    if int(rows["task_index"][i]) != episode.task_id:
                        raise ValueError(f"Sample task does not match split manifest: {episode}")
                    prepared.append(
                        self._prepare(
                            {
                                "state": rows[self.schema.state][i],
                                "actions": self.schema.prepare_actions(rows[self.schema.actions][i])[None],
                                "image": dummy_image,
                                "wrist_image": dummy_image,
                                "prompt": self.dataset.meta.tasks[episode.task_id],
                            }
                        )
                    )
            batch = {
                "state": np.asarray([row["state"] for row in prepared], dtype=np.float64),
                "actions": np.asarray([row["actions"][0] for row in prepared], dtype=np.float64),
            }
            for key, dim in (("state", 8), ("actions", 7)):
                if batch[key].shape != (len(prepared), dim) or not np.isfinite(batch[key]).all():
                    raise ValueError(f"Expected finite LIBERO {key} [frames, {dim}]")
            yield batch


def compute_norm_stats(datasets: Sequence[LiberoDataset]) -> dict[str, normalize.NormStats]:
    """Fit shared statistics on every train episode named by one manifest."""
    if not datasets:
        raise ValueError("At least one train dataset is required")
    if any(dataset.partition != "train" for dataset in datasets):
        raise ValueError("Normalization statistics may only be fit on the train partition")
    manifest = datasets[0].manifest
    if any(set(dataset.manifest.train) != set(manifest.train) for dataset in datasets):
        raise ValueError("Datasets must share the same train manifest")
    selected = [ep for dataset in datasets for ep in manifest.episodes("train", dataset.dataset_id)]
    if len(selected) != len(set(selected)) or set(selected) != set(manifest.train):
        raise ValueError("Supply every train dataset exactly once to fit statistics for this manifest")
    stats = {key: normalize.RunningStats() for key in ("state", "actions")}
    for dataset in datasets:
        for batch in dataset.normalization_batches():
            for key, running in stats.items():
                running.update(batch[key])
    return {key: value.get_statistics() for key, value in stats.items()}


def save_norm_stats(
    directory: str | pathlib.Path, stats: Mapping[str, normalize.NormStats], manifest: SplitManifest
) -> None:
    """Store OpenPI-compatible norm_stats.json with its train split provenance."""
    normalize.save(directory, dict(stats))
    manifest.save(pathlib.Path(directory) / "split.json")


def load_norm_stats(directory: str | pathlib.Path, *, manifest: SplitManifest) -> dict[str, normalize.NormStats]:
    saved = SplitManifest.load(pathlib.Path(directory) / "split.json")
    if set(saved.train) != set(manifest.train):
        raise ValueError("Normalization statistics were fit on a different train split")
    return normalize.load(directory)
