import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from openpi import transforms
from openpi.models import pi0_config
from openpi.models import tokenizer
from openpi.rag import data
from openpi.shared import normalize
from openpi.training import config


class _Tokenizer:
    def __init__(self, max_len):
        self.max_len = max_len

    def tokenize(self, prompt, state=None):
        assert prompt
        assert state is None
        tokens = np.zeros(self.max_len, dtype=np.int32)
        mask = np.zeros(self.max_len, dtype=bool)
        tokens[:2], mask[:2] = [1, 2], True
        return tokens, mask


class _Episodes:
    """LeRobot-shaped records with sparse selected episodes and terminal padding."""

    def __init__(self, horizon=10):
        self.horizon = horizon
        self.meta = SimpleNamespace(
            tasks={0: "pick up the bowl", 1: "open the drawer"},
            episodes={
                0: {"tasks": ["pick up the bowl"], "length": 3},
                1: {"tasks": ["open the drawer"], "length": 3},
                2: {"tasks": ["pick up the bowl"], "length": 2},
            },
        )
        self.episode_data_index = {"from": torch.tensor([0, 3, 6]), "to": torch.tensor([3, 6, 8])}

    def __getitem__(self, index):
        episode_id = 0 if index < 3 else (1 if index < 6 else 2)
        start = int(self.episode_data_index["from"][episode_id])
        stop = int(self.episode_data_index["to"][episode_id])
        indices = np.arange(index, index + self.horizon)
        values = np.minimum(indices, stop - 1).astype(np.float32)
        if episode_id == 1:
            values += 1e6  # Held-out frames must not enter normalization fitting.
        return {
            "episode_index": torch.tensor(episode_id),
            "frame_index": torch.tensor(index - start),
            "task_index": torch.tensor(int(episode_id == 1)),
            "task": self.meta.tasks[int(episode_id == 1)],
            "image": torch.full((3, 8, 8), index / 255.0),
            "wrist_image": torch.full((3, 8, 8), index / 255.0),
            "state": torch.full((8,), float(values[0])),
            "actions": torch.from_numpy(np.repeat(values[:, None], 7, axis=1)),
            "actions_is_pad": torch.from_numpy(indices >= stop),
        }


@pytest.fixture
def manifest():
    return data.SplitManifest(
        train=(data.EpisodeRef("test/libero", 0, 0), data.EpisodeRef("test/libero", 2, 0)),
        evaluation=(data.EpisodeRef("test/libero", 1, 1),),
    )


@pytest.fixture
def configs(monkeypatch, tmp_path):
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", _Tokenizer)
    model_config = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False, max_token_len=4)
    data_config = config.LeRobotLiberoDataConfig(repo_id="test/libero").create(tmp_path, model_config)
    stats = {
        key: normalize.NormStats(
            mean=np.full(dim, 5.0),
            std=np.full(dim, 2.0),
            q01=np.zeros(dim),
            q99=np.full(dim, 10.0),
        )
        for key, dim in (("state", 8), ("actions", 7))
    }
    return model_config, dataclasses.replace(data_config, norm_stats=stats)


def _dataset(configs, manifest, *, partition="train", raw=None):
    model_config, data_config = configs
    return data.LiberoDataset(
        raw or _Episodes(),
        dataset_id="test/libero",
        data_config=data_config,
        model_config=model_config,
        manifest=manifest,
        partition=partition,
    )


def test_sparse_episode_selection_and_metadata(configs, manifest):
    dataset = _dataset(configs, manifest)
    assert len(dataset) == 5
    assert [dataset[i].source.episode.episode_id for i in range(len(dataset))] == [0, 0, 0, 2, 2]
    sample = dataset[3]
    assert sample.source == data.SampleId(data.EpisodeRef("test/libero", 2, 0), 0)
    assert sample.prompt == "pick up the bowl"
    np.testing.assert_allclose(sample.actions[0, :7], 6.0 / (10.0 + 1e-6) * 2 - 1)


def test_action_chunk_padding_and_normalization_round_trip(configs, manifest):
    dataset = _dataset(configs, manifest)
    sample = dataset[2]  # Last frame: only the current action is valid.
    assert sample.actions.shape == (10, 32)
    assert sample.action_mask.dtype == bool
    assert sample.action_mask.sum() == 7
    assert sample.action_mask[0, :7].all()
    assert not sample.action_mask[1:].any()
    np.testing.assert_array_equal(sample.actions[:, 7:], 0)
    restored = transforms.Unnormalize(configs[1].norm_stats, use_quantiles=True)(
        {"state": sample.observation.state, "actions": sample.actions}
    )
    np.testing.assert_allclose(restored["actions"][:, :7], 2.0, atol=1e-6)
    assert sample.observation.images["base_0_rgb"].shape == (224, 224, 3)
    assert not sample.observation.image_masks["right_wrist_0_rgb"]
    np.testing.assert_array_equal(sample.observation.tokenized_prompt_mask, [True, True, False, False])


def test_collation_keeps_sources_outside_observation(configs, manifest):
    dataset = _dataset(configs, manifest)
    batch = next(iter(torch.utils.data.DataLoader(dataset, batch_size=2, collate_fn=data.collate_samples)))
    assert batch.actions.shape == (2, 10, 32)
    assert batch.observation.images["base_0_rgb"].shape == (2, 3, 224, 224)
    assert batch.observation.state.shape == (2, 32)
    assert batch.observation.tokenized_prompt.dtype == torch.int32
    assert batch.action_mask.dtype == torch.bool
    assert batch.sources == (dataset[0].source, dataset[1].source)
    assert batch.to("cpu").sources == batch.sources
    assert batch.prompts == ("pick up the bowl", "pick up the bowl")


def test_stats_only_use_train_frames_once(configs, manifest):
    model_config, data_config = configs
    unnormalized = _dataset((model_config, dataclasses.replace(data_config, norm_stats=None)), manifest)
    with pytest.raises(ValueError, match="train-only norm stats"):
        _ = unnormalized[0]
    stats = unnormalized.compute_norm_stats()
    # Each selected current action is counted once, not all overlapping chunks.
    for key in ("state", "actions"):
        np.testing.assert_allclose(stats[key].mean, np.mean([0, 1, 2, 6, 7]))
        assert np.max(stats[key].q99) <= 7
    with pytest.raises(ValueError, match="train partition"):
        _dataset(configs, manifest, partition="evaluation").compute_norm_stats()


def test_shared_normalization_requires_every_train_dataset_once(configs):
    manifest = data.SplitManifest(train=(data.EpisodeRef("first/libero", 0, 0), data.EpisodeRef("second/libero", 2, 0)))
    datasets = [
        data.LiberoDataset(
            _Episodes(),
            dataset_id=dataset_id,
            data_config=configs[1],
            model_config=configs[0],
            manifest=manifest,
        )
        for dataset_id in ("first/libero", "second/libero")
    ]
    with pytest.raises(ValueError, match="every train dataset exactly once"):
        datasets[0].compute_norm_stats()
    with pytest.raises(ValueError, match="every train dataset exactly once"):
        data.compute_norm_stats([*datasets, datasets[0]])
    stats = data.compute_norm_stats(datasets)
    np.testing.assert_allclose(stats["actions"].mean, np.mean([0, 1, 2, 6, 7]))


def test_manifest_and_stats_provenance_round_trip(configs, manifest, tmp_path):
    manifest.save(tmp_path / "manifest.json")
    assert data.SplitManifest.load(tmp_path / "manifest.json") == manifest
    data.save_norm_stats(tmp_path, configs[1].norm_stats, manifest)
    restored = data.load_norm_stats(tmp_path, manifest=manifest)
    np.testing.assert_array_equal(restored["actions"].q99, configs[1].norm_stats["actions"].q99)
    other = dataclasses.replace(manifest, train=(manifest.train[0],))
    with pytest.raises(ValueError, match="different train split"):
        data.load_norm_stats(tmp_path, manifest=other)


@pytest.mark.parametrize(("episode_id", "task_id"), [(0, 1), (1, 0)])
def test_manifest_rejects_episode_or_task_leakage(episode_id, task_id):
    with pytest.raises(ValueError, match="disjoint"):
        data.SplitManifest(
            train=(data.EpisodeRef("test/libero", 0, 0),),
            evaluation=(data.EpisodeRef("test/libero", episode_id, task_id),),
        )


def test_manifest_namespaces_task_ids_by_dataset():
    manifest = data.SplitManifest(
        train=(data.EpisodeRef("train/libero", 0, 0),),
        evaluation=(data.EpisodeRef("heldout/libero", 0, 0),),
    )
    assert manifest.episodes("evaluation", "heldout/libero") == manifest.evaluation


def test_manifest_rejects_duplicate_episode():
    episode = data.EpisodeRef("test/libero", 0, 0)
    with pytest.raises(ValueError, match="Duplicate"):
        data.SplitManifest(train=(episode, episode))


def test_missing_padding_mask_is_not_silently_accepted(configs, manifest):
    class MissingPadding(_Episodes):
        def __getitem__(self, index):
            raw = super().__getitem__(index)
            raw.pop("actions_is_pad")
            return raw

    with pytest.raises(ValueError, match="Missing actions_is_pad"):
        _ = _dataset(configs, manifest, raw=MissingPadding())[0]


def test_sample_task_must_match_manifest(configs, manifest):
    class WrongTask(_Episodes):
        def __getitem__(self, index):
            return {**super().__getitem__(index), "task_index": torch.tensor(1)}

    with pytest.raises(ValueError, match="Sample task"):
        _ = _dataset(configs, manifest, raw=WrongTask())[0]


def test_real_lerobot_episode_boundaries(configs, tmp_path):
    """Exercise actual LeRobot delta lookup, including a noncontiguous selection."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path / "lerobot"
    raw = LeRobotDataset.create(
        repo_id="test/libero",
        fps=10,
        root=root,
        robot_type="panda",
        use_videos=False,
        features={
            "image": {"dtype": "image", "shape": (8, 8, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": (8, 8, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
    )
    for episode in range(3):
        for frame in range(3):
            raw.add_frame(
                {
                    "image": np.full((8, 8, 3), episode * 10 + frame, dtype=np.uint8),
                    "wrist_image": np.zeros((8, 8, 3), dtype=np.uint8),
                    "state": np.full(8, frame, dtype=np.float32),
                    "actions": np.full(7, episode * 10 + frame, dtype=np.float32),
                    "task": "pick up the bowl" if episode != 1 else "open the drawer",
                }
            )
        raw.save_episode()
    manifest = data.SplitManifest(
        train=(data.EpisodeRef("test/libero", 2, 0),),
        evaluation=(data.EpisodeRef("test/libero", 1, 1),),
    )
    dataset = data.LiberoDataset.from_lerobot(
        dataset_id="test/libero",
        root=root,
        model_config=configs[0],
        data_config=configs[1],
        manifest=manifest,
    )
    assert len(dataset) == 3
    sample = dataset[2]
    assert sample.source == data.SampleId(manifest.train[0], 2)
    assert sample.action_mask.sum() == 7
    restored = transforms.Unnormalize(configs[1].norm_stats, use_quantiles=True)(
        {"state": sample.observation.state, "actions": sample.actions}
    )
    np.testing.assert_allclose(restored["actions"][:, :7], 22, atol=1e-5)
