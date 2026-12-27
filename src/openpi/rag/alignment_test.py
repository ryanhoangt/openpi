import dataclasses
import random

import numpy as np
import pytest

from openpi.rag.alignment import AlignedFramesBatchSampler
from openpi.rag.alignment import aligned_frame_pairs
from openpi.rag.data import EpisodeRef
from openpi.rag.data import LiberoDataset
from openpi.rag.data import SplitManifest

pytest.importorskip("dtaidistance", reason="Install the rag dependency group to test DTW sampling")


def test_dtw_matches_time_stretched_behavior():
    first = np.array([[0], [1], [2], [3]], dtype=float)
    second = np.array([[0], [0], [1], [2], [2], [3]], dtype=float)
    pairs = aligned_frame_pairs(first, second, num_frames=4, rng=random.Random(0))
    np.testing.assert_array_equal(pairs[:, 0], np.arange(4))
    np.testing.assert_array_equal(first[pairs[:, 0]], second[pairs[:, 1]])
    assert np.all(np.diff(pairs[:, 1]) >= 0)


def test_dtw_sampling_is_seeded_and_unique():
    actions = np.arange(40).reshape(20, 2)
    first = aligned_frame_pairs(actions, actions, num_frames=5, rng=random.Random(42))
    second = aligned_frame_pairs(actions, actions, num_frames=5, rng=random.Random(42))
    np.testing.assert_array_equal(first, second)
    assert len(set(first[:, 0])) == 5
    assert np.all(np.diff(first[:, 0]) > 0)


@pytest.mark.parametrize("bad", [np.empty((0, 7)), np.ones(7), np.full((2, 7), np.nan)])
def test_dtw_rejects_invalid_trajectories(bad):
    with pytest.raises(ValueError, match="nonempty finite"):
        aligned_frame_pairs(bad, np.ones((2, 7)), num_frames=1, rng=random.Random(0))


def test_dtw_rejects_too_many_frames():
    with pytest.raises(ValueError, match="unique anchors"):
        aligned_frame_pairs(np.ones((2, 7)), np.ones((3, 7)), num_frames=3, rng=random.Random(0))


def test_sampler_two_halves_match_behavior_and_exclude_heldout(rag_data):
    sampler = AlignedFramesBatchSampler([rag_data.dataset], num_trajs=2, num_frames=2, num_iterations=3, seed=42)
    batches = list(sampler)
    assert len(batches) == 3
    assert batches == list(sampler)
    for indices in batches:
        assert len(indices) == 8
        sources = [sampler.dataset[index].source for index in indices]
        for first, second in zip(sources[:4], sources[4:], strict=True):
            assert first.episode.task_id == second.episode.task_id
            assert first.episode.episode_id != second.episode.episode_id
            assert first.episode.task_id != 2
            actions_a = rag_data.dataset.episode_actions(first.episode)[first.frame_id]
            actions_b = rag_data.dataset.episode_actions(second.episode)[second.frame_id]
            np.testing.assert_array_equal(actions_a, actions_b)


def test_episode_actions_do_not_decode_images(rag_data, monkeypatch):
    def fail(*args):
        pytest.fail("Raw action-only lookup should not call LeRobotDataset.__getitem__")

    monkeypatch.setattr(type(rag_data.dataset.dataset), "__getitem__", fail)
    actions = rag_data.dataset.episode_actions(rag_data.manifest.train[3])
    np.testing.assert_array_equal(actions[:, 0], [10, 10, 11, 12, 12, 13])


@pytest.mark.parametrize(
    ("num_trajs", "num_frames", "message"),
    [(3, 2, "only 2 train tasks"), (1, 7, "shorter"), (1, 1, "two positive pairs")],
)
def test_sampler_rejects_invalid_counts(rag_data, num_trajs, num_frames, message):
    with pytest.raises(ValueError, match=message):
        AlignedFramesBatchSampler([rag_data.dataset], num_trajs=num_trajs, num_frames=num_frames, num_iterations=1)


def test_sampler_requires_different_demonstrations(rag_data):
    manifest = dataclasses.replace(rag_data.manifest, train=(rag_data.manifest.train[0],))
    dataset = LiberoDataset(
        rag_data.dataset.dataset,
        dataset_id="test/rag-libero",
        data_config=rag_data.data_config,
        model_config=rag_data.model_config,
        manifest=manifest,
    )
    with pytest.raises(ValueError, match="two different"):
        AlignedFramesBatchSampler([dataset], num_trajs=1, num_frames=2, num_iterations=1)


def test_sampler_offsets_across_datasets(rag_data):
    manifest = SplitManifest(
        train=(
            EpisodeRef("first/libero", 0, 0),
            EpisodeRef("first/libero", 1, 0),
            EpisodeRef("second/libero", 2, 1),
            EpisodeRef("second/libero", 3, 1),
        )
    )
    datasets = [
        LiberoDataset(
            rag_data.dataset.dataset,
            dataset_id=dataset_id,
            data_config=rag_data.data_config,
            model_config=rag_data.model_config,
            manifest=manifest,
        )
        for dataset_id in ("first/libero", "second/libero")
    ]
    sampler = AlignedFramesBatchSampler(datasets, num_trajs=2, num_frames=2, num_iterations=1)
    sources = [sampler.dataset[index].source for index in next(iter(sampler))]
    for first, second in zip(sources[:4], sources[4:], strict=True):
        assert first.episode.dataset_id == second.episode.dataset_id
        assert first.episode.episode_id != second.episode.episode_id
    assert {source.episode.dataset_id for source in sources} == {"first/libero", "second/libero"}
