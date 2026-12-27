"""Action-DTW positives and the two-half batch layout used by RA-VLA."""

from collections.abc import Iterator, Sequence
import dataclasses
import random

import numpy as np
from torch.utils.data import ConcatDataset
from torch.utils.data import Sampler

from openpi.rag.data import EpisodeRef
from openpi.rag.data import LiberoDataset


def aligned_frame_pairs(first: np.ndarray, second: np.ndarray, *, num_frames: int, rng: random.Random) -> np.ndarray:
    """Sample ordered DTW pairs, retaining the first match for each anchor frame.

    This follows the original RA-VLA sampler: raw action trajectories are aligned,
    duplicate first-frame indices are removed, then a subset is sampled in order.
    Only training demonstrations are used; query actions are not needed at test time.
    """
    from dtaidistance import dtw
    from dtaidistance import dtw_ndim

    first = np.ascontiguousarray(first, dtype=np.float64)
    second = np.ascontiguousarray(second, dtype=np.float64)
    if (
        first.ndim != 2
        or second.ndim != 2
        or not len(first)
        or not len(second)
        or first.shape[1] != second.shape[1]
        or first.shape[1] == 0
        or not np.isfinite(first).all()
        or not np.isfinite(second).all()
    ):
        raise ValueError("DTW requires nonempty finite [time, action_dim] trajectories with matching dimensions")
    if num_frames < 1:
        raise ValueError("num_frames must be positive")
    # dtaidistance treats [T, 1] as scalar data; its C path expects [T] then.
    if first.shape[1] == 1:
        path = dtw.warping_path(first[:, 0], second[:, 0], use_c=True)
    else:
        path = dtw_ndim.warping_path(first, second, use_c=True)
    unique = []
    seen = set()
    for anchor, positive in path:
        if anchor not in seen:
            unique.append((anchor, positive))
            seen.add(anchor)
    if num_frames > len(unique):
        raise ValueError(f"Requested {num_frames} frames but the DTW path has only {len(unique)} unique anchors")
    selected = sorted(rng.sample(range(len(unique)), num_frames))
    return np.asarray([unique[index] for index in selected], dtype=np.int64)


@dataclasses.dataclass(frozen=True)
class _Trajectory:
    episode: EpisodeRef
    offset: int
    frames: range
    actions: np.ndarray


class AlignedFramesBatchSampler(Sampler[list[int]]):
    """Yield [all anchors, all positives] indexing a concatenated train dataset.

    As in RA-VLA, ``num_trajs`` is the number of distinct tasks sampled per batch;
    two different demonstrations of each task supply ``num_frames`` positive pairs.
    The batch contains 2 * num_trajs * num_frames observations.
    """

    def __init__(
        self,
        datasets: Sequence[LiberoDataset],
        *,
        num_trajs: int,
        num_frames: int,
        num_iterations: int,
        seed: int = 0,
    ):
        if not datasets or any(dataset.partition != "train" for dataset in datasets):
            raise ValueError("Supply nonempty train datasets for retriever sampling")
        if min(num_trajs, num_frames, num_iterations) < 1 or num_trajs * num_frames < 2:
            raise ValueError("Need positive sampling counts and at least two positive pairs per batch")
        if len({dataset.dataset_id for dataset in datasets}) != len(datasets):
            raise ValueError("Supply each dataset ID once")
        manifest = datasets[0].manifest
        if any(set(dataset.manifest.train) != set(manifest.train) for dataset in datasets):
            raise ValueError("Datasets must share one train manifest")
        if {episode for dataset in datasets for episode in dataset.episodes} != set(manifest.train):
            raise ValueError("Supply every train dataset named in the manifest")
        self.dataset = ConcatDataset(datasets)
        self.num_trajs = num_trajs
        self.num_frames = num_frames
        self.num_iterations = num_iterations
        self.seed = seed
        groups: dict[tuple[str, int], list[_Trajectory]] = {}
        offset = 0
        for dataset in datasets:
            for episode in dataset.episodes:
                frames = dataset.episode_frames(episode)
                if len(frames) < num_frames:
                    raise ValueError(f"Episode {episode} is shorter than num_frames={num_frames}")
                groups.setdefault((episode.dataset_id, episode.task_id), []).append(
                    _Trajectory(episode, offset, frames, dataset.episode_actions(episode))
                )
            offset += len(dataset)
        if num_trajs > len(groups):
            raise ValueError(f"Requested {num_trajs} tasks per batch but only {len(groups)} train tasks exist")
        for task, trajectories in groups.items():
            if len(trajectories) < 2:
                raise ValueError(f"Task {task} needs at least two different training demonstrations")
        self._groups = tuple(groups[key] for key in sorted(groups))

    def __len__(self) -> int:
        return self.num_iterations

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed)
        for _ in range(self.num_iterations):
            anchors, positives = [], []
            for group in rng.sample(self._groups, self.num_trajs):
                first, second = rng.sample(group, 2)
                pairs = aligned_frame_pairs(first.actions, second.actions, num_frames=self.num_frames, rng=rng)
                anchors.extend(first.offset + first.frames.start + int(frame) for frame in pairs[:, 0])
                positives.extend(second.offset + second.frames.start + int(frame) for frame in pairs[:, 1])
            yield anchors + positives
