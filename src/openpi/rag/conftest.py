import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
from torch import nn

from openpi.models import pi0_config
from openpi.models import tokenizer
from openpi.rag import data
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.training import config


@pytest.fixture(scope="session")
def rag_lerobot_root(tmp_path_factory):
    """Two train tasks with two demonstrations each, plus an excluded task."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path_factory.mktemp("rag_retriever") / "libero"
    dataset = LeRobotDataset.create(
        repo_id="test/rag-libero",
        root=root,
        fps=10,
        robot_type="panda",
        use_videos=False,
        features={
            "image": {"dtype": "image", "shape": (8, 8, 3), "names": ["height", "width", "channel"]},
            "wrist_image": {"dtype": "image", "shape": (8, 8, 3), "names": ["height", "width", "channel"]},
            "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
            "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]},
        },
    )
    trajectories = ([0, 1, 2, 3], [0, 0, 1, 2, 2, 3], [10, 11, 12, 13], [10, 10, 11, 12, 12, 13], [1e6] * 4)
    tasks = ("pick up the bowl", "pick up the bowl", "open the drawer", "open the drawer", "turn on the stove")
    for episode, (actions, task) in enumerate(zip(trajectories, tasks, strict=True)):
        for frame, value in enumerate(actions):
            dataset.add_frame(
                {
                    "image": np.full((8, 8, 3), episode * 20 + frame * 5, dtype=np.uint8),
                    "wrist_image": np.full((8, 8, 3), frame * 5, dtype=np.uint8),
                    "state": np.full(8, value, dtype=np.float32),
                    "actions": np.full(7, value, dtype=np.float32),
                    "task": task,
                }
            )
        dataset.save_episode()
    return root


class _Tokenizer:
    def __init__(self, max_len):
        self.max_len = max_len

    def tokenize(self, prompt, state=None):
        assert state is None
        tokens = np.zeros(self.max_len, dtype=np.int32)
        mask = np.zeros(self.max_len, dtype=bool)
        tokens[:2] = [1, 2 if "bowl" in prompt else 3]
        mask[:2] = True
        return tokens, mask


@pytest.fixture
def rag_data(rag_lerobot_root, monkeypatch, tmp_path):
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", _Tokenizer)
    model_config = pi0_config.Pi0Config(pi05=True, action_horizon=10, discrete_state_input=False, max_token_len=4)
    manifest = data.SplitManifest(
        train=tuple(data.EpisodeRef("test/rag-libero", episode, episode // 2) for episode in range(4)),
        evaluation=(data.EpisodeRef("test/rag-libero", 4, 2),),
    )
    data_config = config.LeRobotLiberoDataConfig(repo_id="test/rag-libero").create(tmp_path, model_config)
    raw_view = data.LiberoDataset.from_lerobot(
        dataset_id="test/rag-libero",
        root=rag_lerobot_root,
        data_config=dataclasses.replace(data_config, norm_stats=None),
        model_config=model_config,
        manifest=manifest,
    )
    stats = raw_view.compute_norm_stats()
    data_config = dataclasses.replace(data_config, norm_stats=stats)
    dataset = data.LiberoDataset(
        raw_view.dataset,
        dataset_id="test/rag-libero",
        data_config=data_config,
        model_config=model_config,
        manifest=manifest,
    )
    manifest_path = tmp_path / "split.json"
    norm_path = tmp_path / "normalization"
    manifest.save(manifest_path)
    data.save_norm_stats(norm_path, stats, manifest)
    return SimpleNamespace(
        dataset=dataset,
        manifest=manifest,
        data_config=data_config,
        model_config=model_config,
        root=rag_lerobot_root,
        manifest_path=manifest_path,
        norm_path=norm_path,
    )


class _Vision(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d((2, 2))
        self.linear = nn.Linear(3, 8)

    def forward(self, pixels):
        return SimpleNamespace(last_hidden_state=self.linear(self.pool(pixels).flatten(2).transpose(1, 2)))


@pytest.fixture
def frozen_snapshot():
    return FrozenPi05Encoder(_Vision(), nn.Linear(8, 8), nn.Embedding(16, 8), snapshot_id="tiny-base-fixture")
