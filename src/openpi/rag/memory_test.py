import dataclasses
import json

import numpy as np
import pytest
import safetensors.torch
import torch

from openpi.rag.data import EpisodeRef
from openpi.rag.data import LiberoDataset
from openpi.rag.data import collate_samples
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import MemoryIdentity
from openpi.rag.memory import SupportManifest
from openpi.rag.memory import file_sha256
from openpi.rag.memory import json_sha256
from openpi.rag.memory import select_support
from openpi.rag.memory import validate_support
from openpi.rag.memory_building import build_memory
from openpi.rag.retriever import ActionAwareRetriever
from openpi.rag.retriever import RetrieverConfig


@pytest.fixture
def built_memory(rag_data, frozen_snapshot, tmp_path):
    torch.manual_seed(0)
    retriever = ActionAwareRetriever(
        RetrieverConfig(
            input_dim=8, hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32, dropout=0
        )
    )
    retriever.save_pretrained(tmp_path / "retriever")
    identity = MemoryIdentity(
        snapshot_id=frozen_snapshot.snapshot_id,
        base_weights_sha256=json_sha256("fixture"),
        retriever_weights_sha256=file_sha256(tmp_path / "retriever/model.safetensors"),
        retriever_config_sha256=file_sha256(tmp_path / "retriever/config.json"),
        norm_stats_sha256=file_sha256(rag_data.norm_path / "norm_stats.json"),
        split_sha256=file_sha256(rag_data.manifest_path),
        model_config_sha256=json_sha256(dataclasses.asdict(rag_data.model_config)),
        preprocessing_sha256=json_sha256(
            {
                "preprocessing": {"image_resolution": [224, 224], "random_augmentation": False},
                "use_quantile_norm": True,
                "video_backend": "pyav",
            }
        ),
        action_horizon=10,
        action_dim=32,
        prefix_dim=8,
        key_dim=16,
    )
    support = select_support([rag_data.dataset], num_trajs_per_task=2, frame_stride=1, seed=7)
    return build_memory(
        [rag_data.dataset],
        frozen_snapshot,
        retriever,
        memory_path=tmp_path / "memory",
        identity=identity,
        support=support,
        batch_size=3,
    )


def test_build_round_trip_and_actual_features(built_memory, rag_data, frozen_snapshot):
    memory = DemonstrationMemory.load(
        built_memory.directory, expected_identity=built_memory.identity, expected_partition="train"
    )
    assert memory.metadata["total_entries"] == 20
    assert memory.support == SupportManifest.load(memory.directory / "support.json")
    for task in memory.metadata["tasks"]:
        shard = safetensors.torch.load_file(memory.directory / task["file"])
        for index, row in enumerate(task["sources"]):
            ep = EpisodeRef(**row["episode"])
            frame = row["frame_id"]
            sample = rag_data.dataset[rag_data.dataset.episode_frames(ep).start + frame]
            prefix = frozen_snapshot(collate_samples([sample]).observation)
            torch.testing.assert_close(
                shard["prefix_embeddings"][index], prefix.embeddings[0].masked_fill(~prefix.token_mask[0, :, None], 0)
            )
            torch.testing.assert_close(shard["token_mask"][index], prefix.token_mask[0])
            np.testing.assert_array_equal(shard["actions"][index], sample.actions)
            np.testing.assert_array_equal(shard["action_mask"][index], sample.action_mask)
        assert task["dataset_root"] == str(rag_data.root.resolve())
    assert all(parameter.grad is None for parameter in frozen_snapshot.parameters())


def _known_keys(memory):
    """Set analytical unit vectors in otherwise real task shards."""
    for task in memory.metadata["tasks"]:
        path = memory.directory / task["file"]
        tensors = safetensors.torch.load_file(path)
        keys = torch.zeros_like(tensors["keys"])
        keys[:, 1] = 1
        if task["task_id"] == 0:
            for i, source in enumerate(task["sources"]):
                if source["episode"]["episode_id"] == 0:
                    keys[i, :2] = torch.tensor([1.0, 0.0])
                elif source["frame_id"] == 0:
                    keys[i, :2] = torch.tensor([0.8, 0.6])
        else:
            keys[:, :2] = torch.tensor([1.0, 0.0])
        tensors["keys"] = keys
        safetensors.torch.save_file(tensors, path)
        task["sha256"] = file_sha256(path)
    (memory.directory / "memory.json").write_text(json.dumps(memory.metadata))
    return DemonstrationMemory.load(memory.directory)


def test_cosine_topk_task_scoping_and_full_episode_exclusion(built_memory, rag_data):
    memory = _known_keys(built_memory)
    queries = torch.zeros(2, 16)
    queries[:, 0] = 3  # Query normalization is part of cosine retrieval.
    tasks = [("test/rag-libero", 0), ("test/rag-libero", 1)]
    excluded = [EpisodeRef("test/rag-libero", 0, 0), EpisodeRef("test/rag-libero", 2, 1)]
    result = memory.retrieve(queries, tasks, k=2, exclude_episodes=excluded)
    torch.testing.assert_close(result.scores, torch.tensor([[0.8, 0.0], [1.0, 1.0]]))
    assert result.actions.shape == (2, 2, 10, 32)
    assert result.prefix_embeddings.shape == (2, 2, 16, 8)
    assert result.token_mask.dtype == torch.bool
    for batch_index, (refs, task, excluded_ep) in enumerate(zip(result.references, tasks, excluded, strict=True)):
        for i, reference in enumerate(refs):
            assert (reference.source.episode.dataset_id, reference.source.episode.task_id) == task
            assert reference.source.episode != excluded_ep
            assert reference.dataset_root == str(rag_data.root.resolve())
            sample_index = rag_data.dataset.episode_frames(reference.source.episode).start + reference.source.frame_id
            sample = rag_data.dataset[sample_index]
            np.testing.assert_array_equal(result.actions[batch_index, i], sample.actions)
    assert result.references[0][0].source.frame_id == 0
    assert result.references[0][0].source.episode.episode_id == 1
    assert result.to("cpu").references == result.references


def test_train_retrieval_requires_exclusion_and_enough_candidates(built_memory):
    query = torch.ones(1, 16)
    tasks = [("test/rag-libero", 0)]
    with pytest.raises(ValueError, match="requires explicit"):
        built_memory.retrieve(query, tasks)
    with pytest.raises(ValueError, match="one query episode"):
        built_memory.retrieve(query, tasks, exclude_episodes=[None])
    with pytest.raises(ValueError, match="after episode exclusion"):
        built_memory.retrieve(query, tasks, k=7, exclude_episodes=[EpisodeRef("test/rag-libero", 0, 0)])
    with pytest.raises(ValueError, match="match the query task"):
        built_memory.retrieve(query, tasks, exclude_episodes=[EpisodeRef("test/rag-libero", 2, 1)])
    with pytest.raises(ValueError, match="No memory"):
        built_memory.retrieve(query, [("unknown", 0)], exclude_episodes=[EpisodeRef("unknown", 0, 0)])
    with pytest.raises(ValueError, match="nonzero"):
        built_memory.retrieve(query * 0, tasks, exclude_episodes=[EpisodeRef("test/rag-libero", 0, 0)])


@pytest.mark.parametrize(
    "field",
    [
        "base_weights_sha256",
        "retriever_weights_sha256",
        "norm_stats_sha256",
        "preprocessing_sha256",
        "action_horizon",
        "prefix_dim",
    ],
)
def test_reject_incompatible_runtime_identity(built_memory, field):
    replacement = 11 if field == "action_horizon" else (9 if field == "prefix_dim" else "f" * 64)
    with pytest.raises(ValueError, match=field):
        DemonstrationMemory.load(
            built_memory.directory, expected_identity=dataclasses.replace(built_memory.identity, **{field: replacement})
        )
    with pytest.raises(ValueError, match="partition"):
        DemonstrationMemory.load(built_memory.directory, expected_partition="evaluation")


def test_reject_artifact_corruption_and_partial_memory(built_memory):
    shard = built_memory.directory / built_memory.metadata["tasks"][0]["file"]
    with shard.open("ab") as stream:
        stream.write(b"corruption")
    with pytest.raises(ValueError, match="shard hash mismatch"):
        DemonstrationMemory.load(built_memory.directory)
    (built_memory.directory / "memory.json").unlink()
    with pytest.raises(FileNotFoundError):
        DemonstrationMemory.load(built_memory.directory)


def test_selection_is_deterministic_complete_and_partition_safe(rag_data, tmp_path):
    support = select_support([rag_data.dataset], num_trajs_per_task=2, frame_stride=2, seed=12)
    assert support == select_support([rag_data.dataset], num_trajs_per_task=2, frame_stride=2, seed=12)
    support.save(tmp_path / "support.json")
    assert SupportManifest.load(tmp_path / "support.json") == support
    with pytest.raises(ValueError, match="fewer than"):
        select_support([rag_data.dataset])
    with pytest.raises(ValueError, match="at least two"):
        select_support([rag_data.dataset], num_trajs_per_task=1)
    with pytest.raises(ValueError, match="selected split"):
        validate_support(
            dataclasses.replace(support, episodes=(*support.episodes, rag_data.manifest.evaluation[0])),
            [rag_data.dataset],
        )
    with pytest.raises(ValueError, match="every task"):
        validate_support(dataclasses.replace(support, episodes=support.episodes[:2]), [rag_data.dataset])


def test_evaluation_memory_reuses_train_stats(rag_data, frozen_snapshot, built_memory, tmp_path):
    heldout = LiberoDataset(
        rag_data.dataset.dataset,
        dataset_id="test/rag-libero",
        data_config=rag_data.data_config,
        model_config=rag_data.model_config,
        manifest=rag_data.manifest,
        partition="evaluation",
    )
    support = select_support([heldout], num_trajs_per_task=1, frame_stride=3)
    retriever = ActionAwareRetriever.from_pretrained(built_memory.directory.parent / "retriever")
    memory = build_memory(
        [heldout],
        frozen_snapshot,
        retriever,
        memory_path=tmp_path / "heldout",
        identity=built_memory.identity,
        support=support,
        batch_size=2,
    )
    result = memory.retrieve(torch.ones(1, 16), [("test/rag-libero", 2)], k=2)
    assert [ref.source.frame_id for ref in result.references[0]] in ([0, 3], [3, 0])
    assert memory.metadata["total_entries"] == 2
    assert all(ref.source.episode.episode_id == 4 for ref in result.references[0])
    assert (memory.directory / "norm_stats.json").read_bytes() == (
        built_memory.directory / "norm_stats.json"
    ).read_bytes()
    assert sorted(result.action_mask[0, :, :, 0].sum(-1).tolist()) == [1, 4]


def test_different_task_prefix_lengths_are_right_padded(built_memory):
    record = built_memory.metadata["tasks"][1]
    path = built_memory.directory / record["file"]
    tensors = safetensors.torch.load_file(path)
    assert not tensors["token_mask"][:, -2:].any()
    tensors["prefix_embeddings"] = tensors["prefix_embeddings"][:, :-2].contiguous()
    tensors["token_mask"] = tensors["token_mask"][:, :-2].contiguous()
    safetensors.torch.save_file(tensors, path)
    record["sha256"] = file_sha256(path)
    (built_memory.directory / "memory.json").write_text(json.dumps(built_memory.metadata))
    memory = DemonstrationMemory.load(built_memory.directory)
    result = memory.retrieve(
        torch.ones(2, 16),
        [("test/rag-libero", 0), ("test/rag-libero", 1)],
        exclude_episodes=[EpisodeRef("test/rag-libero", 0, 0), EpisodeRef("test/rag-libero", 2, 1)],
    )
    assert result.prefix_embeddings.shape == (2, 1, 16, 8)
    assert not result.token_mask[1, :, -2:].any()
    assert not result.prefix_embeddings[1, :, -2:].any()


def test_build_refuses_mismatched_identity_before_writing(built_memory, rag_data, frozen_snapshot, tmp_path):
    retriever = ActionAwareRetriever.from_pretrained(built_memory.directory.parent / "retriever")
    for field, value, message in (
        ("snapshot_id", "different-snapshot", "Encoder snapshot"),
        ("norm_stats_sha256", "f" * 64, "norm stats"),
        ("preprocessing_sha256", "f" * 64, "Preprocessing"),
        ("action_horizon", 5, "horizon"),
    ):
        output = tmp_path / field
        with pytest.raises(ValueError, match=message):
            build_memory(
                [rag_data.dataset],
                frozen_snapshot,
                retriever,
                memory_path=output,
                identity=dataclasses.replace(built_memory.identity, **{field: value}),
                support=built_memory.support,
            )
        assert not output.exists()


def test_memory_load_rejects_bad_terminal_padding(built_memory):
    record = built_memory.metadata["tasks"][0]
    path = built_memory.directory / record["file"]
    tensors = safetensors.torch.load_file(path)
    tensors["action_mask"][0, -1, :7] = True
    safetensors.torch.save_file(tensors, path)
    record["sha256"] = file_sha256(path)
    (built_memory.directory / "memory.json").write_text(json.dumps(built_memory.metadata))
    with pytest.raises(ValueError, match="terminal action padding"):
        DemonstrationMemory.load(built_memory.directory)
