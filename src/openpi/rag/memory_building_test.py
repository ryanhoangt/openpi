import dataclasses
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch
import tyro

from openpi.rag import memory_building
from openpi.rag.data import SplitManifest
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.memory import DemonstrationMemory
from openpi.rag.memory import SupportManifest
from openpi.rag.memory import file_sha256
from openpi.rag.memory_building import ArgsConfig
from openpi.rag.memory_building import run_build

pytest.importorskip("dtaidistance", reason="Install rag dependencies for script-1/2 integration tests")


@pytest.fixture
def trained(rag_data, frozen_snapshot, tmp_path, monkeypatch):
    from openpi.rag.retriever_training import ArgsConfig as TrainArgs
    from openpi.rag.retriever_training import train_retriever

    base = tmp_path / "base"
    base.mkdir()
    (base / "model.safetensors").write_bytes(b"stub weights; snapshot loading is mocked")
    digest = file_sha256(base / "model.safetensors")
    frozen_snapshot.snapshot_id = "sha256:" + digest
    args = TrainArgs(
        manifest_path=rag_data.manifest_path,
        norm_stats_path=rag_data.norm_path,
        dataset_ids=("test/rag-libero",),
        dataset_paths=(rag_data.root,),
        retriever_path=tmp_path / "retriever",
        device="cpu",
        num_trajs=2,
        num_frames=2,
        num_iterations=2,
        num_workers=0,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        dropout=0,
    )
    train_retriever(
        [rag_data.dataset],
        frozen_snapshot,
        args,
        metadata={
            "base_weights_sha256": digest,
            "model_config": dataclasses.asdict(rag_data.model_config),
            "use_quantile_norm": True,
            "video_backend": "pyav",
            "dataset_schemas": {"test/rag-libero": dataclasses.asdict(rag_data.dataset.schema)},
            "preprocessing": {"image_resolution": [224, 224], "random_augmentation": False},
        },
    )
    monkeypatch.setattr(memory_building.config, "get_config", lambda _: SimpleNamespace(model=rag_data.model_config))
    calls = []

    def load_snapshot(checkpoint, *, model_config, device, snapshot_id):
        calls.append(str(checkpoint))
        assert snapshot_id == frozen_snapshot.snapshot_id
        return frozen_snapshot

    monkeypatch.setattr(FrozenPi05Encoder, "from_checkpoint", load_snapshot)
    return SimpleNamespace(
        args=ArgsConfig(
            retriever_path=args.retriever_path,
            memory_path=tmp_path / "memory",
            dataset_ids=args.dataset_ids,
            dataset_paths=args.dataset_paths,
            pretrained_model_path=base,
            num_trajs_per_task=2,
            frame_stride=3,
            batch_size=2,
            device="cpu",
        ),
        calls=calls,
    )


def test_run_build_with_completed_retriever(trained):
    memory = run_build(trained.args)
    assert memory.metadata["total_entries"] == 8
    assert len(memory.metadata["tasks"]) == 2
    assert len(trained.calls) == 1
    assert memory.identity.retriever_weights_sha256 == file_sha256(trained.args.retriever_path / "model.safetensors")
    with pytest.raises(ValueError, match="fresh --memory-path"):
        run_build(trained.args)
    assert len(trained.calls) == 1


def test_explicit_support_manifest_is_preserved(trained):
    support = SupportManifest(
        "train",
        tuple(ep for ep in SplitManifest.load(trained.args.retriever_path / "split.json").train),
        frame_stride=2,
        seed=99,
    )
    path = trained.args.memory_path.parent / "chosen_support.json"
    support.save(path)
    memory = run_build(dataclasses.replace(trained.args, support_manifest_path=path))
    assert memory.support == support
    assert memory.metadata["total_entries"] == 10


@pytest.mark.parametrize(
    "case", ["incomplete", "wrong_base", "wrong_norm", "wrong_preprocessing", "wrong_schema", "wrong_model"]
)
def test_bad_artifacts_fail_before_snapshot_loading(trained, case):
    args = trained.args
    metadata_path = args.retriever_path / "metadata.json"
    metadata = json.loads(metadata_path.read_text())
    if case == "incomplete":
        (args.retriever_path / "completed.json").unlink()
    elif case == "wrong_base":
        (args.pretrained_model_path / "model.safetensors").write_bytes(b"other base")
    elif case == "wrong_norm":
        (args.retriever_path / "norm_stats.json").write_text("{}")
    elif case == "wrong_preprocessing":
        metadata["preprocessing"]["random_augmentation"] = True
        metadata_path.write_text(json.dumps(metadata))
    elif case == "wrong_schema":
        metadata["dataset_schemas"]["test/rag-libero"]["convert_gripper"] = True
        metadata_path.write_text(json.dumps(metadata))
    elif case == "wrong_model":
        metadata["model_config"]["action_horizon"] = 50
        metadata_path.write_text(json.dumps(metadata))
    matches = {
        "incomplete": "incomplete",
        "wrong_base": "Base checkpoint",
        "wrong_norm": "hash mismatch",
        "wrong_preprocessing": "preprocessing",
        "wrong_schema": "Dataset schema",
        "wrong_model": "Model configuration",
    }
    with pytest.raises(ValueError, match=matches[case]):
        run_build(args)
    assert trained.calls == []
    assert not args.memory_path.exists()


def test_script2_cli_original_style_flags(tmp_path):
    args = tyro.cli(
        ArgsConfig,
        args=[
            "--retriever-path",
            str(tmp_path / "retriever"),
            "--memory-path",
            str(tmp_path / "memory"),
            "--dataset-ids",
            "test/libero",
            "--dataset-paths",
            str(tmp_path / "data"),
            "--partition",
            "evaluation",
            "--num-trajs-per-task",
            "1",
            "--frame-stride",
            "8",
        ],
    )
    assert args.partition == "evaluation"
    assert args.num_trajs_per_task == 1
    assert args.frame_stride == 8


@pytest.mark.manual
@pytest.mark.skipif(
    not os.environ.get("OPENPI_RAG_RETRIEVER_CHECKPOINT") or not os.environ.get("OPENPI_RAG_LIBERO_DATASETS_ROOT"),
    reason="Requires a completed retriever and the four local LIBERO suites",
)
def test_script2_with_real_checkpoint_and_libero(tmp_path):
    """Build small train/evaluation memories through the real CLI, then retrieve."""
    retriever = pathlib.Path(os.environ["OPENPI_RAG_RETRIEVER_CHECKPOINT"]).resolve()
    datasets_root = pathlib.Path(os.environ["OPENPI_RAG_LIBERO_DATASETS_ROOT"]).resolve()
    manifest = json.loads((retriever / "split.json").read_text())
    repo = pathlib.Path(__file__).resolve().parents[3]
    for partition in ("train", "evaluation"):
        ids = sorted({ep["dataset_id"] for ep in manifest[partition]})
        roots = [str(datasets_root / dataset_id.split("/")[-1]) for dataset_id in ids]
        output = tmp_path / partition
        result = subprocess.run(
            [
                sys.executable,
                "scripts/rag/2_build_memory.py",
                "--retriever-path",
                str(retriever),
                "--memory-path",
                str(output),
                "--dataset-ids",
                *ids,
                "--dataset-paths",
                *roots,
                "--partition",
                partition,
                "--num-trajs-per-task",
                "2" if partition == "train" else "1",
                "--frame-stride",
                "1000",
                "--batch-size",
                "2",
                "--device",
                "cuda" if torch.cuda.is_available() else "cpu",
            ],
            cwd=repo,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        assert result.returncode == 0, result.stdout + "\n" + result.stderr
        memory = DemonstrationMemory.load(output, expected_partition=partition)
        assert memory.identity.retriever_weights_sha256 == file_sha256(retriever / "model.safetensors")
        tasks = memory.metadata["tasks"]
        query = torch.zeros(1, memory.identity.key_dim)
        query[0, 0] = 1
        task = (tasks[0]["dataset_id"], tasks[0]["task_id"])
        excluded = [memory.support.episodes[0]] if partition == "train" else None
        context = memory.retrieve(query, [task], exclude_episodes=excluded)
        assert context.actions.shape == (1, 1, 10, 32)
        assert context.prefix_embeddings.shape[-1] == 2048
        assert torch.isfinite(context.actions).all()
        if excluded:
            assert context.references[0][0].source.episode != excluded[0]
        assert memory.metadata["total_entries"] == len(tasks) * (2 if partition == "train" else 1)
