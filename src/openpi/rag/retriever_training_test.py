import dataclasses
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest
import torch
import tyro

from openpi.rag import data
from openpi.rag.encoding import FrozenPi05Encoder
from openpi.rag.retriever import ActionAwareRetriever
from openpi.rag.retriever_training import ArgsConfig
from openpi.rag.retriever_training import run_training
from openpi.rag.retriever_training import train_retriever
from openpi.training import config

pytest.importorskip("dtaidistance", reason="Install the rag dependency group to test retriever training")


def _args(rag_data, tmp_path):
    return ArgsConfig(
        manifest_path=rag_data.manifest_path,
        norm_stats_path=rag_data.norm_path,
        dataset_ids=("test/rag-libero",),
        dataset_paths=(rag_data.root,),
        retriever_path=tmp_path / "retriever",
        pretrained_model_path=tmp_path / "base",
        device="cpu",
        num_trajs=2,
        num_frames=2,
        num_iterations=3,
        num_workers=0,
        hidden_size=16,
        num_attention_heads=2,
        intermediate_size=32,
        dropout=0,
        print_interval=1,
    )


def test_training_updates_only_retriever_and_saves_artifacts(rag_data, frozen_snapshot, tmp_path):
    before = {key: value.clone() for key, value in frozen_snapshot.state_dict().items()}
    args = _args(rag_data, tmp_path)
    completed = train_retriever([rag_data.dataset], frozen_snapshot, args, metadata={"test": True})
    assert completed["optimizer_steps"] == 3
    assert completed["linear_weight_max_abs_change"] > 0
    assert completed["base_model_frozen"]
    assert not completed["base_model_has_gradients"]
    for key, value in frozen_snapshot.state_dict().items():
        torch.testing.assert_close(value, before[key], rtol=0, atol=0)
    assert all(parameter.grad is None for parameter in frozen_snapshot.parameters())
    metrics = [json.loads(line) for line in (args.retriever_path / "metrics.jsonl").read_text().splitlines()]
    assert [record["step"] for record in metrics] == [1, 2, 3]
    assert all(record["observations"] == 8 for record in metrics)
    assert all(np.isfinite(record["loss"]) for record in metrics)
    assert metrics[0]["learning_rate"] > metrics[-1]["learning_rate"]
    restored = ActionAwareRetriever.from_pretrained(args.retriever_path)
    assert restored.config.input_dim == 8
    assert restored.config.num_hidden_layers == 2
    assert data.SplitManifest.load(args.retriever_path / "split.json") == rag_data.manifest
    stats = data.load_norm_stats(args.retriever_path, manifest=rag_data.manifest)
    np.testing.assert_allclose(stats["actions"].mean, 6.4)


def test_training_is_reproducible(rag_data, frozen_snapshot, tmp_path):
    args = dataclasses.replace(_args(rag_data, tmp_path), num_iterations=2)
    train_retriever([rag_data.dataset], frozen_snapshot, args, metadata={})
    other = dataclasses.replace(args, retriever_path=tmp_path / "repeat")
    train_retriever([rag_data.dataset], frozen_snapshot, other, metadata={})
    first = ActionAwareRetriever.from_pretrained(args.retriever_path).state_dict()
    second = ActionAwareRetriever.from_pretrained(other.retriever_path).state_dict()
    for key in first:
        torch.testing.assert_close(first[key], second[key], rtol=0, atol=0)


def test_run_training_loads_snapshot_and_records_provenance(rag_data, frozen_snapshot, tmp_path, monkeypatch):
    args = _args(rag_data, tmp_path)
    args.pretrained_model_path.mkdir()
    weights = args.pretrained_model_path / "model.safetensors"
    weights.write_bytes(b"mock snapshot loader fixture")

    def load_snapshot(checkpoint, *, model_config, device, snapshot_id):
        assert checkpoint == args.pretrained_model_path.resolve()
        assert model_config.pi05
        assert device.type == "cpu"
        frozen_snapshot.snapshot_id = snapshot_id
        return frozen_snapshot

    monkeypatch.setattr(FrozenPi05Encoder, "from_checkpoint", load_snapshot)
    completed = run_training(args)
    assert completed["optimizer_steps"] == 3
    metadata = json.loads((args.retriever_path / "metadata.json").read_text())
    assert metadata["base_weights_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert metadata["snapshot_id"] == "sha256:" + metadata["base_weights_sha256"]
    assert metadata["batch_layout"] == "anchors_then_positives"
    assert metadata["prefix_representation"] == "pi05_pre_llm"


def test_existing_outputs_are_preserved(rag_data, frozen_snapshot, tmp_path):
    args = _args(rag_data, tmp_path)
    args.retriever_path.mkdir()
    old = args.retriever_path / "completed.json"
    old.write_text("previous result")
    with pytest.raises(ValueError, match="fresh --retriever-path"):
        train_retriever([rag_data.dataset], frozen_snapshot, args, metadata={})
    assert old.read_text() == "previous result"


def test_run_training_rejects_missing_train_dataset(rag_data, tmp_path):
    args = dataclasses.replace(_args(rag_data, tmp_path), dataset_ids=("wrong/dataset",))
    with pytest.raises(ValueError, match="every train dataset exactly once"):
        run_training(args)
    assert not args.retriever_path.exists()


def test_cli_parses_original_style_flags(tmp_path):
    parsed = tyro.cli(
        ArgsConfig,
        args=[
            "--manifest-path",
            str(tmp_path / "split.json"),
            "--norm-stats-path",
            str(tmp_path / "norms"),
            "--dataset-ids",
            "test/rag-libero",
            "--dataset-paths",
            str(tmp_path / "dataset"),
            "--retriever-path",
            str(tmp_path / "retriever"),
            "--num-trajs",
            "1",
            "--num-frames",
            "2",
            "--num-iterations",
            "3",
            "--device",
            "cpu",
        ],
    )
    assert parsed.dataset_ids == ("test/rag-libero",)
    assert parsed.dataset_paths == (tmp_path / "dataset",)
    assert parsed.num_iterations == 3


@pytest.mark.manual
@pytest.mark.skipif(not os.environ.get("OPENPI_PI05_TORCH_CHECKPOINT"), reason="Requires a converted pi05 checkpoint")
def test_script1_smoke_with_pretrained_snapshot(rag_lerobot_root, tmp_path):
    """Run the actual CLI for two updates using real base encoder weights."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_config = config.get_config("pi05_libero").model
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
    norms = tmp_path / "norms"
    data.save_norm_stats(norms, raw_view.compute_norm_stats(), manifest)
    manifest_path = tmp_path / "split.json"
    manifest.save(manifest_path)
    output = tmp_path / "retriever"
    repo = pathlib.Path(__file__).resolve().parents[3]
    result = subprocess.run(
        [
            sys.executable,
            "scripts/rag/1_train_retriever.py",
            "--manifest-path",
            str(manifest_path),
            "--norm-stats-path",
            str(norms),
            "--dataset-ids",
            "test/rag-libero",
            "--dataset-paths",
            str(rag_lerobot_root),
            "--pretrained-model-path",
            os.environ["OPENPI_PI05_TORCH_CHECKPOINT"],
            "--retriever-path",
            str(output),
            "--num-trajs",
            "1",
            "--num-frames",
            "2",
            "--num-iterations",
            "2",
            "--num-workers",
            "2",
            "--device",
            device,
            "--print-interval",
            "1",
        ],
        cwd=repo,
        env={**os.environ, "JAX_PLATFORMS": "cpu", **({"CUDA_VISIBLE_DEVICES": ""} if device == "cpu" else {})},
        capture_output=True,
        text=True,
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout + "\n" + result.stderr
    completed = json.loads((output / "completed.json").read_text())
    assert completed["optimizer_steps"] == 2
    assert completed["device"] == device
    assert completed["linear_weight_max_abs_change"] > 0
    assert completed["base_model_frozen"]
    assert not completed["base_model_has_gradients"]
    restored = ActionAwareRetriever.from_pretrained(output)
    assert restored.config.input_dim == 2048
    assert restored.config.hidden_size == 512
    assert restored.config.num_hidden_layers == 2
