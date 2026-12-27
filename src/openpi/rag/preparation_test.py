# ruff: noqa: SLF001
import dataclasses
import hashlib
import json
import shutil

import numpy as np
import pytest

from openpi.models import tokenizer
from openpi.rag import data
from openpi.rag import preparation


class _Tokenizer:
    def __init__(self, max_len):
        self.max_len = max_len

    def tokenize(self, prompt, state=None):
        return np.zeros(self.max_len, dtype=np.int32), np.ones(self.max_len, dtype=bool)


@pytest.fixture(scope="module")
def suite_roots(tmp_path_factory):
    """Both schemas, different task namespaces, and extreme held-out values."""
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    root = tmp_path_factory.mktemp("libero_suites")
    for suite_index, suite in enumerate(preparation.SUITES):
        schema = (
            data.LiberoSchema()
            if suite_index == 0
            else data.LiberoSchema(
                "observation.images.image",
                "observation.images.wrist_image",
                "observation.state",
                "action",
                convert_gripper=True,
            )
        )
        raw = LeRobotDataset.create(
            repo_id=f"ravla/{suite}",
            root=root / suite,
            fps=20,
            robot_type="panda",
            use_videos=False,
            features={
                **{
                    key: {"dtype": "image", "shape": (8, 8, 3), "names": ["height", "width", "channel"]}
                    for key in (schema.image, schema.wrist_image)
                },
                schema.state: {"dtype": "float32", "shape": (8,), "names": ["state"]},
                schema.actions: {"dtype": "float32", "shape": (7,), "names": ["actions"]},
            },
        )
        for episode in range(4):
            for frame in range(3):
                value = (1e6 if suite_index == 3 else suite_index * 100) + episode * 10 + frame
                raw.add_frame(
                    {
                        schema.image: np.arange(192, dtype=np.uint8).reshape(8, 8, 3),
                        schema.wrist_image: np.full((8, 8, 3), frame, dtype=np.uint8),
                        schema.state: np.full(8, value, dtype=np.float32),
                        schema.actions: np.asarray(
                            [value] * 6 + [frame % 2 if schema.convert_gripper else 1 - 2 * (frame % 2)],
                            dtype=np.float32,
                        ),
                        "task": f"{suite} task {episode // 2}",
                    }
                )
            raw.save_episode()
    return root


@pytest.fixture
def args(suite_roots, tmp_path, monkeypatch):
    monkeypatch.setattr(tokenizer, "PaligemmaTokenizer", _Tokenizer)
    return preparation.ArgsConfig(datasets_root=suite_roots, output_path=tmp_path / "prepared")


def test_prepare_split_stats_and_samples(args):
    report = preparation.prepare_libero(args)
    manifest = data.SplitManifest.load(args.output_path / "split.json")
    stats = data.load_norm_stats(args.output_path, manifest=manifest)
    assert report["train_tasks"] == 6
    assert report["evaluation_tasks"] == 2
    assert report["train_episodes"] == 12
    assert report["evaluation_episodes"] == 4
    assert report["normalization_frames"] == 36
    assert report["evaluation_frames"] == 12
    assert {ep.dataset_id for ep in manifest.train} == {f"ravla/{suite}" for suite in preparation.SUITES[:3]}
    assert {ep.dataset_id for ep in manifest.evaluation} == {"ravla/libero_10"}
    for key in ("state", "actions"):
        np.testing.assert_allclose(stats[key].mean if key == "state" else stats[key].mean[:6], 116)
        np.testing.assert_allclose(
            stats[key].std if key == "state" else stats[key].std[:6],
            np.std([suite * 100 + ep * 10 + f for suite in range(3) for ep in range(4) for f in range(3)]),
        )
        assert np.max(stats[key].q99) < 233  # No 1e6 held-out observations.
    np.testing.assert_allclose(stats["actions"].mean[-1], 1 / 3)
    assert len(report["sample_checks"]) == 8
    assert [sample["valid_action_timesteps"] for sample in report["sample_checks"]] == [3, 1] * 4
    for name, digest in report["artifact_sha256"].items():
        assert hashlib.sha256((args.output_path / name).read_bytes()).hexdigest() == digest
    assert json.loads((args.output_path / "preparation.json").read_text()) == json.loads(json.dumps(report))
    before = (args.output_path / "norm_stats.json").read_bytes()
    with pytest.raises(ValueError, match="Output already exists"):
        preparation.prepare_libero(args)
    assert (args.output_path / "norm_stats.json").read_bytes() == before


def test_ravla_schema_chunks_dtw_and_numeric_only_stats(args, monkeypatch):
    from openpi.training import config

    suite = "libero_object"
    refs, _ = preparation._suite_metadata(args.datasets_root / suite, suite)
    manifest = data.SplitManifest(train=(refs[2],), evaluation=(refs[0],))
    # Different task identities despite sparse episode selection.
    model = config.get_config("pi05_libero").model
    cfg = config.LeRobotLiberoDataConfig(repo_id=f"ravla/{suite}", extra_delta_transform=True).create(
        args.output_path, model
    )
    dataset = data.LiberoDataset.from_lerobot(
        dataset_id=f"ravla/{suite}",
        root=args.datasets_root / suite,
        data_config=cfg,
        model_config=model,
        manifest=manifest,
    )
    np.testing.assert_array_equal(dataset.episode_actions(refs[2])[:, :6], np.repeat([[120], [121], [122]], 6, axis=1))
    np.testing.assert_array_equal(dataset.episode_actions(refs[2])[:, -1], [0, 1, 0])
    # Numeric-only and full observation paths must apply the same data transforms.
    expected = [dataset._prepare(dataset._read(i)[0]) for i in range(len(dataset))]
    batch = next(dataset.normalization_batches())
    np.testing.assert_array_equal(batch["state"], np.stack([row["state"] for row in expected]))
    np.testing.assert_array_equal(batch["actions"], np.stack([row["actions"][0] for row in expected]))
    with monkeypatch.context() as context:

        def no_images(*_args, **_kwargs):
            raise AssertionError("Stats/DTW must not read or decode images")

        context.setattr(type(dataset.dataset), "__getitem__", no_images)
        stats = dataset.compute_norm_stats()
        np.testing.assert_allclose(stats["actions"].mean[:6], 0)
        dataset.episode_actions(refs[2])
    normalized = data.LiberoDataset(
        dataset.dataset,
        dataset_id=dataset.dataset_id,
        data_config=dataclasses.replace(cfg, norm_stats=stats),
        model_config=model,
        manifest=manifest,
    )
    sample = normalized[2]
    assert sample.source.episode == refs[2]
    assert sample.action_mask.sum() == 7
    # Preserve image orientation and six delta dimensions; convert only gripper.
    raw = dataset.dataset[0]
    canonical = dataset.schema.canonicalize(raw)
    np.testing.assert_array_equal(canonical["image"], raw[dataset.schema.image])
    np.testing.assert_array_equal(canonical["actions"][:, :6], raw[dataset.schema.actions][:, :6])
    np.testing.assert_array_equal(canonical["actions"][:, -1], 1 - 2 * raw[dataset.schema.actions][:, -1].numpy())


def test_reject_semantic_task_overlap(args, tmp_path):
    root = tmp_path / "overlap"
    shutil.copytree(args.datasets_root, root)
    heldout = root / "libero_10/meta"
    tasks = preparation._jsonl(heldout / "tasks.jsonl")
    old = tasks[0]["task"]
    tasks[0]["task"] = "libero_spatial task 0"
    (heldout / "tasks.jsonl").write_text("\n".join(json.dumps(row) for row in tasks) + "\n")
    episodes = preparation._jsonl(heldout / "episodes.jsonl")
    for episode in episodes:
        if episode["tasks"] == [old]:
            episode["tasks"] = [tasks[0]["task"]]
    (heldout / "episodes.jsonl").write_text("\n".join(json.dumps(row) for row in episodes) + "\n")
    with pytest.raises(ValueError, match="Task descriptions overlap"):
        preparation.prepare_libero(dataclasses.replace(args, datasets_root=root))
    assert not args.output_path.exists()


def test_reject_missing_or_lfs_payload(args, tmp_path):
    root = tmp_path / "invalid"
    shutil.copytree(args.datasets_root / "libero_spatial", root)
    info = json.loads((root / "meta/info.json").read_text())
    parquet = root / info["data_path"].format(episode_chunk=0, episode_index=0)
    parquet.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="Not a parquet payload"):
        preparation._suite_metadata(root, "libero_spatial")
    parquet.unlink()
    with pytest.raises(FileNotFoundError):
        preparation._suite_metadata(root, "libero_spatial")


def test_schema_rejects_ambiguous_or_wrong_dimensions():
    with pytest.raises(ValueError, match="supported"):
        data.LiberoSchema.from_features({"action": {"shape": [7]}})
    features = {key: {"shape": [8] if key == "state" else [7]} for key in ("image", "wrist_image", "state", "actions")}
    features["state"]["shape"] = [9]
    with pytest.raises(ValueError, match="state"):
        data.LiberoSchema.from_features(features)
    with pytest.raises(ValueError, match="heldout_suite"):
        preparation.ArgsConfig(datasets_root="unused", heldout_suite="libero_90")
