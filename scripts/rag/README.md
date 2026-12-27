# RA-VLA on pi0.5: step 1

This implementation starts with LIBERO data contracts and a fixed image/text
encoder for retrieval. The numbered RA-VLA scripts will be added in subsequent
units: `1_train_retriever.py`, `2_build_memory.py`, `3_train_ravla.py`, and
`4_serve_ravla.py`. See the [implementation plan](../../docs/ravla_pi05_implementation_plan.md).

## Environment

Use a separate `.venv-ravla` with the repository's locked dependencies and its
Transformers 4.53.2 patches. Copy mode keeps patched files independent of uv's
shared cache:

```bash
UV_PROJECT_ENVIRONMENT=.venv-ravla GIT_LFS_SKIP_SMUDGE=1 \
  uv sync --locked --link-mode copy --python 3.11
cp -r src/openpi/models_pytorch/transformers_replace/* \
  .venv-ravla/lib/python3.11/site-packages/transformers/
```

Reapply patches after reinstalling Transformers. Run the real-weight checks in
a Slurm allocation with sufficient host RAM; CUDA is optional for prefix parity.

## Select episodes explicitly

`SplitManifest` records `(dataset_id, episode_id, task_id)` for each selected
episode. IDs come from the dataset's `meta/episodes.jsonl` and `meta/tasks.jsonl`;
task IDs are local to a dataset. The train and evaluation partitions must have
disjoint episode and task identities. When combining separate datasets, also
check task descriptions for semantic overlap.

```python
from openpi.rag.data import EpisodeRef, SplitManifest

# Illustrative IDs: replace these using your dataset metadata.
manifest = SplitManifest(
    train=(EpisodeRef("my/libero", episode_id=0, task_id=0),),
    evaluation=(EpisodeRef("my/libero", episode_id=1, task_id=1),),
)
manifest.save("data/libero/rag/split.json")
```

## Fit normalization on the train partition

Use the existing OpenPI LIBERO transforms. `compute_norm_stats()` counts each
selected frame's current action once, excluding repeated future/terminal chunk
targets. It never fits on the evaluation partition or uses aggregate LeRobot
statistics. The explicit norm stats are shared by query and demo processing.

```python
import dataclasses
from pathlib import Path

from openpi.rag.data import LiberoDataset, save_norm_stats
from openpi.training import config

train_config = config.get_config("pi05_libero")
data_config = config.LeRobotLiberoDataConfig(repo_id="my/libero").create(
    Path("assets/rag"), train_config.model
)
kwargs = dict(
    dataset_id="my/libero",
    root="/path/to/lerobot/dataset",
    model_config=train_config.model,
    manifest=manifest,
)
raw_view = LiberoDataset.from_lerobot(
    **kwargs, data_config=dataclasses.replace(data_config, norm_stats=None)
)
stats = raw_view.compute_norm_stats()
save_norm_stats("assets/rag/my_train_split", stats, manifest)
train_data = LiberoDataset(
    raw_view.dataset,
    dataset_id=kwargs["dataset_id"],
    data_config=dataclasses.replace(data_config, norm_stats=stats),
    model_config=train_config.model,
    manifest=manifest,
)
```

To reuse saved stats, call `load_norm_stats(path, manifest=manifest)`. This checks
that their recorded train episodes match. It does not fit or adapt statistics
on held-out support demonstrations.

If the train manifest spans several dataset IDs, construct one view per dataset
and call `openpi.rag.data.compute_norm_stats([view_a, view_b, ...])`. All train
datasets must be supplied exactly once, so the saved manifest cannot silently
describe statistics fit on only one suite.

The wrapper retains raw dataset access (`train_data.dataset`) so later policy
fine-tuning can re-encode observations with current policy weights. It loads an
unfiltered LeRobot dataset and selects frames itself, avoiding sparse episode
indexing errors in this repository's older LeRobot delta lookup.

## Batch and encode observations

```python
from torch.utils.data import DataLoader

from openpi.rag.data import collate_samples
from openpi.rag.encoding import FrozenPi05Encoder

loader = DataLoader(train_data, batch_size=2, collate_fn=collate_samples)
batch = next(iter(loader)).to("cuda")  # Run CUDA work inside a Slurm allocation.

# base_policy is an independently loaded PI0Pytorch initialized from pi05_base.
encoder = FrozenPi05Encoder.from_model(base_policy, snapshot_id="pi05_base:<revision>")
encoder = encoder.to("cuda")
prefix = encoder(batch.observation)
```

- `batch.actions`: float32 `[B, 10, 32]` for the standard config.
- `batch.action_mask`: bool `[B, 10, 32]`; only the 7 real action dimensions and
  non-padding timesteps are valid.
- `batch.sources` / `batch.prompts`: source identities and instructions, outside
  the model's `Observation` structure.
- `prefix.embeddings`: `[B, N, 2048]`, before the PaliGemma transformer layers.
- `prefix.token_mask`: `[B, N]`; missing right-wrist image and text padding are
  excluded. Tokens remain in the same order as `PI0Pytorch.embed_prefix()`.

Unbatched samples use normalized HWC NumPy images. `collate_samples` produces
normalized BCHW PyTorch images; the encoder also accepts batched HWC tensors.
Encoding uses eval preprocessing without random image augmentation.

The encoder copies only SigLIP, its multimodal projector and the text embedding
table. It has no LLM layers or action expert. It never changes the source
policy's weights, mode or trainability, and its outputs can feed a trainable
retriever. Frozen retrieval weights do not imply frozen policy weights.

Alternatively, load a converted OpenPI PyTorch checkpoint directly:

```python
encoder = FrozenPi05Encoder.from_checkpoint(
    "checkpoints/pi05_base_pytorch",
    model_config=train_config.model,
    device="cuda",
    snapshot_id="pi05_base:<revision>",
)
```

This path temporarily instantiates the full model, so allocate sufficient host
RAM. Convert a JAX/Orbax checkpoint first using
`examples/convert_jax_model_to_pytorch.py`; apply the pinned Transformers patches
as described in the root README. LeRobot-format checkpoints from other projects
are not interchangeable with OpenPI conversions.

## Checks

CPU tests use small models and an actual locally created LeRobot dataset; they
do not download weights or require the Transformers patches:

```bash
JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  .venv-ravla/bin/python -m pytest src/openpi/rag -m 'not manual' -q
.venv-ravla/bin/ruff check src/openpi/rag
.venv-ravla/bin/ruff format --check src/openpi/rag
```

For numerical parity with the original prefix path and a checkpoint loader
round-trip, run the explicit real-weight test with patched Transformers and
sufficient RAM, preferably on an allocated GPU:

```bash
OPENPI_PI05_TORCH_CHECKPOINT=/path/to/converted/pi05_base JAX_PLATFORMS=cpu \
  .venv-ravla/bin/python -m pytest \
  src/openpi/rag/encoding_test.py::test_pretrained_pi05_prefix_parity -q
```

The real-weight check is skipped unless `OPENPI_PI05_TORCH_CHECKPOINT` is set.
It uses CUDA when available and otherwise runs on CPU. It compares masks and
embeddings exactly with the existing `PI0Pytorch.embed_prefix()` implementation;
it does not evaluate task success or train a retriever.

Verified on 2026-12-27 with Python 3.11.15, PyTorch 2.7.1, patched Transformers
4.53.2 and the converted `pi05_base` checkpoint: all 21 tests passed on CPU
(8 cores / 64 GB RAM), including exact real-weight prefix parity and a loader
round-trip. Ruff check/format and `uv pip check` also passed.
