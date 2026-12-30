# RA-VLA on pi0.5: data, retrieval and demo conditioning

Implemented units: LIBERO data preparation/contracts, a fixed image/text snapshot,
`0_prepare_libero.py`, `1_train_retriever.py`, and `2_build_memory.py`.
The `RAPi05` model unit adds demo-prefix conditioning to the native policy.
`objectives.py` adds retrieved-action flow initialization and the adherence loss.
`3_train_ravla.py` trains this model end to end with checkpoint/resume support.
`4_serve_ravla.py` serves RA checkpoints through the existing OpenPI WebSocket
protocol. The next unit will add held-out LIBERO rollouts and evaluation.
See the [implementation plan](../../docs/ravla_pi05_implementation_plan.md).

The [dataset retrieval explorer](RETRIEVAL_VIEWER.md) adapts RA-VLA's offline
visualizer: `precompute_retrieval.py` exports query/top-K demo snapshots, then
`retrieval_viewer.py` browses them on CPU with no model or simulator loaded.
The evaluator also supports [online retrieval trace recording](../../examples/libero/RETRIEVAL_TRACE.md)
with `--retrieval-trace-top-k` on the server and `--args.retrieval-trace-dir` on the client.

## Environment

Use a separate `.venv-ravla` with the repository's locked dependencies and its
Transformers 4.53.2 patches. Copy mode keeps patched files independent of uv's
shared cache:

```bash
UV_PROJECT_ENVIRONMENT=.venv-ravla GIT_LFS_SKIP_SMUDGE=1 \
  uv sync --locked --group rag --link-mode copy --python 3.11
cp -r src/openpi/models_pytorch/transformers_replace/* \
  .venv-ravla/lib/python3.11/site-packages/transformers/
```

Reapply patches after reinstalling Transformers. Run the real-weight checks in
a Slurm allocation with sufficient host RAM; CUDA is optional for prefix parity.
The `rag` dependency group adds `dtaidistance` for action-DTW alignment without
changing the existing PyTorch, Transformers, LeRobot or JAX versions.

## Select episodes explicitly

### Prepare the existing four-suite RA-VLA dataset

`0_prepare_libero.py` prepares a leave-one-suite-out split without copying or
rewriting the source datasets. The default holds out `libero_10` (Long) and trains
on Spatial + Object + Goal. All episodes of each selected task are retained;
held-out episodes are support candidates for later memory construction, not
retriever/policy training data. This does not select the eventual support demos.

```bash
RAVLA_DATASETS=/mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA/ra-vla-official-assets/ravla_code/ravla_code_no_model/datasets
JAX_PLATFORMS=cpu .venv-ravla/bin/python scripts/rag/0_prepare_libero.py \
  --datasets-root "$RAVLA_DATASETS" \
  --output-path assets/rag/gos_to_long
```

Run in a Slurm allocation with sufficient host RAM; no GPU is required. The
script uses the existing pinned dependencies and local data, checks payloads
against Git LFS pointers/missing files, rejects overlapping task descriptions,
fits shared train-only stats, and decodes/normalizes first/last samples of every
suite. It refuses a nonempty output directory. Select another fold with
`--heldout-suite libero_spatial` (or another of the four suite names), using a
fresh output path.

The loader recognizes both OpenPI columns (`image`, `wrist_image`, `state`,
`actions`) and RA-VLA columns (`observation.images.image`,
`observation.images.wrist_image`, `observation.state`, `action`). State ordering
is XYZ + axis-angle + two gripper positions. For RA-VLA data, action gripper
values are converted from `[0, 1]` using **`1 - 2*x`** before normalization,
matching the native LIBERO simulator/OpenPI action convention. The six delta
dimensions are unchanged. DTW continues to use the source raw trajectories,
including their original gripper convention. Stored images are not rotated;
both projects' evaluation adapters rotate raw simulator images 180 degrees.
Video decoding uses PyAV in the pinned environment.

Normalization reads numeric columns only, applies the ordinary repack/data
transforms, and batches RunningStats updates; it never decodes videos or counts
overlapping future action targets. A few separate sample checks exercise actual
video decoding, normalization, tokenization and terminal action masks.

The prepared local fold is:

| Partition | Suites | Tasks | Episodes | Frames |
| --- | --- | ---: | ---: | ---: |
| Train | Spatial + Object + Goal | 30 | 1,314 | 171,996 |
| Evaluation/support candidates | Long (`libero_10`) | 10 | 379 | 101,469 |

```text
assets/rag/gos_to_long/
  split.json          # Explicit dataset/task/episode identities
  norm_stats.json     # Shared train-only state/action mean, std, q01, q99
  preparation.json    # Source paths/schemas/metadata hashes, counts, sample checks
```

Generated files under `assets/` are local, git-ignored artifacts. An additional
`validation.json` in this prepared fold records an independent full-parquet check
of episode/frame/task identities, timestamps, artifact hashes and statistics.
That extra audit is not an output of `0_prepare_libero.py`.

To train the retriever on this fold after reviewing the preparation:

```bash
JAX_PLATFORMS=cpu .venv-ravla/bin/python scripts/rag/1_train_retriever.py \
  --manifest-path assets/rag/gos_to_long/split.json \
  --norm-stats-path assets/rag/gos_to_long \
  --dataset-ids ravla/libero_spatial ravla/libero_object ravla/libero_goal \
  --dataset-paths "$RAVLA_DATASETS/libero_spatial" "$RAVLA_DATASETS/libero_object" "$RAVLA_DATASETS/libero_goal" \
  --pretrained-model-path checkpoints/pi05_base_pytorch \
  --retriever-path checkpoints/rag/retriever/gos_to_long \
  --device cuda
```

The command uses the 750-step defaults. For a small integration check, add
`--num-trajs 1 --num-frames 2 --num-iterations 2` and use a fresh smoke output path.
The completed local 750-step run used batch 400, with about 33.96 GiB peak
PyTorch-allocated GPU memory.

### Custom episode selections

`SplitManifest` records `(dataset_id, episode_id, task_id)` for each selected
episode. IDs come from the dataset's `meta/episodes.jsonl` and `meta/tasks.jsonl`;
task IDs are local to a dataset. The train and evaluation partitions must have
disjoint episode and task identities. When combining separate datasets, also
check task descriptions for semantic overlap.

```python
from openpi.rag.data import EpisodeRef, SplitManifest

# Illustrative IDs: replace these using your dataset metadata.
manifest = SplitManifest(
    train=(
        EpisodeRef("my/libero", episode_id=0, task_id=0),
        EpisodeRef("my/libero", episode_id=1, task_id=0),
    ),
    evaluation=(EpisodeRef("my/libero", episode_id=2, task_id=1),),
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

## Script 1: train the action-aware retriever

Each selected train task needs at least two different demonstrations. The sampler
chooses `num_trajs` distinct tasks per batch and two demonstrations of each task,
aligns their **raw action trajectories** with multidimensional DTW, and samples
`num_frames` aligned pairs. Anchor frame IDs are unique and ordered, matching the
original RA-VLA sampling rule. All tasks are sampled uniformly across the supplied
train datasets, using a seeded sampler.

The batch layout is `[all anchors, all matching positives]`; its size is
`2 * num_trajs * num_frames`. Other observations in the batch are contrastive
negatives, with self-comparisons excluded. No evaluation episodes enter sampling.
`LiberoDataset.episode_actions()` reads only action columns from LeRobot, avoiding
image decoding for DTW.

The retriever follows the original structure: linear projection 2048→512, a
two-layer BERT encoder (8 heads, intermediate size 1024), masked mean pooling and
L2 normalization. It uses BERT's encoder directly, without additional vocabulary,
CLS or positional embedding layers. Columns masked for every observation are
removed before attention. Prefix extraction is frozen BF16 under the standard
pi0.5 config; retriever weights and similarity logits are FP32. This stage freezes
the independent retrieval snapshot, not a future policy training configuration.

A small run, inside a Slurm allocation after preparing the manifest and train-only
normalization above:

```bash
JAX_PLATFORMS=cpu .venv-ravla/bin/python scripts/rag/1_train_retriever.py \
  --manifest-path data/libero/rag/split.json \
  --norm-stats-path assets/rag/my_train_split \
  --dataset-ids my/libero \
  --dataset-paths /path/to/lerobot/dataset \
  --pretrained-model-path checkpoints/pi05_base_pytorch \
  --retriever-path checkpoints/rag/retriever/smoke \
  --num-trajs 1 --num-frames 2 --num-iterations 2 \
  --num-workers 0 --device cpu
```

For multiple datasets, pass their IDs and roots in corresponding order to
`--dataset-ids` and `--dataset-paths`. They must cover exactly the train dataset
IDs in the manifest. With sufficiently many tasks/demonstrations and an allocated
GPU, the original-style defaults are `--num-trajs 10 --num-frames 20
--num-iterations 750 --device cuda`. Batch size is 400 observations for that
configuration; use smaller counts when testing resources. Each selected episode
must contain at least `num_frames` frames.

The pretrained path supplies **pi05_base weights**; `--config-name pi05_libero`
only chooses the architecture/data configuration. `--device auto` selects CUDA
when available. `--num-workers` uses spawned CPU workers and bounded prefetching.
The script refuses nonempty output directories; it does not resume training.

Output files:

```text
retriever/
  config.json             # Architecture and checkpoint schema
  model.safetensors       # Retriever weights, not another VLA checkpoint
  metadata.json           # Base weights hash, preprocessing/config, artifact hashes and versions
  training_config.json    # CLI configuration
  norm_stats.json         # Train-only normalization, copied for memory construction
  split.json              # Exact train/evaluation episode selection
  metrics.jsonl           # Per-step loss, gradient norm, learning rate and batch size
  completed.json          # Completed steps, weight update, frozen checks and device/memory
```

The script preserves the base checkpoint's SHA-256 identity. Norm stats and split
hashes refer to the artifacts actually saved in the output directory. These
files are the inputs to the next `2_build_memory.py` unit.

## Script 2: build demonstration memory

The retriever must have finished training: the script requires `completed.json`
and the saved weights/config as well as their split/normalization metadata. It
rejects a different base checkpoint, model configuration, split, normalization,
column schema or unsupported preprocessing before loading the large snapshot.
The selected partition's dataset IDs/roots must be supplied exactly once.

As in original RA-VLA's `get_key_frames`, selection samples trajectories per task
with a seeded RNG, then takes frames `0, stride, 2*stride, ...`. Defaults are
**3 demos/task, stride 4**, with batch size 4. Every task in the selected partition
is covered. Train memory requires at least two support episodes per task so each
selected demonstration has another demonstration available during policy training.
The script writes the exact chosen IDs to `support.json`. Pass a previously saved
`--support-manifest-path /path/to/support.json` to reproduce an explicit selection;
that manifest supplies its own partition, stride, seed and episode IDs.

Train memory for the prepared fold (inside an allocation, after script 1 finishes):

```bash
RAVLA_DATASETS=/mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA/ra-vla-official-assets/ravla_code/ravla_code_no_model/datasets
JAX_PLATFORMS=cpu .venv-ravla/bin/python scripts/rag/2_build_memory.py \
  --retriever-path checkpoints/rag/retriever/gos_to_long \
  --memory-path data/rag/gos_to_long/train \
  --dataset-ids ravla/libero_spatial ravla/libero_object ravla/libero_goal \
  --dataset-paths "$RAVLA_DATASETS/libero_spatial" "$RAVLA_DATASETS/libero_object" "$RAVLA_DATASETS/libero_goal" \
  --partition train --device cuda
```

Held-out support memory uses the **same retriever, base snapshot and train stats**:

```bash
JAX_PLATFORMS=cpu .venv-ravla/bin/python scripts/rag/2_build_memory.py \
  --retriever-path checkpoints/rag/retriever/gos_to_long \
  --memory-path data/rag/gos_to_long/evaluation \
  --dataset-ids ravla/libero_10 \
  --dataset-paths "$RAVLA_DATASETS/libero_10" \
  --partition evaluation --device cuda
```

The manifest/norm paths default to the copies in the retriever directory. Optional
`--manifest-path`/`--norm-stats-path` must match those exact artifacts. No stats
are fitted in this script. Override `--pretrained-model-path` for a relocated
conversion of the identical base weights. CPU is supported with `--device cpu`.
`--num-workers 0` is the default; spawned workers can be enabled explicitly.

Each task gets a separate safe-tensor shard, and only one task's features are
accumulated in host RAM at a time. Native pre-LLM prefix values and masks are
retained, with masked positions zeroed. Each row stores a normalized retrieval key,
prefix embeddings, token mask, normalized action chunk `[10,32]`, action padding
mask and source IDs. Shard metadata records the raw dataset root, task instruction,
schema, selected episode lengths and source metadata hashes. `memory.json` is
written last as the completion marker; partial/nonempty outputs are not resumed
or overwritten.

```text
memory/
  memory.json                   # Version, identities, preprocessing, task index and hashes
  support.json                  # Exact selected demos, partition, seed and stride
  split.json                    # Full train/evaluation split
  norm_stats.json               # Unmodified train-only stats
  task_00000.safetensors         # keys, prefix_embeddings, token_mask, actions, action_mask
  task_00001.safetensors
  ...
```

For the standard pi0.5 prefix, each cached row is about 4 MB before filesystem
overhead. Full memories can occupy many GB. Check available disk space before a
full build. For a quick resource/integration run, use a fresh output path with
`--num-trajs-per-task 2 --frame-stride 1000` for train, and one demo/task for
evaluation. These sparse smoke artifacts are not the default experiment recipe.

### Load and retrieve

```python
from openpi.rag.data import EpisodeRef
from openpi.rag.memory import DemonstrationMemory

# expected_identity describes the current retriever/base/model/preprocessing/norm
# artifacts. Always supply it when attaching memory to a policy runtime.
memory = DemonstrationMemory.load(
    "data/rag/gos_to_long/train",
    expected_identity=expected_identity,
    expected_partition="train",
)
context = memory.retrieve(
    query_keys,                         # [B, key_dim], typically 512
    tasks=[("ravla/libero_goal", 0)],    # One dataset-local task identity per query
    k=1,
    exclude_episodes=[EpisodeRef("ravla/libero_goal", episode_id=12, task_id=0)],
)
```

Queries are cosine-normalized and search only their requested task. Train lookup
requires one explicit query episode per observation and excludes **all frames**
from that episode. Missing tasks or too few remaining candidates raise an error;
there is no fallback to another task/episode. Evaluation lookup can omit episode
exclusion. Equal-score results follow saved row order deterministically.

`context` is a `DemoContextBatch`: prefixes `[B,K,T,D]`, token masks `[B,K,T]`,
actions/action masks `[B,K,10,32]`, keys, scores and raw observation references.
Different task prefix lengths are right-padded and masked. It follows the query
device and supports `.to(device)`. Loading keeps only retrieval keys in host RAM;
retrieval reads just the selected prefix/action rows from the task shards.
Artifact/shard hashes are checked on load by default.

Cached prefix features belong to the **fixed retrieval snapshot**. If policy
vision/text embedding weights are fine-tuned, re-encode the selected raw frames
through that policy using `context.references` (dataset root, task/episode/frame
IDs and prompt). The source dataset must remain available and its recorded
metadata must match. Do not feed stale snapshot embeddings into changing policy
vision/text embeddings. Learned demo action/role/temporal embeddings are introduced
in the next model unit, rather than stored in these shards.

### Tests

```bash
JAX_PLATFORMS=cpu .venv-ravla/bin/python -m pytest src/openpi/rag -q -ra
```

The fixture checks cover seeded support selection, real LeRobot action chunks,
train-only stats reuse for held-out memory, feature/mask round trips, cosine top-K,
task/episode exclusion, padding, serialization and incompatible/corrupt artifacts.
To enable the real CLI smoke test as well, set `OPENPI_RAG_RETRIEVER_CHECKPOINT`
to a completed retriever directory and `OPENPI_RAG_LIBERO_DATASETS_ROOT` to the
four-suite root, then run
`pytest src/openpi/rag/memory_building_test.py::test_script2_with_real_checkpoint_and_libero`.
It builds sparse train/evaluation memories and exercises retrieval; it does not
measure task success or retrieval quality.

Local validation: the regression suite passed **83 tests** (3 manual tests skipped
in that run). The additional real CLI smoke passed on CPU with `pi05_base`, the
four local suites and the completed **2-step smoke retriever**. It produced 60
train entries across 30 tasks and 10 evaluation entries across 10 tasks at stride
1000. Copies and an audit report are available at
`data/rag/gos_to_long_memory_smoke/{train,evaluation,validation.json}`. Hashes,
task/episode filtering and cached-key recomputation passed; audited keys matched
exactly. Build the experiment memories separately with the completed full
retriever and the desired support recipe.

## Model unit: demo-prefix conditioning

`openpi.rag.ravla.RAPi05` wraps an independently loaded native `PI0Pytorch` policy.
It owns that policy without copying or freezing its weights. A converted base
checkpoint must be loaded into the native policy **before** wrapping it; the
wrapper's state dict uses the `policy.*` namespace plus the new demo modules.
Save the base model config and `DemoPrefixConfig` alongside future RA checkpoints.

```python
from openpi.rag.ravla import DemoPrefixConfig, RAPi05

# base_policy is a native PI0Pytorch loaded from the converted pi05_base weights.
model = RAPi05(base_policy, DemoPrefixConfig(max_demos=1)).to(device)
context = memory.retrieve(
    query_keys,
    tasks=query_tasks,
    exclude_episodes=query_episodes,  # Required for train memory.
).to(device)

model.train()
elementwise_loss = model(batch.observation, batch.actions, context=context)
# Native Gaussian flow-matching MSE, with the dataset's valid action mask.
loss = (elementwise_loss * batch.action_mask).sum() / batch.action_mask.sum()

model.eval()
actions = model.sample_actions(
    batch.actions.device, batch.observation, context=context, num_steps=10,
)
```

For each demo the prefix contains its image/text embeddings followed by action
tokens; all demo segments precede the current image/text prefix. The new modules
are an action projection `32 → policy prefix width` (2048 for standard pi0.5),
learned action-time embeddings, three role embeddings (demo observation, demo
action, current observation), and a learned demo-segment embedding. `max_demos`
defaults to 1 and bounds K. The native action expert and joint-attention layers
are reused. Prefix tokens attend bidirectionally; the noisy-action suffix reads
the prefix while prefix tokens do not read the suffix.

The wrapper consumes `DemoContextBatch` directly; it does not invoke the retriever
or memory loader. It keeps the entire demo token sequence, independent of prompt
token limits. Invalid prefix tokens, invalid action dimensions and padded action
timesteps are masked before projection/attention; even NaN payloads in masked
positions are ignored. Extra fully padded demos do not affect valid predictions.
Finite checks apply to valid demo values. All model payload tensors must be on
the same device. Newly initialized modules start in FP32 and are cast at token
boundaries to match a BF16 backbone.

`context=None` delegates training loss and eager sampling to the original native
methods. The wrapper bypasses the base constructor's compiled sampling attribute;
compilation is left to a later integration layer. `forward()` follows native
training preprocessing (`train=True`), including its image augmentations.
For deterministic diagnostic forwards, use `predict_velocity(..., train=False)`.
The wrapper's own forward keeps Gaussian flow matching. The RA objective helpers
below add retrieved-action initialization and adherence loss.

Useful lower-level APIs are `encode_prefix`, `velocity_from_prefix`, `build_cache`
and `velocity_from_cache`. In eval mode, `build_cache` computes prefix K/V once;
cached denoising uses the unchanged native suffix path and checks that cache length
does not grow. Position IDs count valid tokens, consistently between joint and
cached forwards, including unequal padding across batch rows.

Freeze settings remain a trainer decision. Tests freeze PaliGemma with
`model.policy.paligemma_with_expert.paligemma.requires_grad_(requires_grad=False)`
and verify that gradients still pass through its computations to demo actions,
roles, temporal/segment embeddings and live demo prefix tensors. There is no
`no_grad`/detach around the joint transformer in the training path. Cache creation
and action sampling are inference-only; the wrapper preserves the independent
frozen retrieval encoder workflow.

If policy vision/text embedding weights change, re-encode raw demo references
using the current policy before supplying context. Fixed-snapshot memory prefixes
remain suitable for retrieval, while their policy use requires matching weights.

CPU checks run actual patched Gemma layers and the native two-expert attention
implementation at small dimensions, with a tiny vision encoder. They cover
no-context loss/sampling parity, masks/padded K, live/frozen-backbone gradients,
BF16 input handling, joint/cached velocity parity, immutable caches, Gaussian
Euler sampling, state-dict round trip and LeRobot → memory → retrieval → policy.

```bash
JAX_PLATFORMS=cpu .venv-ravla/bin/python -m pytest src/openpi/rag/ravla_test.py -q -ra
```

A separate manual test requires an allocated GPU and the real artifacts:

```bash
JAX_PLATFORMS=cpu \
OPENPI_PI05_TORCH_CHECKPOINT=/mnt/data/vhoangth2/repos/openpi/checkpoints/pi05_base_pytorch \
OPENPI_RAG_MEMORY_PATH=/mnt/data/vhoangth2/repos/openpi/data/rag/gos_to_long/train \
.venv-ravla/bin/python -m pytest \
  src/openpi/rag/ravla_test.py::test_real_pi05_memory_prefix_gpu_smoke -q -ra
```

That test checks a real-memory forward/backward, frozen-VLM gradients, BF16
joint/cache agreement and short sampling. It is skipped in CPU-only allocations.
It also compares no-context sampling exactly against the native baseline and
checks prefix K/V contents remain unchanged across denoising calls.

The full-weight smoke **passed on H100 80 GB in allocation 71656**, using real
`pi05_base` weights and a context from the built train memory (synthetic current
query observations). Batch 1 / K=1 uses 1,946 physical prefix tokens; peak
PyTorch allocation was about 14.61 GiB. All four new module groups had finite,
nonzero gradients while frozen PaliGemma parameters had no gradients. This is an
execution/gradient check, rather than a policy-quality evaluation.

Native BF16 joint/cached attention is not bit-exact: normalized RMSE was 0.643%
with demos and 0.624% for the native baseline, with max absolute errors 0.0592
and 0.0392. The BF16 test therefore bounds normalized RMSE below 1% and records
the baseline control. A full-width FP32 oracle disables TF32 and checks
`atol=rtol=1e-4`; measured max error was 9.78e-6. Runtime model code was unchanged
during this investigation. Reports and the successful pytest log are saved at
`data/rag/pi05_prefix_smoke_71656/`.

```python
from openpi.rag.retriever import ActionAwareRetriever

retriever = ActionAwareRetriever.from_pretrained("checkpoints/rag/retriever/smoke", device="cuda")
keys = retriever(prefix)  # prefix and retriever must be on the same device
```

## RA objective and retrieved initialization

Use `compute_ra_loss` and `sample_ra_actions` for the full RA method. The existing
`RAPi05.forward`/`sample_actions` interfaces keep their Gaussian behavior for the
prefix-only baseline. Script 3 will connect the RA objective helpers to a trainer.

```python
import random
from openpi.rag.objectives import RAObjectiveConfig, compute_ra_loss, sample_ra_actions

objective = RAObjectiveConfig(
    prefix_conditioning=True,
    retrieved_initialization=True,
    adherence=True,
    margin=0.01,
    adherence_weight=0.1,
)
model.train()
result = compute_ra_loss(
    model, batch.observation, batch.actions, batch.action_mask, context,
    config=objective, rng=random.Random(0),
)
result.loss.backward()
metrics = result.metrics()  # loss, mse_loss, margin_loss, irrelevant_mse

model.eval()
actions = sample_ra_actions(
    model, batch.actions.device, batch.observation, context,
    config=objective, num_steps=10,
)
```

In a trainer, keep one RNG instance across steps and checkpoint its state. The
example creates an RNG for a single call. The mask in `compute_ra_loss` is the
query's valid action/time mask. Online sampling does not need query future actions
or their padding mask: it infers physical action dimensions from the demos.

### Flow and masks

The source `b` is a coordinate-wise mean over **valid** retrieved action entries.
An uncovered valid query entry uses Gaussian fallback; invalid query entries are
zero. Invalid target entries are canonicalized to zero before interpolation.
The retrieved prior is constant for differentiation, while the same demo actions
remain inputs to the learned prefix action projection.

Keep pi0.5's native time direction:

```text
x_t = t*b + (1-t)*a
target_velocity = b-a
t=1: source b; t=0: target a; Euler dt=-1/num_steps
```

With retrieved initialization, optional `noise` supplies fallback for entries
uncovered by all demos. With Gaussian initialization, it is the native flow source.
`retrieved_action_source` exposes the source and its coverage mask for inspection.
Inference can accept an explicit action mask when validity is known independently
of query futures; otherwise it extends the demo action-dimension mask over H.

### Adherence and negatives

Relevant and irrelevant predictions share one preprocessed/encoded current prefix,
the same state, source, noisy actions, timestep and target. `RAPi05.condition_prefix`
attaches each demo context to that common prefix without modifying it. Only demo
conditioning changes between branches. Both MSE terms retain gradients:

```text
L_rel[i]   = mean((v_rel - target)^2 over valid positions of example i)
L_irrel[i] = mean((v_irrel - target)^2 over the same positions)
L = mean(L_rel) + weight * mean(relu(margin + L_rel - L_irrel))
```

Per-example normalization gives equal weight to examples with different terminal
padding. Original RA-VLA uses a global valid-position mean for its base MSE;
these coincide when valid counts match. Invalid NaN payloads are masked before
squaring. Empty target masks or non-finite valid entries raise an error.

`sample_negative_context` chooses another complete context, preferring a different
dataset-local task. It selects observations, actions, masks, keys, scores and source
references together. Distinct same-task contexts are a fallback. Source references
are required for adherence, and fully padded demos are ignored for context identity.
Identical demo sets cannot be negatives. A singleton or duplicate-only batch needs
an explicit `negative_context` (one context per query) or an external `negative_pool`.
There is no self-pair fallback. Explicit negatives must also be distinct.

The defaults `margin=0.01`, `adherence_weight=0.1` follow original RA-VLA script 3.
The margin still needs validation for pi0.5's quantile-normalized loss scale.
Adherence requires prefix conditioning; setting adherence off or weight zero skips
the irrelevant forward and permits singleton batches. The flags support these
ablations:

| Variant | Prefix | Retrieved source | Adherence |
| --- | --- | --- | --- |
| Gaussian baseline | false | false | false |
| Prefix only | true | false | false |
| Retrieved source only | false | true | false |
| Prefix + retrieved source | true | true | false |
| Full RA | true | true | true |

`RALossOutput` returns scalar losses, per-example relevant/irrelevant MSE, source,
`x_t`, target velocity, timestep, source coverage and negative-pool row indices.
Its `.metrics()` method returns detached Python scalars. Configure/save
`RAObjectiveConfig` separately from the architecture's `DemoPrefixConfig`.

### Verification

The objective unit adds **17 CPU tests** for flow endpoints/sign, mask-aware means,
Gaussian fallback, paired negatives, singleton/pool handling, shared branch inputs,
active/inactive hinge gradients, padding and ablations. Full RAG regression:
**114 passed, 5 manual tests skipped**.

The real GPU smoke passed in allocation 71656 on H100 80 GB, using `pi05_base`, the
750-step retriever, full train memory and two real LIBERO queries. It verifies
relevant/irrelevant gradient coefficients, frozen-VLM gradients, finite projection
gradients and action sampling starting at the exact training source. Peak allocated
VRAM was about **37.08 GiB** for this two-branch, batch-2 backward probe. It uses
margin **100 only to force an active hinge in the gradient test**; the default
margin remains 0.01. Reports are at `data/rag/pi05_objectives_smoke_71656/`.
That objective test predates the stage-3 trainer below and does not evaluate task success.

```bash
JAX_PLATFORMS=cpu \
OPENPI_PI05_TORCH_CHECKPOINT="$PWD/checkpoints/pi05_base_pytorch" \
OPENPI_RAG_MEMORY_PATH="$PWD/data/rag/gos_to_long/train" \
OPENPI_RAG_RETRIEVER_CHECKPOINT="$PWD/checkpoints/rag/retriever/gos_to_long" \
.venv-ravla/bin/python -m pytest \
  src/openpi/rag/objectives_test.py::test_real_ra_objective_gpu_smoke -q -ra
```

## Stage 3: train the RA policy

The trainer inherits optimizer and learning-rate settings directly from the
selected OpenPI SFT config (`--config-name pi05_libero` by default), while keeping
the RA objective and an **epoch-based** data budget. For `pi05_libero`, this means:

| Setting | Inherited value |
| --- | --- |
| Peak/end LR | `5e-5` / `5e-5` |
| Warmup / schedule decay steps | `10000` / `1000000` |
| AdamW betas / epsilon | `(0.9, 0.95)` / `1e-8` |
| Weight decay / global gradient clipping | `1e-10` / `1.0` |
| Seed | `42` |

The LR warms up from `peak_lr / (warmup_steps + 1)`, then stays constant for this
config because peak and end values are equal. The full OpenPI cosine formula is
retained for configs with unequal endpoints; it is not rescaled to the RA run's
epoch budget. EMA stays disabled, matching the upstream **PyTorch** SFT trainer;
the source config's JAX EMA value `0.999` is recorded but is not silently applied.

Intentional run choices are `--num-epochs 3` (use 4 for four passes), a hardware
microbatch, and optional gradient accumulation. Default microbatch is 16 and
accumulation is **1**; there is no fixed effective-batch-32 requirement and the
source config's batch 256 / 30000-step budget is not imported. `--batch-size`
counts query observations; each query also uses relevant and irrelevant demos.
Training defaults to `full_ft`, is eager, and uses native gradient checkpointing.
Margin `0.01` and adherence weight `0.1` remain RA-specific settings.

```bash
RAVLA_DATASETS=/mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA/ra-vla-official-assets/ravla_code/ravla_code_no_model/datasets
JAX_PLATFORMS=cpu .venv-ravla/bin/python scripts/rag/3_train_ravla.py \
  --retriever-path checkpoints/rag/retriever/gos_to_long \
  --memory-path data/rag/gos_to_long/train \
  --pretrained-model-path checkpoints/pi05_base_pytorch \
  --vla-path checkpoints/rag/vla/gos_to_long_sft_fullft \
  --dataset-ids ravla/libero_spatial ravla/libero_object ravla/libero_goal \
  --dataset-paths "$RAVLA_DATASETS/libero_spatial" "$RAVLA_DATASETS/libero_object" "$RAVLA_DATASETS/libero_goal" \
  --profile full_ft \
  --batch-size 16 --gradient-accumulation 1 \
  --num-epochs 3 --num-workers 2 \
  --gpu-memory-limit-gib 58 \
  --save-interval 10000
```

Use an allocated GPU for real training. This command runs the complete recipe;
the implementation smoke tests use only a few updates. Adjust the microbatch to
the measured GPU budget. Each full-FT checkpoint is about 20 GiB and this trainer
keeps all saved steps; the example saves every 10000 updates to limit disk usage.
The allocator cap leaves additional space for CUDA context/workspaces; it is not
an exact reservation of the process's entire GPU footprint. It can be changed on
resume without changing the optimization recipe.

Two explicit profiles apply PyTorch `requires_grad` settings:

| Profile | Policy parameters | Demo observations |
| --- | --- | --- |
| `frozen_vlm` | Freeze the complete PaliGemma VLM, including SigLIP, projector, text embeddings and language layers; train the action expert, native action/time projections and new demo modules | Use the fixed cached pre-LLM prefixes |
| `full_ft` (default) | Fine-tune the policy backbone and action/demo modules | Resolve raw episode/frame references and encode through the current policy, retaining gradients |

Both profiles use a separate **fixed base encoder and frozen retriever** for
lookup. On resume this encoder is copied from the original base checkpoint
before actor weights are restored. A full-fine-tuned actor never supplies keys
to a memory built with the base snapshot. Raw demo observations have no random
image augmentation; each query is augmented/encoded once and shared by the two
loss branches. Negative contexts prefer different tasks within the microbatch;
singleton or single-task microbatches use a random other-task memory context.
A corpus containing only one task needs distinct in-batch contexts for adherence.
Positive lookup excludes every frame of the query episode.

Epochs shuffle all train frames and drop the last incomplete effective batch.
The budget is `num_epochs * floor(num_train_frames / (batch_size * accumulation))`.
For this split, batch 16 / accumulation 1 / three epochs gives **32247** updates;
changing the microbatch changes the update count while retaining three data passes.
Set `--num-steps N` to override the epoch budget. `--stop-after-steps N` stops at
absolute step N **while keeping the original planned budget/SFT schedule**;
it is useful for a short run followed by resume. For example, pass
`--num-steps 100 --stop-after-steps 2` initially, then use the same arguments with
`--resume` and omit `--stop-after-steps` to continue to step 100. The batch size,
accumulation, planned steps, profile, objective, seed and source identities must
match. Optimizer betas/epsilon and the complete resolved schedule are also checked.
Worker count and print/save intervals may change. The trainer logs fractional epoch
progress alongside optimizer steps.

`--learning-rate`, `--weight-decay`, `--max-norm`, `--warmup-steps` and `--seed`
default to inheritance, and can be overridden explicitly. A peak-LR override
scales the end LR by the same factor to preserve the SFT endpoint ratio. Warmup is
never silently shortened: a run ending before warmup finishes emits a warning.
With short test budgets, `--warmup-steps` can be overridden deliberately; normal
epoch runs keep the SFT value. Remove old explicit `--learning-rate 2e-4` flags
when selecting the new defaults.

Resolved arguments are saved in `training_config.json`; `optimization_config.json`
records the exact inherited optimizer/schedule and the source SFT batch/step/EMA
values. The resolved recipe is embedded in every checkpoint's resume contract.
Checkpoints from the earlier RA-VLA-style recipe remain usable for serving, but
cannot be resumed with these different optimization settings.

Every optimizer step appends `metrics.jsonl` with total/MSE/margin losses, learning
rate, gradient norm, timing, query IDs and both demo IDs. INFO output prints the
first update, every `--print-interval` updates (default 20), and the last update.
This version uses local logs and supports one CPU/GPU device; distributed
training, compilation and W&B integration are separate follow-ups.

Checkpoint directories `step_00001000/` contain:

- `model.safetensors`: the entire `RAPi05` state, including the native policy and new modules.
- `config.json`: RA architecture, native model config, prefix config, objective and profile.
- `training_state.pt`: optimizer, scheduler, global step, Python/NumPy/Torch/CUDA RNGs and negative-sampling RNG.
- `training_config.json`, `norm_stats.json`, and `split.json`.
- `checkpoint.json`: hashes for those artifacts and the base/retriever/memory/data contract.

The large memory and retrieval weights are referenced by path and SHA-256 rather
than copied per checkpoint. Preserve these source artifacts for resume/serving.
Checkpoints are written in a temporary directory and renamed only after all
files and hashes are complete. Save happens at optimizer boundaries, every
`--save-interval` updates (default 1000) and at the last requested update.
`latest.json` points to the latest saved checkpoint; resume finds completed step
directories and ignores temporary directories. Existing runs require `--resume`.
Uncheckpointed metric records are archived and trimmed on resume, so steps do not
duplicate in the active log. `progress.json` records the latest invocation;
`completed.json` is written only after the entire planned budget has finished.

Source hashes, the train-only memory partition, episode exclusion capacity,
normalization and architecture are checked before loading the large policy.
Memory shard hashes are verified by default; `--no-verify-memory-hashes` skips
the expensive shard rehash only when deliberately reusing trusted local assets.

### Trainer verification

The trainer adds **15 tests** using real patched tiny Gemma models and a local
LeRobot dataset/retriever/memory. They check both freeze profiles, live demo
gradients, checkpoint output parity, corrupted/incompatible artifacts, singleton
negatives, output protection, and interrupted logs/checkpoints. An uninterrupted
four-step run and a two-step stop/resume match **exactly** in weights and all
nontiming metrics for both profiles. The frozen-profile resume also changes from
one spawned data worker to zero workers. Full RAG regression: **129 passed,
5 manual tests skipped**; the trainer tests were rerun after final changes.

Real GPU CLI smoke tests passed on H100 80 GB in allocation 71656, using the
original converted `pi05_base`, the completed 750-step retriever, full train memory
and real LIBERO data:

| Profile | Updates | Microbatch / accumulation | Peak allocated VRAM |
| --- | --- | --- | --- |
| `frozen_vlm` | 1 update, save, new process resumes to step 2 | 1 / 1 | 12.94 GiB |
| `full_ft` | 1 update, including live positive/negative demo encoding | 1 / 1 | 33.99 GiB |

These numbers include the fixed retrieval encoder and both adherence branches.
They do not measure a full epoch recipe or task success.
Both runs have finite loss/gradients, active adherence margins with the default
`0.01` margin, changed action/demo weights and unchanged retrieval components.
An audit of saved tensors confirms all 603 VLM tensors stay identical to base in
the frozen run; the full-fine-tune run changes vision, projector, text embeddings
and language-layer weights. Checkpoint hashes and optimizer/scheduler step counters
also pass verification, and base/retriever source weight hashes remain unchanged.
Reports and logs are at `data/rag/pi05_training_smoke_71656/`; smoke checkpoints
are at `checkpoints/rag/vla/gos_to_long_smoke_{frozen,full}_71656/`.
Full-fine-tune resume exactness was tested on the deterministic CPU fixture;
the real GPU resume smoke uses the frozen profile.

### SFT-recipe update and GPU batch selection

The subsequent SFT alignment adds 10 training checks (25 trainer tests total),
including LR parity with the actual OpenPI/Optax schedule, inherited AdamW
settings, 3/4-epoch budgets, schedule/optimizer mismatch rejection and the GPU
allocator cap. Full regression: **157 passed / 6 manual tests skipped**.
The final batch-default/CLI/memory-limit checks were also rerun after selecting 16.

### Gaussian initialization with retrieval conditioning

For the Gaussian-init experiment, set
`--objective.no-retrieved-initialization`. Retrieval still selects top-1; retrieved
observations and actions still condition the prefix, and adherence remains
enabled with margin `0.01` / weight `0.1`. Only the flow source changes: training
uses `x_t = t * noise + (1 - t) * action`, target `noise - action`, and inference
starts from Gaussian noise. Demo actions are not copied into the initial action
state. The saved objective is loaded automatically by stage 4, so serving the new
checkpoint also uses Gaussian initialization without an additional serving flag.

Start a **fresh run from pi05-base**, using the same SFT optimizer/schedule,
batch 16, accumulation 1, and three-epoch budget (**32247 updates**):

```bash
RAVLA_DATASETS=/mnt/data/vhoangth2/repos/Isaac-GR00T-RA-VLA/ra-vla-official-assets/ravla_code/ravla_code_no_model/datasets
JAX_PLATFORMS=cpu .venv-ravla/bin/python -u scripts/rag/3_train_ravla.py \
  --retriever-path checkpoints/rag/retriever/gos_to_long \
  --memory-path data/rag/gos_to_long/train \
  --pretrained-model-path checkpoints/pi05_base_pytorch \
  --vla-path checkpoints/rag/vla/gos_to_long_sft_fullft_gaussian_init \
  --dataset-ids ravla/libero_spatial ravla/libero_object ravla/libero_goal \
  --dataset-paths "$RAVLA_DATASETS/libero_spatial" "$RAVLA_DATASETS/libero_object" "$RAVLA_DATASETS/libero_goal" \
  --profile full_ft --batch-size 16 --gradient-accumulation 1 \
  --num-epochs 3 --num-workers 2 --device cuda \
  --gpu-memory-limit-gib 58 --save-interval 10000 \
  --objective.no-retrieved-initialization
```

Run inside the allocated GPU shell, or prefix the Python command with
`srun --jobid=YOUR_JOB_ID --overlap --ntasks=1 --cpus-per-task=8 --mem=60G`.
The startup log prints `initialization=gaussian`, `prefix_conditioning=True`, and
`adherence=True`; `training_config.json`, checkpoint contracts, and `progress.json`
also record the objective. Loss is printed every 20 updates (including the first)
and written every update to `<vla-path>/metrics.jsonl`. Add `--resume` only when
continuing this same Gaussian run. A checkpoint trained with retrieved init has
a different objective contract and cannot be resumed under Gaussian init.

Validation on allocation 72151 (H100 80 GB): **70 tests passed / 2 manual tests
skipped**, including Gaussian training/sampling, checkpoint objective persistence,
and serving a Gaussian checkpoint with live retrieved-prefix conditioning. A
real-weight `full_ft` smoke run completed **3 warmup optimizer updates at batch
16 / accumulation 1** with the full training memory, default adherence settings,
and the unchanged three-epoch/SFT schedule. Peak Torch memory was **39.28 GiB
allocated / 45.35 GiB reserved**. Actor/demo parameters updated, VLM gradients
were present, and retrieval weights stayed fixed without gradients. This checks
the pipeline, not convergence or LIBERO success. The smoke checkpoint is
`checkpoints/rag/vla/gos_to_long_gaussian_smoke_72151/step_00000003`; report:
`data/rag/pi05_gaussian_smoke_72151/validation.json`.

### Earlier retrieved-init GPU probes

Real `full_ft` probes in allocation 71767 (H100 80 GB, 8 CPUs, 64 GiB RAM) used
the unchanged SFT warmup, original base, 750-step retriever, full train memory,
four optimizer updates and accumulation 1. Each last update deliberately used
independent other-task negative demos for the entire microbatch, exercising the
higher-memory path normally needed by single-task microbatches.

| Microbatch | Peak allocated | Peak reserved | NVIDIA process peak | Approx. queries/s |
| --- | --- | --- | --- | --- |
| 2 | 33.99 GiB | 34.25 GiB | Not sampled | 1.67 |
| 4 | 33.99 GiB | 35.18 GiB | 35.93 GiB | 2.38 |
| 8 | 34.01 GiB | 37.46 GiB | 38.21 GiB | 2.54 |
| **16** | **39.31 GiB** | **45.35 GiB** | **46.09 GiB** | **2.93** |

Batch **16** was selected by the user to leave room for evaluation; the batch-24
probe was cancelled before its training updates. The allocator was capped at
58 GiB throughout. Throughput is from two post-initialization normal updates per
probe, excluding checkpoint writing and the final stress update; it is a short
measurement rather than a long-run throughput guarantee. These four warmup updates
do not test convergence, peak-LR stability or LIBERO success rate.

Reports/logs: `data/rag/pi05_sft_probe_71767/validation.json`. Probe checkpoints
are named `checkpoints/rag/vla/gos_to_long_sft_probe_b{2,4,8,16}_71767/` and are
for pipeline/performance checks. Start the actual experiment in a fresh output
directory using the command above. With batch 16, three epochs give **32247**
updates; `--num-epochs 4` gives **42996**, keeping the same SFT LR schedule.

## Stage 4: serve an RA checkpoint

The loader uses the saved RA architecture/objective/profile, the checkpoint's
train-only normalization, and matching base/retriever/memory identities. A plain
vanilla `model.safetensors` is rejected. `--checkpoint-path` accepts either an
individual `step_XXXXXXXX/` directory or a training run directory with an atomic
`latest.json` pointer. Loading a run selects that checkpoint once; a running server
does not automatically switch weights when training publishes a newer step.

For example, **inside an allocated GPU compute shell**, after a real training
checkpoint has been saved:

```bash
cd /mnt/data/vhoangth2/repos/openpi
JAX_PLATFORMS=cpu .venv-ravla/bin/python scripts/rag/4_serve_ravla.py \
  --checkpoint-path checkpoints/rag/vla/gos_to_long_sft_fullft \
  --pretrained-model-path checkpoints/pi05_base_pytorch \
  --retriever-path checkpoints/rag/retriever/gos_to_long \
  --memory-path data/rag/gos_to_long/evaluation \
  --partition evaluation \
  --device cuda \
  --k 1 --denoising-steps 10 \
  --host 0.0.0.0 --port 8000
```

If your allocation shell is still on the login node, launch that Python command
through `srun --jobid="$SLURM_JOB_ID" --overlap` with CPU/RAM requests fitting
the allocation. `--device cpu` is also available. Production-size serving has
not yet been smoke-tested in this unit; the CPU validation below uses small models.
No additional packages or Transformers patch changes are required.

Use the **evaluation** memory for held-out rollouts, with the original training
retriever and base snapshot. Its index/support may differ from the train memory;
the base, retriever, normalization, split, preprocessing and architecture identities
must match. The loader checks checkpoint artifact hashes (including the optimizer
file, without unpickling it), retriever hashes and memory shards before loading
the large actor. Keep the completed step directory's artifacts together.

Profile handling follows the checkpoint:

- `frozen_vlm`: use the memory's cached demo prefixes. On load, verify that the
  actor's vision/projector/text embeddings still match the original snapshot.
- `full_ft`: validate raw dataset roots/metadata recorded in memory and re-encode
  the selected demo observations through the loaded actor. A bounded cache stores
  CPU observations, not stale prefixes. Raw demo datasets must remain available
  at their recorded locations. No global frame index is substituted for the
  recorded episode-local frame ID.

Lookup always uses an independent encoder copied from the **original base before
actor weights are restored**, plus the frozen retriever. All serving modules are
frozen and in eval mode. Inference follows the objective flags saved with the
checkpoint; adherence is a training loss and has no extra inference branch.
Sampling is eager. `--k` defaults to the checkpoint's trained demo count and cannot
exceed its prefix capacity; denoising defaults to pi05's 10 steps.

### Client observations and task identity

The standard OpenPI client and LIBERO evaluator request format is retained:

```python
from openpi_client.websocket_client_policy import WebsocketClientPolicy

client = WebsocketClientPolicy(host="worker-0", port=8000)
metadata = client.get_server_metadata()
result = client.infer({
    "observation/state": state,             # raw [8] simulator state
    "observation/image": image,             # RGB uint8 HWC or float [0,1] CHW
    "observation/wrist_image": wrist_image,
    "prompt": task_description,
})
actions = result["actions"]                 # [10, 7] for pi05_libero
```

Images may be HWC or CHW; floats must lie in `[0,1]`, integers must be uint8.
Keep the existing LIBERO client's camera rotation/resize convention; the server
does not rotate images again. It reuses OpenPI's LIBERO transforms, quantile
normalization, tokenizer, resizing, padding and output transforms. The returned
seven actions are unnormalized simulator deltas with the canonical OpenPI gripper
convention; there is no second `1-2*x` conversion at inference. Future actions or
labels in an input dictionary are never forwarded to the query model.

By default, the instruction is matched to the memory's task catalog after case
and whitespace normalization. There is **no fuzzy matching or template parsing**.
Unknown/ambiguous instructions fail. Alternatively provide explicit task metadata:

```python
observation["task"] = {"dataset_id": "ravla/libero_10", "task_id": task_id}
```

Use the namespaced IDs advertised in `metadata["tasks"]`; a benchmark's numeric
index should not be assumed to be the dataset task ID. If a prompt is also
provided, it must agree with that task. If omitted, the canonical task instruction
is supplied. `--default-prompt` is a fallback for requests with neither prompt nor
explicit task and is validated against the catalog at startup.

`--partition train` is intended for offline train-memory diagnostics: each request
must also supply the **actual query source** `task.episode_id`, and retrieval
excludes the complete episode. Online held-out rollouts use evaluation memory and
need no dataset episode ID. Task IDs are always local to their dataset namespace.

### Responses, reproducibility and verification

Every response contains `actions` and `policy_timing` with preprocessing,
retrieval, live-demo encoding, sampling, postprocessing and total milliseconds.
CUDA phase timings synchronize the device. The existing WebSocket server adds
`server_timing`. `--debug-retrieval` additionally returns/logs selected source IDs
and cosine scores. Connection metadata includes the checkpoint, profile, step,
objective flags, memory identity/partition, task catalog, K and action shape.
`--server-id` adds a label to the handshake metadata.

Each call builds a fresh prefix/KV cache. The local policy serializes calls and
uses a private seeded Torch generator, so model loading or another policy's RNG
does not affect source fallback noise. Local `policy.reset()` resets that
generator; the existing WebSocket client's `reset()` does not send a reset RPC.
For direct debugging, `policy.infer(obs, noise=array)` accepts normalized noise of
shape `[horizon,32]`; this keyword is not part of the WebSocket request schema.

CPU serving tests use the actual patched tiny Gemma two-expert model, a trained
retriever, a stage-3 checkpoint and disjoint held-out LeRobot memory. They check
both profiles, training/inference preprocessing parity, output unnormalization,
live actor demo encodings, fixed retrieval, task ambiguity, episode exclusion,
interleaved request cache isolation, corrupted artifacts and actual WebSocket
client/server round-trips including `/healthz`. On 2026-12-28 in allocation 71774
(4 CPUs, 32 GiB RAM), **18 serving tests passed**; full RAG regression was
**147 passed / 6 manual tests skipped**. Reports are at
`data/rag/pi05_serving_cpu_71774/validation.json`. Run in the CPU allocation:

```bash
srun --jobid=71774 --overlap --ntasks=1 --cpus-per-task=4 --mem=32G \
  --chdir=/mnt/data/vhoangth2/repos/openpi \
  env CUDA_VISIBLE_DEVICES= JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \
      MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .venv-ravla/bin/python -m pytest src/openpi/rag/policy_test.py -m 'not manual' -q
```

When a GPU allocation is available, the real-checkpoint inference smoke is ready
to run explicitly (the checkpoint can also be an earlier completed smoke run):

```bash
JAX_PLATFORMS=cpu \
OPENPI_PI05_TORCH_CHECKPOINT="$PWD/checkpoints/pi05_base_pytorch" \
OPENPI_RAG_RETRIEVER_CHECKPOINT="$PWD/checkpoints/rag/retriever/gos_to_long" \
OPENPI_RAG_SERVING_MEMORY_PATH="$PWD/data/rag/gos_to_long/evaluation" \
OPENPI_RAG_POLICY_CHECKPOINT="$PWD/checkpoints/rag/vla/gos_to_long_fullft" \
OPENPI_RAG_SERVING_DEVICE=cuda \
OPENPI_RAG_SERVING_REPORT="$PWD/data/rag/pi05_serving_gpu/validation.json" \
.venv-ravla/bin/python -m pytest \
  src/openpi/rag/policy_test.py::test_real_checkpoint_serving_smoke -q -ra
```

That smoke selects a held-out query episode outside the support set and checks
finite `[horizon,7]` output, repeatability after local RNG reset, retrieved task/source
IDs and frozen serving parameters. It does not measure LIBERO task success.

## Checks

CPU tests use small models and an actual locally created LeRobot dataset without
downloading weights. The native-Gemma adapter tests require the pinned Transformers
patches described above:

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

To include the script-1 smoke test with real base weights, run the full RAG suite:

```bash
OPENPI_PI05_TORCH_CHECKPOINT="$PWD/checkpoints/pi05_base_pytorch" JAX_PLATFORMS=cpu \
  .venv-ravla/bin/python -m pytest src/openpi/rag -q
```

This adds a two-update invocation of the actual CLI on a small LeRobot fixture,
using default retriever dimensions. It verifies retriever weight updates,
frozen base weights, saved artifacts and loading the trained retriever. It uses
CUDA when allocated, otherwise CPU; it does not measure LIBERO task success.
DTW/training unit tests are skipped when the optional `rag` group is absent.

Verified on 2026-12-27 with Python 3.11.15, PyTorch 2.7.1, patched Transformers
4.53.2, dtaidistance 2.5.1 and the converted `pi05_base` checkpoint:

- Full suite: **56 tests passed** on H100 80 GB / 8 CPU / 64 GB RAM, including
  exact real-weight prefix parity and the two-update GPU CLI smoke test.
- An additional CLI smoke run with the default **2 spawned DataLoader workers**
  passed. The retriever's projection changed; the base snapshot stayed frozen
  without gradients; checkpoint loading and artifact hashes were validated.
- Ruff check/format, `uv pip check` and `uv lock --check` passed. Existing package
  versions and all five Transformers patches were preserved.

These are implementation checks on synthetic LeRobot demonstrations with real
encoder weights, not a full retriever training run or a LIBERO success benchmark.
