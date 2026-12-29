# Dataset retrieval explorer

Unit 1 adapts RA-VLA's `precompute_retrieval.py`, `retrieval_viewer.py`, and
`retrieval_viewer_data.py` workflow to **dataset queries**. It does not inspect
simulator videos or DTW training pairs. The original frozen pi05-base encoder
and completed retriever generate diagnostics; no RA actor checkpoint is needed.

The CPU UI shows both query/demo cameras, cosine scores, top-1/top-2 score gap,
source changes over time, original episode/frame IDs, normalized 10-step demo
actions, and an optional query-ground-truth comparison. Diagnostic top-K does not
change policy K=1. The cosine score gap is separate from adherence margin loss.

## Export snapshots

Run in an allocated GPU step (CPU is supported but slower):

```bash
cd /mnt/data/vhoangth2/repos/openpi
srun --jobid=71767 --overlap --ntasks=1 --cpus-per-task=2 --mem=24G \
  env JAX_PLATFORMS=cpu OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  .venv-ravla/bin/python -u scripts/rag/precompute_retrieval.py \
  --pretrained-model-path checkpoints/pi05_base_pytorch \
  --retriever-path checkpoints/rag/retriever/gos_to_long \
  --memory-path data/rag/gos_to_long/evaluation \
  --output-dir data/rag/retrieval_cache/gos_to_long_evaluation \
  --top-k 10 --frame-stride 5 --device cuda
```

Defaults export one non-support episode **per task**, every fifth frame, at
batch size 1. Roots, instructions, model config, split and train-only norm stats
come from memory. No new dataset download is needed. Select
`data/rag/gos_to_long/train` instead for training-task diagnostics.

Useful options to append:

- `--task-ids 0 1 --max-queries-per-episode 3`: small smoke export.
- `--dataset-ids ravla/libero_10 --episode-ids 0`: explicit dataset/episode.
  Episode/task IDs are local to the dataset namespace.
- `--max-episodes-per-task 3`: up to three matching episodes per task, after
  filters. Explicit episode IDs must survive the filters and limits.
- `--include-support-queries`: allow support episodes as queries. The complete
  query episode is always excluded from candidates, in both partitions.
- `--batch-size 4`: faster batched encoding. Batch size is part of the cache
  signature, since it can affect numerically close rankings.
- `--gpu-memory-limit-gib 8`: default per-process Torch allocator cap. CUDA context
  memory is additional. It does not reserve memory or affect other processes.
- `--dry-run`: validate memory/source metadata and count episodes without loading
  an encoder or writing output. Model weights are checked when encoding.

Ranking uses the same stable `DemonstrationMemory.rank()` as policy inference.
K is clipped after whole-episode exclusion. Diagnostic ranking does not gather
large prefix rows. Query actions are only exported for plotting, never ranking.

Rerun identical arguments to verify and skip completed episodes. A fully cached
export does not load model weights. Changed settings/memory or corrupted cache
files are rejected; choose a new output directory. A lock prevents concurrent
writers, and NPZ files/manifests are published atomically for partial-run viewing.

Each episode NPZ stores query frames/embeddings, both resized RGB views, query
actions/masks, ranked indices/scores, and deduplicated candidate image/action
snapshots with original source IDs. Images invert model preprocessing `[-1,1]`
to uint8; source images are not rotated again. Demo actions are checked against
memory and terminal padding is masked. This is offline dataset recomputation,
not a historical policy trace or a measure of rollout success. Export verifies
memory/model artifacts and raw metadata. The viewer needs only the cache.

## Open the CPU viewer

Create an isolated UI environment, leaving training dependencies intact:

```bash
uv venv --python .venv-ravla/bin/python .venv-retrieval-viewer
uv pip install --python .venv-retrieval-viewer/bin/python \
  -r scripts/rag/requirements-visualizer.txt
```

Setup has already been done in this checkout. Launch on the login host or in a
CPU Slurm step with 2 CPUs / 4 GiB RAM:

```bash
bash scripts/visualize_ravla_retrieval.sh --server.port 8502 -- \
  --cache-root data/rag/retrieval_cache
```

For a compute-node launch, prefix with
`srun --jobid=71767 --overlap --ntasks=1 --cpus-per-task=2 --mem=4G`.
Override the environment with `VIEWER_PYTHON=/path/to/python` if desired.
The UI needs no Torch, Transformers, GPU, policy server, or simulator. Its
PyArrow range is bounded below 21 for NumPy 1.x compatibility.

Forward port 8502 from **the host running the viewer** via VS Code Ports or an
SSH tunnel using your worker alias/ProxyJump:

```bash
ssh -N -L 8502:127.0.0.1:8502 vhoangth2@HOST_RUNNING_THE_VIEWER
```

Open `http://localhost:8502`, select cache/task/episode, navigate query frames,
switch cameras and inspect ranking/action plots. The timeline can jump to small
score gaps. Refresh discovers newly published episodes. At most two decoded
episode snapshots are retained in the viewer's data cache.

## Checks

Run model/data tests on Slurm with `.venv-ravla`, and UI tests in its light env:

```bash
JAX_PLATFORMS=cpu .venv-ravla/bin/python -m pytest \
  src/openpi/rag/retrieval_diagnostics_test.py src/openpi/rag/memory_test.py -q
.venv-retrieval-viewer/bin/python -m pytest scripts/rag/retrieval_viewer_test.py -q
```

Tests cover policy ranking parity, exclusion/K clipping, exact frames/cameras,
source identities, cache resume/corruption and Streamlit navigation/action plots.

Validation on allocation 71767 (2026-12-29): full RAG regression **162 passed /
6 manual tests skipped**; isolated CPU UI **9 passed**. Real GPU export completed
two `libero_10` query episodes (tasks 0/1, frames 0/5/10, top-10 per query). A CPU
rerun skipped both without loading an encoder. The UI opened these real caches,
navigated frames/tasks/cameras, and its launch wrapper passed HTTP page/health
checks. The temporary web server was stopped after testing.

Sample cache: `data/rag/retrieval_cache/gos_to_long_eval_smoke_71767/`.
Report: `data/rag/retrieval_cache/validation_71767.json`. Export more frames/tasks
with the full command above into a new output directory.
