# Record retrieval during LIBERO rollouts

The RA server can return the actual online retrieval decision and a larger
diagnostic ranking from the **same query embedding**, without re-encoding an
image or rerunning the actor. The evaluator records those replies with lossless
query images and the commands actually sent to `env.step`.

This unit records traces. The CPU viewer for rollout traces is a separate unit;
the existing dataset viewer continues to read its dataset-query caches.

## Enable recording

When starting the RA policy server, keep policy `--k 1` and add:

```bash
--retrieval-trace-top-k 10
```

This flag defaults to 0 (off). It is independent of policy K and does not need
`--debug-retrieval`. Only the policy's trained K demonstrations enter its prefix
and flow source. Diagnostic ranking reads keys, not top-K prefix tensors. K is
clipped to the candidates remaining after the normal query-episode exclusion.
The selected demos/scores are checked against the first policy-K diagnostic
entries. The server also advertises immutable checkpoint, memory-index and
retrieval identity metadata, plus its policy seed, for trace provenance.

On the evaluator, add:

```bash
--args.retrieval-trace-dir data/rag/eval/step10000/debug/traces
```

For a fresh debug run, one trial per task is sufficient to check the data flow:

```bash
srun --jobid=71767 --overlap --ntasks=1 --cpus-per-task=2 --mem=8G \
  env PYTHONPATH="$PWD/third_party/libero" \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  examples/libero/.venv/bin/python -u examples/libero/main.py \
  --args.host 127.0.0.1 --args.port 8001 \
  --args.task-suite-name libero_10 --args.num-trials-per-task 1 \
  --args.replan-steps 5 --args.seed 7 \
  --args.video-out-path data/rag/eval/step10000/debug/videos \
  --args.results-path data/rag/eval/step10000/debug/results.json \
  --args.retrieval-trace-dir data/rag/eval/step10000/debug/traces
```

The server at that port must already have tracing enabled. An older/disabled
server is rejected before starting a rollout. A running server does not pick up
code/flag changes automatically: enable tracing when starting the next server.
Keep an active evaluation on its existing server until you choose to switch.

## Artifacts

The trace directory contains an atomic `manifest.json` and compressed, pickle-free
NPZ files per task/trial/attempt. The header records the evaluation run ID and
contract, checkpoint manifest hash, memory path/index hash and full retrieval
identity. Trace settings do not change the evaluator's policy contract; their
own manifest strictly checks provenance, policy seed and diagnostic K.

Each NPZ contains:

| Field | Meaning |
| --- | --- |
| `metadata_json` | Schema/run/task/trial/attempt IDs, outcome, resolved retrieval task, selected and ranked source episode/frame IDs |
| `query_images` | `[Q,2,H,W,3]` uint8, external then wrist, exactly as sent after client rotation/resize |
| `query_states` | Raw `[Q,8]` state supplied to the policy |
| `query_keys` | Actual normalized retrieval embeddings, `[Q,key_dim]` |
| `query_control_steps` | Zero-based query timesteps excluding simulator warmup |
| `query_simulator_steps` | Query timesteps including warmup |
| `selected_scores` | Scores of the policy's actual K selected demos |
| `topk_indices`, `topk_scores` | Task-local diagnostic indices and descending cosine scores |
| `predicted_actions` | Full returned `[Q,horizon,7]` action chunks in simulator coordinates |
| `executed_actions` | Commands for successful `env.step` calls, `[S,7]` |
| `executed_query_indices` | Which query produced each executed command |
| `executed_chunk_indices` | Its position within that query's action chunk |
| `executed_simulator_steps` | Simulator timestep for each confirmed command |

Benchmark task IDs and namespaced memory task IDs are recorded separately; they
must not be assumed equal. Sources are demonstration episode/frame IDs, not the
online trial's initial-state index. Executed commands are not measured robot
motion/torques. A final chunk may be only partly executed; unexecuted predictions
remain in `predicted_actions` but are not included in `executed_actions`. There
are no ground-truth actions for an online rollout.

## Resume and interrupted trials

Use the same arguments with `--args.resume`. Video and trace artifacts are
published before committing the completed episode in `results.json`, which
stores each trace's path, SHA-256, query/step counts and fingerprint. That ledger
is the authority for skipping/completion; an orphan trace cannot make a trial
count as completed. When tracing is enabled, completed trace references are
verified before skipping trials. A missing/corrupt trace stops with an error;
tracing can be disabled if only the saved evaluation statistics are needed.

Caught failures/interruptions save available queries as an `interrupted` trace,
and the ledger keeps the trial pending. Resume reruns that trial with a new
attempt filename. Older partial files are retained; the manifest points to the
latest attempt. A call that never returns a valid retrieval reply has no complete
retrieval trace; earlier returned queries are still saved. SIGKILL may lose the
in-flight episode's trace, and that episode is rerun.

Tracing can be enabled partway through an evaluation with the same policy and
`--args.resume`. Previously completed trials keep their results and are not
rerun or backfilled with invented traces. The same applies to imported legacy
results. For a different trace K/provenance, choose a new trace directory; old
ledger references continue to identify their original files.

## Checks

CPU tests use the native tiny two-expert policy and real WebSocket protocol,
plus a deterministic simulator fixture:

```bash
JAX_PLATFORMS=cpu .venv-ravla/bin/python -m pytest \
  src/openpi/rag/policy_test.py examples/libero -q
```

They check action parity, one encoder call per request, diagnostic clipping,
exact camera/timestep/action alignment, partial chunks, interrupted attempts,
resume, provenance/corruption guards and failed trace writes. Real GPU/LIBERO
smoke artifacts are recorded under `data/rag/rollout_trace_smoke_71767/`.

Validation on allocation 71767 (2026-12-29): full RAG/evaluator regression
**210 passed / 6 manual skips**; the final evaluator/trace suite **44 passed**.
A separate GPU server loaded the actual step-10000 full-FT policy and ran through
the real WebSocket client and Python 3.8 LIBERO/EGL simulator. The bounded smoke
executed two control steps per completed trial, saved a one-step interrupted
attempt, then resumed and skipped already completed trials. Three real policy
queries produced top-10 diagnostics with policy K=1; recorded executed commands
equaled the corresponding actor predictions exactly. Peak reserved VRAM was
9.36 GiB. This tests plumbing, not benchmark success rate. The test server was
stopped afterwards; the existing training/eval processes were left running.
