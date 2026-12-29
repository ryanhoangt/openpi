# Resume LIBERO evaluation

`main.py` now writes an atomic results ledger after every finished episode.
Each record is identified by **benchmark task ID and zero-based trial ID**;
trial ID is also the index into LIBERO's initial-state table. Normal timeouts
are completed unsuccessful trials. Simulator, inference and video-write errors
stop the evaluator and remain pending for a later retry.

## New evaluations

Use the usual evaluator command. Results default to
`<video_out_path>/results.json`, or set `--args.results-path` explicitly. After
an interruption, rerun the same command with **`--args.resume`**. Finished trials
are skipped; the in-flight trial starts again from its initial state. A fully
completed run performs no more rollouts. The summary includes old and new
results, without counting retries twice.

Optional [online retrieval traces](RETRIEVAL_TRACE.md) can be recorded alongside
these results. Their files are linked from the episode ledger and checked on
resume when tracing is enabled.

The resume contract checks the suite, ordered task selection, trial count,
seed, replan interval, image/render sizes, warmup and step limits, BDDL contents,
selected initial-state contents, and stable policy-server metadata. Local RA
checkpoint manifests are fingerprinted when accessible. PID, server label and
CPU/GPU device changes do not invalidate a run. Server metadata supplies the
available model/retriever/memory identities; older servers may not advertise
every setting. Resume is at episode boundaries, not a restoration of simulator
or policy-server RNG state, and does not promise bitwise-identical trajectories.

RA servers advertise their checkpoint automatically. For a vanilla server with
no checkpoint metadata, pass a stable **`--args.policy-id` on the first run**,
such as an immutable checkpoint path/hash. Fresh anonymous-server evaluations
still work, but cannot later resume with policy-identity verification. Keep the
same explicit ID when resuming, and change it whenever the weights change.

Reusing an existing results file without `--args.resume` is rejected. A file
lock prevents two modern evaluators from writing to the same ledger. New video
names contain a stable run ID, task and trial ID. A video is written to a
temporary MP4 and renamed before its successful completion record is saved.
Completed records remain authoritative if videos are subsequently moved/deleted;
the existing legacy-import path, however, requires the original videos.

## Continue an evaluation started with the old script

Old runs only saved timestamped videos and text logs. Use explicit import once;
the original log must describe exactly one invocation with the same suite,
ordered task list and trial count. Import checks each completed log record
against its saved video and task/trial identity. Incomplete trials are retried;
trials logged with `Caught exception` are also retried rather than treated as
completed benchmark failures. Missing/ambiguous videos or inconsistent logs are
rejected. A saved video without a completion log record is not adopted.

The old log did **not** fingerprint its original model/config. By invoking
import, you bind its records to the current server and supplied settings; that
provenance limitation is retained in the ledger. Make sure they are the original
settings. An import-only snapshot from a still-running legacy client will become
stale, so do the production import **after stopping the old eval client**.

For the current RA 10k run, stop only its old client (step `71767.30`) when you
choose to switch. Keep the training allocation and policy server running. From
the repo root, create the production ledger and continue remaining trials:

```bash
srun --jobid=71767 --overlap --ntasks=1 --cpus-per-task=2 --mem=8G \
  env PYTHONPATH="$PWD/third_party/libero" \
  MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  examples/libero/.venv/bin/python -u examples/libero/main.py \
  --args.host 127.0.0.1 --args.port 8001 \
  --args.task-suite-name libero_10 \
  --args.num-trials-per-task 20 --args.replan-steps 5 --args.seed 7 \
  --args.video-out-path data/rag/eval/step10000/libero_10/videos \
  --args.results-path data/rag/eval/step10000/libero_10/results.json \
  --args.import-legacy-log slurm_logs/ravla_step10000_libero10_eval.log \
  2>&1 | tee slurm_logs/ravla_step10000_libero10_resume.log
```

To inspect the imported ledger before running rollouts, add `--args.import-only`.
For later invocations, **replace** `--args.import-legacy-log ...` with
`--args.resume`; do not pass both. Keep the original log intact and log the new
runner to a different file. The ledger has `summary`, `episodes`, `contract` and,
when applicable, `legacy_import` fields for inspection.

## Validation

All 25 CPU persistence/runner checks passed on allocation 71767. No simulator is
needed for these tests, which are also included in the default pytest paths:

```bash
.venv-ravla/bin/python -m pytest \
  examples/libero/eval_state_test.py examples/libero/main_test.py -q
```

On allocation 71767, the Python 3.8 LIBERO environment also exercised real EGL
rendering, real MP4 writing, interruption of a second trial and its resumption,
then skipping an already completed run. This bounded smoke uses two control
steps and a zero-action test client; it is not a policy success-rate evaluation.
An import-only check against the real old run adopted 101 completed episodes at
the time of its snapshot, without running additional policy inference. It used
a separate test ledger and did not modify the running evaluation.

Artifacts: `data/rag/libero_eval_resume_71767/`. The test import is a snapshot,
not the production ledger; use the original log for the actual transition.
