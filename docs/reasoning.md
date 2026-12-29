# Modular reasoning: contracts and implementation units

Steps 1 and 2 are implemented. Step 1 provides portable input/output contracts
in `src/openpi/reasoning/contracts.py`, using only the Python standard library.
Step 2 adds a CPU pair exporter/reader in `src/openpi/reasoning/pairs.py`, using
the existing NumPy and Pillow dependencies. These units do not load a model,
run inference, provide grounding hints, or change RA-VLA training/serving.

## Implementation sequence

Each row is intended to be a separately reviewable commit. Steps 1 and 2 are
implemented; the remaining rows describe future work, not existing CLI/API
functionality.

| Unit | Scope | Completion check |
| --- | --- | --- |
| 1 | Request, trace, run config, debug records and JSON contracts | CPU round trips, validation and provenance tests |
| 2 | Export query/reference pairs from existing retrieval caches | Inspect actual LIBERO images and source IDs |
| 3 | Versioned current-only/differential prompt recipes and output parsing | Inspect fully expanded messages before inference |
| 4 | Multimodal VLM backend | Generate traces on 10–20 real LIBERO pairs |
| 5 | Resumable batch annotation | Annotate a larger pilot with individual attempt records |
| 6 | Optional grounding hints and visual markers | Deferred until trace review justifies them |
| 7 | Optional viewer and run comparison | Deferred; image artifacts and JSON logs work initially |
| 8 | Optional asynchronous online worker | Deferred; first integration uses synchronous reasoning |
| 9 | Separate trace-conditioning stream in RA-pi05 | No-trace parity, masks and token budgets |
| 10 | Training with versioned annotations | Dataset joins, checkpoint/resume and split integrity |
| 11 | Synchronous policy inference and rollout logging | Actual observations → retrieval → trace → actions |

The initial path is **1–5 → 9–11**. Keep the existing RA objective and flow source
fixed when comparing reasoning conditions. Changing flow initialization is a
separate train-and-evaluate ablation.

## Export LIBERO query/reference pairs (step 2)

Use a **completed** `pi05_dataset_retrieval` cache from
[`precompute_retrieval.py`](../scripts/rag/RETRIEVAL_VIEWER.md). No retriever,
actor, simulator, LeRobot video decoding, or GPU is needed. For the existing
LIBERO-10 cache, the default exports all **564 queries across 10 episodes/tasks**:

```bash
PYTHONPATH=src .venv-retrieval-viewer/bin/python scripts/reasoning/export_pairs.py \
  --cache-dir data/rag/retrieval_cache/gos_to_long_evaluation \
  --output-dir data/reasoning/pairs/gos_to_long_evaluation_top1
```

The output must be a fresh path (even an existing empty directory is refused).
An export is built in a temporary sibling directory and published after it
finishes; a failed validation leaves no partially published bundle. This unit
is a single-writer exporter, without overwrite or resume behavior.

```text
gos_to_long_evaluation_top1/
  manifest.json          # PairManifest: source identity, selection, hashes/counts
  pairs.jsonl            # One version-1 ReasoningRequest per line
  images/<sha256>.png    # Lossless RGB images, deduplicated by encoded bytes
  source/manifest.json   # Exact snapshot of the retrieval cache manifest
```

Each pair has the instruction, original query dataset/task/episode/frame IDs,
two ordered views (`external`, `wrist`), and its retrieved reference with source
IDs, rank and score. Default `--top-k 1` preserves the cache's actual first
candidate; memory indices are mapped through `candidate_indices`, not treated
as image-row offsets. No reranking or same-phase filtering takes place. All
candidate sources in a selected episode must belong to the same dataset/task
and exclude the entire query episode.

PNG pixels are identical to the stored resized RGB cache images: no additional
rotation, resize, normalization or overlay is applied. Hashes identify actual
encoded PNG bytes. Image IDs also identify the source frame/camera, so identical
pixels from different sources can share an image file without conflating their
source identities. The manifest records the Pillow encoder version/settings;
encoded-byte reproducibility across different Pillow versions is not assumed.

The exporter reads only metadata, frame IDs, images, candidate IDs and rankings.
It never deserializes action targets, action masks or query embeddings from the
NPZ. These do not appear in reasoning requests or exported image files.

For a small pilot, append `--max-queries-per-episode 2` and choose a new output
directory (20 pairs for the existing 10-episode cache). Other options:

- `--task-ids 0 1`, `--episode-ids 0`, `--dataset-ids ravla/libero_10`: intersect
  the filters; requested IDs must survive the combined filters. Task/episode IDs
  remain local to the dataset, so select dataset IDs when necessary.
- `--query-stride 2`: take every second **cached query**, not every second
  original dataset frame. The existing cache already samples every fifth frame.
- `--max-queries-per-episode N`: apply the limit after the query stride.
- `--top-k 2`: preserve the first two cached references. Asking for more than a
  selected episode's cached ranking fails instead of silently clipping.

Load and verify a bundle independently of the original dataset/cache:

```python
from openpi.reasoning.pairs import read_pairs, resolve_artifact

bundle = "data/reasoning/pairs/gos_to_long_evaluation_top1"
manifest, requests = read_pairs(bundle)
pair = requests[0]
current_image = resolve_artifact(bundle, pair.current.views[0].uri)
reference_image = resolve_artifact(bundle, pair.references[0].observation.views[0].uri)
```

Image/artifact URIs are relative to the bundle directory, not the process cwd.
The directory can be moved or copied without changing requests or fingerprints.
`read_pairs()` checks source/JSONL/image hashes, counts, image format/dimensions,
rank/task scope and camera order. `verify_images=False` skips only image-file
verification for metadata inspection; it still checks the manifests/JSONL.

Pair IDs are stable for the same query identity; the request fingerprint also
includes selected references, actual image hashes and source-cache fingerprint.
Changing retrieval can therefore preserve the query ID while changing its
request fingerprint. A source fingerprint in an annotation alone is not proof
of a good retrieval or correct future reasoning.

For training, export from the **train** retrieval cache with its existing
train-only normalization/support protocol. LIBERO-10 exports remain evaluation
or exploratory prompt-development data under the held-out task protocol.

## Contract boundaries

`ObservationRef` distinguishes dataset-local episode/frame identities from
online session-local episode/observation sequences. `Observation` holds ordered
camera views. Every `ImageView` declares its image ID, camera, artifact URI,
encoded-byte SHA-256, and decoded width/height. Coordinates in a later hint must
refer to this exact image geometry, including any resize or rotation.

`ReasoningRequest` contains the instruction, current observation and zero or
more `ContextReference` entries. Their roles are explicit:

- `cross_episode_demo`: may be in a different phase, but cannot be from the
  current episode. Episode equality includes the dataset/session namespace.
- `in_episode_history`: must be from the same episode and strictly earlier
  than the current frame/observation sequence. This is an input contract, not
  an implementation or claim of episodic-memory reasoning.

An empty reference tuple supports current-only recipes. Camera names are not
hard-coded to LIBERO. Image IDs are unique across a request, and references
cannot repeat the same source frame. No task/phase matching is enforced by the
contracts. The caller still selects the intended task-scoped retrieval pool.

Requests have no action targets, query future frames, success labels, or hints.
Unknown fields are rejected, including inside nested records. This prevents
accidentally passing such columns through a dataset adapter; it does not prove
that an instruction or supplied image contains no privileged information.

`DifferentialTrace` has four nonempty strings and optional uncertainty:

```python
from openpi.reasoning.contracts import DifferentialTrace

trace = DifferentialTrace(
    context_cue="The reference shows the mug near the destination plate.",
    visual_delta="The current mug is farther from the open gripper.",
    next_effect_action="Approach the mug before attempting a grasp.",
    avoid_status="Avoid the plate; the task is incomplete.",
    uncertainty="The mug handle is partly occluded.",
)
trace.save("/tmp/reasoning_trace.json")
assert DifferentialTrace.load("/tmp/reasoning_trace.json") == trace
```

These fields are structured supervision for a robot policy. Step 1 validates
their types and presence; evaluating visual correctness and parsing raw VLM
output belong to later units. There are no phase labels or forced same-phase
constraints, and no fixed character/token budget yet.

## Configuration and provenance

`RunConfig` separates:

- `ModelIdentity`: configured model ID, optional revision/weights hash and
  deployment ID. Unknown values stay `null`; a configured identity is not proof
  of weights actually loaded by a remote server.
- `BackendConfig`: implementation name, endpoint, timeout and an optional
  **environment-variable name** for credentials. There is no API-key value or
  authorization-header field; credential-bearing endpoint URLs are rejected.
- `PromptRecipe`: recipe ID, version and hash of the template content. Actual
  template files, prompt rendering and recipe-specific requirements are unit 3.
- `SamplingConfig`: token budget, temperature, top-p, optional seed and stop
  strings. A seed does not guarantee identical generation across servers.
- `source_artifacts`: named, hashed inputs such as pair, memory, preprocessing,
  or experiment manifests. Later units can identify hint manifests here without
  adding a hint implementation now.

Every contract supports `to_dict()`, `from_dict()`, `to_json()`, `from_json()`,
`save()`, `load()` and `fingerprint()`. Top-level records carry
`schema_version=1`; loaders require it and reject unknown versions. They also
reject duplicate JSON keys, non-finite numbers, unknown fields, missing required
fields, and booleans used as integers. Arrays become immutable tuples, including
when callers supply lists to constructors.

Fingerprints hash canonical UTF-8 JSON and preserve array order. They include
declared image hashes, source identities and all configuration fields, including
run IDs and URIs. They are provenance fingerprints, not a guarantee of numerical
determinism or a cross-run cache-sharing policy. Constructors do not read files,
verify artifact bytes, download media or validate the template against its hash;
those checks belong to the exporter/backend/runner. `save()` writes an ordinary
snapshot, not a concurrent/resumable store (unit 5).

## Full prompt and response debugging

`RenderedPrompt` stores the fully expanded **client messages** in exact order.
Content uses typed `TextPart` and `ImagePart` entries. Image parts record the
artifact actually sent plus the original `source_image_id` and its
current/reference role. A later overlay can have a new artifact identity while
retaining the source link. Images are stored as files/references rather than
large inline base64 strings in readable logs.

`TraceResult` records one attempt: `ok`, `invalid` model output, or a backend
`error`. It retains raw response text when a response exists, an optional parsed
trace, attempt number, latency/usage when known and server-reported model and
response IDs when available. Unknown token usage is `null`, not zero.

Before sending/replaying a prompt, call
`rendered_prompt.require_request(request, run_config)`. Before accepting/reusing
a result, call `result.require_inputs(request, run_config, rendered_prompt)`.
These checks reject changed observations, configurations, prompts and source
roles. Runners must call them; a deserialized result alone cannot verify
external input identities. Client messages are not the server's chat-template
expansion or final model tokens; recording those requires server instrumentation.

The future runner will publish linked request/config/prompt/response records and
the exact image artifacts. No such request-directory writer or payload replay
command is implemented in step 1. Step 4 must also record any effective backend
defaults and image serialization settings it applies.

## CPU validation

Run this isolated unit in the lightweight viewer environment, avoiding the
parent OpenPI conftest's GPU/dependency imports:

```bash
PYTHONPATH=src .venv-retrieval-viewer/bin/python -m pytest \
  --confcutdir=src/openpi/reasoning src/openpi/reasoning -q
.venv-ravla/bin/ruff check src/openpi/reasoning scripts/reasoning
.venv-ravla/bin/ruff format --check src/openpi/reasoning scripts/reasoning
```

The tests include a separate Python process with site packages disabled, ensuring
the contracts can be imported with only the standard library. No GPU allocation,
dataset decoding, model weights, or VLM service is needed.

Step 1 validation: **59 tests passed** in the lightweight viewer environment;
Ruff lint and formatting checks passed. Existing model/data dependencies and
training/serving code are unchanged.

Step 2 validation: **106 reasoning tests passed** (59 contract tests and 47
exporter/reader tests), with Ruff lint/format checks passing. Fixtures cover
non-contiguous memory indices, exact RGB pixel preservation, top-K/selection,
source/partition/exclusion checks, corrupt artifacts, portable loading, and
object-typed action arrays that would fail if accidentally deserialized. A
CLI subprocess also checks that Torch/JAX/Streamlit are not imported.

The real export at `data/reasoning/pairs/gos_to_long_evaluation_top1` contains
**564 pairs / 10 query episodes / 10 tasks / 1,962 unique PNG files**. An
independent CPU audit compared every query frame, selected demo source/score
and every unique PNG's decoded pixels against the original cache. All checks
passed; see the local bundle's `validation.json`. The generated bundle and audit
report are git-ignored artifacts, not committed datasets.
