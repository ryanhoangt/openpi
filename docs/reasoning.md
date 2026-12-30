# Modular reasoning: contracts and implementation units

Steps 1–4 are implemented. Step 1 provides portable input/output contracts
in `src/openpi/reasoning/contracts.py`, using only the Python standard library.
Step 2 adds a CPU pair exporter/reader in `src/openpi/reasoning/pairs.py`, using
the existing NumPy and Pillow dependencies. Step 3 adds versioned prompt recipes,
full-message previews and trace parsing. Step 4 adds an HTTP VLM client and a
small synchronous smoke runner. No unit loads model weights locally or changes
RA-VLA training/serving. Grounding hints remain deferred.

## Implementation sequence

Each row is intended to be a separately reviewable commit. Steps 1–4 are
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

## Prompt recipes and preview (step 3)

`src/openpi/reasoning/prompts.py` uses only the standard library. Built-in recipe
definitions are packaged JSON files under `src/openpi/reasoning/recipes/`:

- `current_only_v1`: sends the instruction and CURRENT views only, even if the
  original pair also has references. It requests the same trace schema but asks
  for `visual_delta="No reference observation supplied."`.
- `differential_v1`: sends labeled REFERENCE views followed by CURRENT views.
  It accepts references at different stages of progress and asks for the next
  achievable effect/action in CURRENT. It also supports explicitly labeled
  history references, without implementing memory retrieval or counting.

The recipes request concise English guidance based on visible evidence, object-
or camera-relative spatial relationships, constraints and uncertainty. A single
reference image is not assumed to reveal a complete skill or destination. No
query action, future frame, phase label, retrieval score or dataset/source ID is
inserted into the VLM's text. Source identities remain in debug metadata.

Create a portable preview on 20 actual pairs, at most two per query episode:

```bash
PYTHONPATH=src .venv-retrieval-viewer/bin/python scripts/reasoning/render_prompts.py \
  --pairs-dir data/reasoning/pairs/gos_to_long_evaluation_top1 \
  --output-dir data/reasoning/prompt_previews/libero10_differential_v1 \
  --recipe differential_v1 --model-id preview-only
```

Repeat with `--recipe current_only_v1` and a fresh output directory to compare
the same selected pairs. Defaults are `--max-requests 20` and
`--max-queries-per-episode 2`; the existing 10-episode cache yields two samples
from every task. The selection uses the first eligible cached queries and is
not a phase-balanced or random sample.

`--model-id` is required to make the configured identity explicit. `preview-only`
is a placeholder, not a model invocation. Optional `--model-revision`,
`--endpoint`, `--run-id`, `--max-new-tokens`, `--temperature`, `--top-p`, `--stop`
and `--seed` populate the saved run config without contacting a server.
`--timeout-seconds` sets the HTTP socket timeout, and `--api-key-env` names an
optional credential environment variable without storing its value. Choosing a real model or
changing that config later requires re-rendering to update provenance hashes.

```text
libero10_differential_v1/
  manifest.json
  config.json
  recipe.json                       # Resolved recipe definition
  source/pairs_manifest.json         # Exact input-manifest snapshot
  images/<sha256>.png                # Unchanged selected-pair image bytes
  requests/<original_pair_index>/
    request.json                    # Original ReasoningRequest
    prompt.json                     # Exact typed client messages
    prompt.txt                      # Readable transcript and image markers
```

The preview copies every selected pair's images so human reviewers can inspect
the original context. Therefore both previews can contain the same 70 archived
image files, while the **current-only prompt itself has only two ImageParts**.
Backends must send only the parts in `prompt.json`, not all images in
`request.json`. The `[IMAGE ...]` lines in `prompt.txt` are debug annotations,
not literal text to send to the model. Image URIs resolve relative to the preview
directory; selected requests, prompts and images remain inspectable after moving
that directory. The source-manifest snapshot is provenance, not a copy of the
entire original dataset/pair bundle. No response or trace is fabricated.

To extend a recipe, copy its JSON file and pass `--recipe /path/to/custom.json`.
Text uses `string.Template` placeholders; inserted instruction text is JSON-
quoted and is never interpolated again. The loader checks all placeholders:

| Template | Placeholders |
| --- | --- |
| `system_template` | `$trace_schema` |
| `user_template` | `$instruction_json` |
| `current_label_template` | `$camera` |
| `reference_label_template` | `$reference_index`, `$reference_role`, `$camera` |

All listed placeholders are required in their template; the reference template
may be `null` for current-only recipes. `image_order` is `reference_first` or
`current_first`; order within each observation follows its declared camera views.
Updating recipe/version labels is recommended when changing an experiment. Even
if labels are reused, `RecipeDefinition.identity()` changes when template text,
image order, output policy, renderer/parser protocol or output schema changes.
JSON key order/formatting does not change this semantic recipe identity.

## Parse a model response (step 3)

`parse_trace(raw_response, recipe)` accepts one complete JSON object conforming
to `DifferentialTrace`. It rejects missing required fields/version, unknown or
duplicate fields, invalid types, non-finite JSON values, partial output, prose
around JSON and multiple objects. A single complete JSON/untagged Markdown code
fence is accepted when `output_policy.allow_json_fence` is true. Required fields
are never repaired or invented. Optional `uncertainty` may be absent or null.

The default raw-response limit is 32,768 Unicode characters, including any
fence/whitespace. Optional `max_field_characters` and `max_total_characters` apply
to parsed string values (including uncertainty); the latter sums their lengths,
excluding JSON syntax. Both default to `null`. These are character checks, not a
VLM or policy-token budget. Parse/shape validation does not establish that an
action, visual delta, completion claim, or uncertainty is factually correct;
that still requires review/evaluation. The current-only sentinel is requested
by the template, not enforced by a semantic parser.

Use `parse_response` when recording real model output in the future backend:

```python
from openpi.reasoning.contracts import ReasoningRequest, RenderedPrompt, RunConfig
from openpi.reasoning.prompts import load_recipe, parse_response
from pathlib import Path

root = Path("data/reasoning/prompt_previews/libero10_differential_v1")
request = ReasoningRequest.load(root / "requests/000000/request.json")
prompt = RenderedPrompt.load(root / "requests/000000/prompt.json")
config = RunConfig.load(root / "config.json")
recipe = load_recipe(root / "recipe.json")
# Supply actual final response text; unit 3 does not call a VLM.
raw_response = Path("/path/to/model_response.txt").read_text()
result = parse_response(
    raw_response, request=request, config=config, prompt=prompt, recipe=recipe,
)
```

The helper re-renders and checks the exact recipe/input messages before parsing.
Caller/provenance errors raise. A format/schema/length error returns a
`TraceResult(status="invalid")`, retaining the exact raw response and validation
error. A valid response returns `status="ok"` with the parsed trace. Attempt,
latency, usage and server-reported IDs are optional keyword arguments. Transport
failures and actual response logging are handled by unit 4 below; batch retry/
resume remains unit 5.

## VLM HTTP client and smoke inference (step 4)

`OpenAICompatibleBackend` in `src/openpi/reasoning/backend.py` makes one
non-streaming `POST <endpoint>/chat/completions` per call. It uses Python's
standard HTTP library and loads no model weights or model SDK. Pillow verifies
RGB PNG/JPEG bytes when preparing image inputs. The model ID, endpoint, timeout
and sampling settings come from the existing `RunConfig`.

Messages preserve every rendered text/image part in order. Images are embedded
as base64 data URIs containing the original encoded bytes after checksum/format/
dimension checks; a remote VLM server needs no dataset mount or file access.
The wire payload explicitly sets model, max_tokens, temperature, top_p, n=1 and
stream=false, plus seed/stop when configured. There is no implicit JSON-guided
decoder, provider-specific reasoning option, image recompression or auto-retry.

`ReasoningBackend` is a protocol, and image access is a callable
`ImageView -> bytes`. Offline callers can use `directory_image_loader(root)`;
future online inference can supply an in-memory loader with the same interface.
The transport declines redirects and does not use environment HTTP proxies.
Use an endpoint directly reachable from the client, or a local SSH tunnel.
TLS verification uses the standard-library defaults.

Successful API envelopes are parsed using the step-3 recipe. `status="ok"`
means a structurally valid trace with finish_reason=stop; it does not establish
visual correctness. Malformed trace text, missing text or non-stop finish reasons
(including length truncation, even with complete-looking JSON) produce
`status="invalid"`. HTTP errors, timeouts, disconnections and malformed API
envelopes produce `status="error"`. Unknown usage stays null. Server-reported
model and response IDs are retained when supplied, without treating a returned
model ID as proof of the actual loaded weights.

### Host vLLM on a different GPU server

This is an example with Qwen2.5-VL-7B-Instruct, not a claim of tested GPU model
quality or a hardware-independent memory requirement. Choose a GPU/model setup
that fits. The commands below pin a CUDA-12.8-compatible stack for the observed
driver 570.133.20. Run in a separate environment on the GPU server:

```bash
uv venv --python 3.12 .venv-vllm-cu128
uv pip install --python .venv-vllm-cu128/bin/python \
  'vllm==0.11.0' 'transformers==4.55.2' --torch-backend=cu128
.venv-vllm-cu128/bin/vllm --version
uv pip freeze --python .venv-vllm-cu128/bin/python > vllm-environment.txt

.venv-vllm-cu128/bin/vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
  --host 0.0.0.0 --port 8002 \
  --max-model-len 8192 --max-num-seqs 1 \
  --limit-mm-per-prompt '{"image":4,"video":0}' \
  --generation-config vllm
```

Do not install an unpinned latest vLLM on this driver: the observed vLLM 0.36.0
environment resolved PyTorch 2.14.0+cu130 / CUDA runtime 13.0 and failed during
torch.cuda.init() with `found version 12080`. That number is the CUDA driver API
version (12.8), not the NVIDIA driver package version. Pinning only PyTorch is
insufficient because vLLM's compiled CUDA extensions must match its PyTorch/
CUDA build. The v0.11.0 upstream Dockerfile uses CUDA 12.8.1 and its CUDA
requirements pin PyTorch 2.8.0; the command selects PyTorch's cu128 wheels too.
The Transformers pin avoids installing the newer v5 API into this older vLLM.
This serving environment is independent of OpenPI's training environments.

Run GPU checks inside an actual GPU allocation, not on a login host:

```bash
srun --jobid=YOUR_GPU_JOB --overlap -n1 -c1 --mem=4G \
  .venv-vllm-cu128/bin/python -c \
  'import torch; torch.cuda.init(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'
```

Driver troubleshooting should be distinguished from model startup/memory
checks. If the GPU already has other processes, the default vLLM memory
reservation can exceed free VRAM even after CUDA compatibility is fixed. Check
current usage before starting another model; do not stop existing processes as
part of this installation procedure.

Four image slots cover the current top-1 differential recipe. Top-2 references
would need six slots for two-camera observations. `--generation-config vllm`
uses vLLM defaults rather than inheriting the checkpoint's generation_config.
The client cannot verify every server default; transport logs say so explicitly.
Record the server environment and launch arguments for experiments. To pin a
checkpoint revision, pass `--revision REV` to vLLM and the matching
`--model-revision REV` to the preview CLI; the client flag alone does not change
the remote checkpoint. Configuration guidance is based on the official
[vLLM Qwen2.5-VL recipe](https://docs.vllm.ai/projects/recipes/en/stable/Qwen/Qwen2.5-VL.html),
[multimodal API docs](https://docs.vllm.ai/en/stable/features/multimodal_inputs/),
and [serving arguments](https://docs.vllm.ai/en/stable/cli/serve/).

Check readiness from the client host (worker-0 when using allocation 72186):

```bash
curl http://VLLM_SERVER:8002/v1/models
```

Replace VLLM_SERVER with the GPU server's reachable hostname/IP. If using an SSH
tunnel, open it on the host running the client and use its local endpoint.

### Render actual configuration, then make one smoke request

Old `preview-only` configs are deliberately refused. Render a fresh preview with
the real model ID and API base URL, using the same 20 selected LIBERO queries:

```bash
srun --jobid=72186 --overlap --ntasks=1 --cpus-per-task=4 --mem=8G \
  env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-retrieval-viewer/bin/python scripts/reasoning/render_prompts.py \
  --pairs-dir data/reasoning/pairs/gos_to_long_evaluation_top1 \
  --output-dir data/reasoning/prompt_previews/libero10_qwen_diff \
  --recipe differential_v1 --model-id Qwen/Qwen2.5-VL-7B-Instruct \
  --endpoint http://VLLM_SERVER:8002/v1 --timeout-seconds 120 --seed 42

srun --jobid=72186 --overlap --ntasks=1 --cpus-per-task=4 --mem=8G \
  env PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv-retrieval-viewer/bin/python scripts/reasoning/run_smoke.py \
  --preview-dir data/reasoning/prompt_previews/libero10_qwen_diff \
  --output-dir data/reasoning/smoke/libero10_qwen_diff_one \
  --max-requests 1
```

Then repeat run_smoke with `--max-requests 20` and a fresh output directory.
For the comparison condition, render `--recipe current_only_v1` into a separate
preview directory with otherwise matching settings and run the same query set.
If the server requires authentication, set its key in the client environment
and pass its variable **name** through `render_prompts.py --api-key-env NAME`.
Authorization values/headers are not written into config, payload or metadata.

The smoke runner verifies preview/config/recipe/artifact identities and selected
image bytes before calling the endpoint. It makes sequential calls, persists
completed attempts, and refuses existing output directories. It does not retry
or resume; use unit 5 for those capabilities. A complete run can still contain
invalid/error results. The CLI returns a nonzero exit status if either occurs.

```text
libero10_qwen_diff_one/
  manifest.json                    # Progress/counts, source preview, host/job
  config.json, recipe.json
  source/, images/                 # Copied inputs; portable debug artifacts
  requests/<original_pair_index>/
    request.json, prompt.json, prompt.txt
    request.body.json              # Exact HTTP JSON bytes, including base64
    response.body                  # Exact HTTP body, when received
    model_output.txt               # Verbatim assistant text, when present
    result.json                    # TraceResult with parsed trace or error
    trace.json                     # Present only for an accepted trace
    transport.json                 # Status, finish reason, hashes and timings
```

On a partial HTTP read, response.body contains the available bytes and result
records the incomplete-read error. Readable prompt.txt/typed prompt.json stay
separate from the large wire payload. Transport metadata records only explicit
nonsecret request headers and a small response-header allowlist. HTTP elapsed
time excludes image preparation, which is measured separately; it is not a
server-only model latency measurement. Client messages are still distinct from
the server's chat template/token sequence. Interruptions retain inputs and
completed records with status=interrupted; no resume behavior is implied.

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
their types/presence; unit 3 handles raw-output parsing and optional character
limits. Visual correctness requires review/evaluation. There are no phase labels
or forced same-phase constraints, and no policy-token budget is imposed yet.

## Configuration and provenance

`RunConfig` separates:

- `ModelIdentity`: configured model ID, optional revision/weights hash and
  deployment ID. Unknown values stay `null`; a configured identity is not proof
  of weights actually loaded by a remote server.
- `BackendConfig`: implementation name, endpoint, timeout and an optional
  **environment-variable name** for credentials. There is no API-key value or
  authorization-header field; credential-bearing endpoint URLs are rejected.
- `PromptRecipe`: recipe ID, version and effective template identity. Unit 3
  hashes the canonical recipe definition together with renderer/parser protocol
  versions and the trace JSON schema, and checks this identity before rendering.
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
those checks belong to the exporter/renderer/backend/runner. `save()` writes an ordinary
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

The step-4 smoke runner publishes linked request/config/prompt/response records
and exact image artifacts. Backend payload defaults and image serialization are
recorded; server-only defaults remain unverified. Larger resumable annotation
runs remain unit 5.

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

Step 3 validation: **162 reasoning tests passed** (106 existing tests and 56
prompt/parser/preview tests); Ruff lint/format checks passed. Coverage includes
current-only reference isolation, image ordering and source roles, editable
recipe identities/placeholders, exact instruction preservation, strict JSON and
code-fence policies, output limits, malformed/deeply nested responses, raw-text
and attempt preservation, provenance mismatches, portable CLI previews, selected
image checksums and refusal to overwrite existing previews. The core prompt
module and packaged recipes also import with site packages disabled.

Real previews under `data/reasoning/prompt_previews/libero10_differential_v1`
and `libero10_current_only_v1` use the **same 20 query IDs across 10 tasks**.
Each archives 70 original-pair PNGs for review; differential messages contain
four images per request, and current-only messages contain two current images.
Both previews passed full-message round trips, artifact hash checks and recipe/
config identity checks. Reports are in each preview's `validation.json`.
These are input previews only: **no VLM was called and no actual traces or
task-success results were produced**.

Step 4 validation on **allocation 72186 / worker-0 / 4 CPU / no GPU**:
**200 reasoning tests passed** (162 existing and 38 backend/smoke tests), with
Ruff lint/format checks passing. New tests use a real loopback HTTP server for
multimodal request serialization, exact PNG/JPEG bytes, authentication-header
handling, API-envelope/trace errors, unknown usage, finish reasons, timeout,
disconnect/partial reads, redirects, single-attempt behavior, artifact logging
and interruption handling. No vLLM installation or model SDK was needed.

An additional end-to-end mock-server run used **20 actual LIBERO query pairs
across 10 tasks per recipe**, making 40 HTTP calls total (80 differential image
parts and 40 current-only image parts). Request/response bytes, image hashes,
result provenance and all per-attempt artifact hashes matched. Mock trace text
is explicitly labeled MOCK and must not be used as research supervision or for
robot control. No model weights were loaded, and no visual reasoning quality or
rollout success was measured. Reports:

- `data/reasoning/validation/step4_cpu_72186.xml`
- `data/reasoning/validation/step4_72186/validation.json`
- `data/reasoning/validation/step4_72186/{differential,current_only}_v1_smoke/`

CUDA-driver follow-up on GPU allocation **72151 / worker-0 / H100 80 GB**:
reproduced the CUDA-13/PyTorch driver error in the original `.venv-vllm`.
Created `.venv-vllm-cu128` with vLLM 0.11.0, PyTorch 2.8.0+cu128 and Transformers
4.55.2. CUDA initialization, GPU matrix multiplication and the actual vLLM CUDA
RMSNorm kernel all passed on driver 570.133.20, as did the vLLM CLI version check
and `uv pip check`. Only small GPU tensors were used; no full VLM was loaded
because another process was already using about 47 GB of the GPU. The original
serving/training environments were not modified. Report and dependency snapshot:
`data/reasoning/validation/vllm_driver_72151/{validation.json,environment.txt}`.
