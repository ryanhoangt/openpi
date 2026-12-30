import base64
from collections.abc import Iterator
import contextlib
import dataclasses
import hashlib
from http.server import BaseHTTPRequestHandler
from http.server import ThreadingHTTPServer
import io
import json
from pathlib import Path
import runpy
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from PIL import Image
import pytest

from openpi.reasoning.backend import OpenAICompatibleBackend
from openpi.reasoning.backend import build_payload
from openpi.reasoning.backend import directory_image_loader
from openpi.reasoning.contracts import ArtifactRef
from openpi.reasoning.contracts import BackendConfig
from openpi.reasoning.contracts import ContextReference
from openpi.reasoning.contracts import DifferentialTrace
from openpi.reasoning.contracts import ImagePart
from openpi.reasoning.contracts import ImageView
from openpi.reasoning.contracts import ModelIdentity
from openpi.reasoning.contracts import Observation
from openpi.reasoning.contracts import ObservationRef
from openpi.reasoning.contracts import ReasoningRequest
from openpi.reasoning.contracts import RunConfig
from openpi.reasoning.contracts import SamplingConfig
from openpi.reasoning.contracts import TraceResult
from openpi.reasoning.pairs import PairManifest
from openpi.reasoning.pairs import PairSelection
from openpi.reasoning.pairs import file_sha256
from openpi.reasoning.prompts import load_recipe
from openpi.reasoning.prompts import render_prompt
from openpi.reasoning.smoke import run_smoke


@pytest.fixture
def trace():
    return DifferentialTrace(
        context_cue="Mock reference evidence.",
        visual_delta="Mock visible difference.",
        next_effect_action="Mock next-step guidance, not a real model judgment.",
        avoid_status="Mock status: incomplete.",
    )


@contextlib.contextmanager
def mock_server(trace: DifferentialTrace) -> Iterator[SimpleNamespace]:
    """Actual loopback HTTP, with configurable OpenAI-compatible replies."""
    state = SimpleNamespace(
        records=[],
        status=200,
        delay=0,
        truncate=False,
        disconnect=False,
        headers={},
        body=json.dumps(
            {
                "id": "mock-completion-1",
                "model": "mock-vlm",
                "choices": [{"message": {"role": "assistant", "content": trace.to_json()}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1500, "completion_tokens": 100},
            }
        ).encode(),
    )

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def do_POST(self):  # noqa: N802 - required by BaseHTTPRequestHandler
            body = self.rfile.read(int(self.headers["Content-Length"]))
            state.records.append((self.path, dict(self.headers), body))
            if state.disconnect:
                self.connection.shutdown(socket.SHUT_RDWR)
                self.connection.close()
                return
            if state.delay:
                time.sleep(state.delay)
            try:
                self.send_response(state.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(state.body) + (10 if state.truncate else 0)))
                for name, value in state.headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(state.body)
                self.wfile.flush()
                if state.truncate:
                    self.close_connection = True
            except (BrokenPipeError, ConnectionResetError):
                pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    state.endpoint = f"http://127.0.0.1:{server.server_port}/v1"
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    try:
        yield state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


@pytest.fixture
def api(trace):
    with mock_server(trace) as server:
        yield server


@pytest.fixture
def case(api):
    images = {}

    def observation(episode, prefix):
        views = []
        for index, camera in enumerate(("external", "wrist")):
            data = io.BytesIO()
            Image.new("RGB", (8, 6), color=(episode * 40, index * 100, 60)).save(data, format="PNG")
            encoded = data.getvalue()
            digest = hashlib.sha256(encoded).hexdigest()
            view = ImageView(
                image_id=f"{prefix}-{camera}",
                camera=camera,
                uri=f"images/{digest}.png",
                sha256=digest,
                width=8,
                height=6,
            )
            views.append(view)
            images[view.image_id] = encoded
        return Observation(
            source=ObservationRef(
                source_type="dataset", dataset_id="test/libero", task_id=0, episode_id=episode, frame_id=5
            ),
            views=tuple(views),
        )

    request = ReasoningRequest(
        request_id="test-pair",
        instruction='Put the mug on the plate.\nPreserve "quotes" and Cốc.',
        current=observation(0, "current"),
        references=(
            ContextReference(
                reference_id="demo-1",
                role="cross_episode_demo",
                observation=observation(1, "demo"),
                retrieval_rank=1,
                retrieval_score=0.9,
            ),
        ),
        source_fingerprint=hashlib.sha256(b"fixture-cache").hexdigest(),
    )
    recipe = load_recipe("differential_v1")
    config = RunConfig(
        run_id="mock-test",
        mode="offline",
        model=ModelIdentity(model_id="mock-vlm"),
        prompt=recipe.identity(),
        backend=BackendConfig(endpoint=api.endpoint, timeout_seconds=2),
    )
    return SimpleNamespace(
        request=request,
        recipe=recipe,
        config=config,
        images=images,
        backend=OpenAICompatibleBackend(lambda view: images[view.image_id]),
    )


@pytest.mark.parametrize(("recipe_name", "image_count"), [("differential_v1", 4), ("current_only_v1", 2)])
def test_actual_http_payload_preserves_messages_sampling_and_image_bytes(api, case, trace, recipe_name, image_count):
    recipe = load_recipe(recipe_name)
    config = dataclasses.replace(
        case.config,
        prompt=recipe.identity(),
        sampling=SamplingConfig(max_new_tokens=200, temperature=0.2, top_p=0.9, seed=42, stop=("END",)),
    )
    attempt = case.backend.generate(case.request, config, recipe, attempt=2)
    assert attempt.result.status == "ok"
    assert attempt.result.trace == trace
    assert attempt.result.attempt == 2
    assert attempt.result.prompt_tokens == 1500
    assert attempt.result.completion_tokens == 100
    assert attempt.result.server_model_id == "mock-vlm"
    assert attempt.result.server_response_id == "mock-completion-1"
    assert attempt.finish_reason == "stop"
    assert attempt.result.latency_ms > 0
    assert attempt.preparation_ms > 0
    path, headers, body = api.records[0]
    assert path == "/v1/chat/completions"
    assert headers["X-Request-Id"] == f"{case.request.fingerprint()}-2"
    assert body == attempt.request_body
    payload = json.loads(body)
    assert {
        key: payload[key] for key in ("model", "max_tokens", "temperature", "top_p", "seed", "stop", "n", "stream")
    } == {
        "model": "mock-vlm",
        "max_tokens": 200,
        "temperature": 0.2,
        "top_p": 0.9,
        "seed": 42,
        "stop": ["END"],
        "n": 1,
        "stream": False,
    }
    image_parts = []
    for logical, wire in zip(attempt.prompt.messages, payload["messages"], strict=True):
        assert logical.role == wire["role"]
        for part, sent in zip(logical.content, wire["content"], strict=True):
            if isinstance(part, ImagePart):
                assert sent["type"] == "image_url"
                prefix, encoded = sent["image_url"]["url"].split(",", 1)
                assert prefix == "data:image/png;base64"
                assert base64.b64decode(encoded, validate=True) == case.images[part.image.image_id]
                image_parts.append(part)
            else:
                assert sent == {"type": "text", "text": part.text}
    assert len(image_parts) == image_count
    assert attempt.response_body == api.body
    assert "response_format" not in payload
    assert attempt.metadata()["request_body_sha256"] == hashlib.sha256(body).hexdigest()
    attempt.result.require_inputs(case.request, config, attempt.prompt)


def test_authentication_uses_environment_but_is_not_logged(api, case, monkeypatch):
    secret = "unit-test-credential-not-real"
    monkeypatch.setenv("REASONING_TEST_KEY", secret)
    api.headers = {"X-Request-ID": "server-id", "Set-Cookie": "not-for-logs"}
    config = dataclasses.replace(
        case.config, backend=dataclasses.replace(case.config.backend, api_key_env="REASONING_TEST_KEY")
    )
    attempt = case.backend.generate(case.request, config, case.recipe)
    assert api.records[0][1]["Authorization"] == f"Bearer {secret}"
    assert secret not in json.dumps(attempt.metadata())
    assert secret not in attempt.request_body.decode()
    assert secret not in attempt.result.to_json()
    assert "Authorization" not in dict(attempt.request_headers)
    assert "Set-Cookie" not in dict(attempt.response_headers)
    assert dict(attempt.response_headers)["X-Request-ID"] == "server-id"


@pytest.mark.parametrize("status", [401, 429, 503])
def test_http_errors_are_recorded_without_retry(api, case, status):
    api.status = status
    api.body = b'{"error":{"message":"mock endpoint error"}}'
    api.headers = {"Retry-After": "3"}
    attempt = case.backend.generate(case.request, case.config, case.recipe)
    assert attempt.result.status == "error"
    assert str(status) in attempt.result.error
    assert attempt.result.raw_response is None
    assert attempt.response_body == api.body
    assert attempt.http_status == status
    assert len(api.records) == 1
    assert dict(attempt.response_headers)["Retry-After"] == "3"


@pytest.mark.parametrize("raw", ["not JSON", "{unfinished", '{"schema_version":1}'])
def test_invalid_model_text_stays_distinct_from_transport_errors(api, case, raw):
    body = json.loads(api.body)
    body["choices"][0]["message"]["content"] = raw
    api.body = json.dumps(body).encode()
    attempt = case.backend.generate(case.request, case.config, case.recipe)
    assert attempt.result.status == "invalid"
    assert attempt.result.raw_response == raw
    assert attempt.result.trace is None
    assert attempt.http_status == 200
    assert attempt.response_body == api.body


@pytest.mark.parametrize("finish", ["length", "content_filter", "tool_calls"])
def test_noncomplete_finish_reason_cannot_be_accepted_even_with_valid_json(api, case, finish):
    body = json.loads(api.body)
    body["choices"][0]["finish_reason"] = finish
    api.body = json.dumps(body).encode()
    attempt = case.backend.generate(case.request, case.config, case.recipe)
    assert attempt.result.status == "invalid"
    assert attempt.result.trace is None
    assert finish in attempt.result.error
    assert attempt.finish_reason == finish


@pytest.mark.parametrize("corruption", ["json", "choices", "role", "content", "usage", "finish", "model", "duplicate"])
def test_bad_api_envelopes_preserve_exact_raw_body(api, case, corruption):
    body = json.loads(api.body)
    if corruption == "json":
        api.body = b"invalid response JSON"
    elif corruption == "choices":
        body["choices"] = []
    elif corruption == "role":
        body["choices"][0]["message"]["role"] = "user"
    elif corruption == "content":
        body["choices"][0]["message"]["content"] = ["unsupported"]
    elif corruption == "usage":
        body["usage"]["prompt_tokens"] = True
    elif corruption == "finish":
        del body["choices"][0]["finish_reason"]
    elif corruption == "model":
        body["model"] = False
    elif corruption == "duplicate":
        api.body = b'{"choices":[],"choices":[]}'
    if corruption not in ("json", "duplicate"):
        api.body = json.dumps(body).encode()
    attempt = case.backend.generate(case.request, case.config, case.recipe)
    assert attempt.result.status == "error"
    assert "envelope" in attempt.result.error
    assert attempt.response_body == api.body


def test_unknown_usage_and_null_text_are_explicit(api, case):
    body = json.loads(api.body)
    body["usage"] = None
    body["choices"][0]["message"]["content"] = None
    api.body = json.dumps(body).encode()
    attempt = case.backend.generate(case.request, case.config, case.recipe)
    assert attempt.result.status == "invalid"
    assert attempt.result.prompt_tokens is None
    assert attempt.result.completion_tokens is None
    assert attempt.result.raw_response == ""


def test_timeout_returns_a_transport_error_and_keeps_allocation_unblocked(api, case):
    api.delay = 0.1
    config = dataclasses.replace(case.config, backend=dataclasses.replace(case.config.backend, timeout_seconds=0.01))
    attempt = case.backend.generate(case.request, config, case.recipe)
    assert attempt.result.status == "error"
    assert "transport failure" in attempt.result.error
    assert attempt.response_body is None
    assert len(api.records) == 1


@pytest.mark.parametrize("failure", ["disconnect", "truncate", "redirect"])
def test_connection_failures_and_redirects_are_not_hidden(api, case, failure):
    if failure == "redirect":
        api.status = 302
        api.headers = {"Location": api.endpoint + "/elsewhere"}
    else:
        setattr(api, failure, True)
    attempt = case.backend.generate(case.request, case.config, case.recipe)
    assert attempt.result.status == "error"
    assert len(api.records) == 1
    if failure == "truncate":
        assert attempt.response_body == api.body
        assert "Incomplete" in attempt.result.error


def test_bad_local_inputs_fail_before_any_http_request(api, case, monkeypatch):
    config = dataclasses.replace(
        case.config, backend=dataclasses.replace(case.config.backend, api_key_env="ABSENT_REASONING_KEY")
    )
    monkeypatch.delenv("ABSENT_REASONING_KEY", raising=False)
    with pytest.raises(ValueError, match="API-key environment"):
        case.backend.generate(case.request, config, case.recipe)
    bad_backend = OpenAICompatibleBackend(lambda view: b"wrong image bytes")
    with pytest.raises(ValueError, match="checksum"):
        bad_backend.generate(case.request, case.config, case.recipe)
    changed_recipe = dataclasses.replace(case.recipe, version="another-version")
    with pytest.raises(ValueError, match="prompt identity"):
        case.backend.generate(case.request, case.config, changed_recipe)
    with pytest.raises(ValueError, match="Payload config"):
        build_payload(
            render_prompt(case.request, case.config, case.recipe),
            dataclasses.replace(case.config, run_id="other"),
            lambda view: case.images[view.image_id],
        )
    assert not api.records


@pytest.mark.parametrize("uri", ["../outside.png", "/tmp/outside.png", "images\\outside.png"])
def test_directory_loader_is_local_and_bundle_scoped(case, tmp_path, uri):
    loader = directory_image_loader(tmp_path)
    with pytest.raises(ValueError, match="bundle-relative"):
        loader(dataclasses.replace(case.request.current.views[0], uri=uri))


@pytest.fixture
def preview(case, tmp_path):
    root = tmp_path / "pairs"
    (root / "images").mkdir(parents=True)
    for observation in (case.request.current, *(reference.observation for reference in case.request.references)):
        for view in observation.views:
            (root / view.uri).write_bytes(case.images[view.image_id])
    (root / "pairs.jsonl").write_text(json.dumps(case.request.to_dict()) + "\n")
    source = {
        "schema_version": 1,
        "kind": "pi05_dataset_retrieval",
        "status": "complete",
        "fingerprint": case.request.source_fingerprint,
        "entries": [
            {
                "ordinal": 0,
                "episode": {"dataset_id": "test/libero", "task_id": 0, "episode_id": 0},
                "file": "episode_000000.npz",
                "sha256": hashlib.sha256(b"fixture").hexdigest(),
                "queries": 1,
                "prompt": case.request.instruction,
            }
        ],
    }
    (root / "source").mkdir()
    (root / "source/manifest.json").write_text(json.dumps(source))
    PairManifest(
        source_cache_manifest=ArtifactRef(
            name="cache", uri="source/manifest.json", sha256=file_sha256(root / "source/manifest.json")
        ),
        source_fingerprint=case.request.source_fingerprint,
        selection=PairSelection(),
        partition="evaluation",
        pairs=ArtifactRef(name="pairs", uri="pairs.jsonl", sha256=file_sha256(root / "pairs.jsonl")),
        pair_count=1,
        image_count=4,
        image_encoder="test-png",
    ).save(root / "manifest.json")
    repo = Path(__file__).resolve().parents[3]
    module = runpy.run_path(str(repo / "scripts/reasoning/render_prompts.py"))
    output = tmp_path / "preview"
    module["write_preview"](
        SimpleNamespace(
            pairs_dir=root,
            output_dir=output,
            recipe="differential_v1",
            model_id="mock-vlm",
            model_revision="mock-revision",
            endpoint=case.config.backend.endpoint,
            run_id="mock-test",
            max_new_tokens=512,
            temperature=0.0,
            seed=42,
            max_requests=1,
            max_queries_per_episode=2,
            timeout_seconds=2,
            api_key_env=None,
        )
    )
    return output


@pytest.mark.parametrize(
    ("status", "finish", "expected"), [(200, "stop", "ok"), (200, "length", "invalid"), (503, "stop", "error")]
)
def test_smoke_persists_full_wire_body_results_and_artifact_hashes(api, preview, tmp_path, status, finish, expected):
    api.status = status
    body = json.loads(api.body)
    body["choices"][0]["finish_reason"] = finish
    api.body = json.dumps(body).encode()
    output = tmp_path / "smoke"
    manifest = run_smoke(preview, output)
    assert manifest["status"] == "complete"
    assert manifest["completed_count"] == 1
    assert manifest["counts"][expected] == 1
    entry = manifest["entries"][0]
    record = output / "requests/000000"
    assert (record / "request.body.json").read_bytes() == api.records[0][2]
    assert (record / "response.body").read_bytes() == api.body
    result = TraceResult.load(record / "result.json")
    assert result.status == expected
    assert (record / "trace.json").exists() is (expected == "ok")
    metadata = json.loads((record / "transport.json").read_text())
    assert metadata["http_status"] == status
    assert metadata["auto_retries"] == 0
    for artifact in entry["artifacts"]:
        assert file_sha256(output / artifact["uri"]) == artifact["sha256"]
    with pytest.raises(FileExistsError, match="fresh smoke"):
        run_smoke(preview, output)


def test_changed_preview_is_rejected_before_remote_generation(api, preview, tmp_path):
    path = preview / "requests/000000/prompt.json"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="checksum"):
        run_smoke(preview, tmp_path / "smoke")
    assert not api.records
    assert not (tmp_path / "smoke").exists()


def test_smoke_cli_uses_http_and_returns_nonzero_for_invalid_output(api, preview, tmp_path):
    body = json.loads(api.body)
    body["choices"][0]["message"]["content"] = "bad model output"
    api.body = json.dumps(body).encode()
    repo = Path(__file__).resolve().parents[3]
    script = repo / "scripts/reasoning/run_smoke.py"
    argv = [str(script), "--preview-dir", str(preview), "--output-dir", str(tmp_path / "cli-smoke")]
    code = f"import sys,runpy; sys.path.insert(0,{str(repo / 'src')!r}); sys.argv={argv!r}; runpy.run_path({str(script)!r},run_name='__main__')"
    process = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert process.returncode == 1
    assert json.loads(process.stdout)["counts"]["invalid"] == 1
    assert len(api.records) == 1


def test_backend_import_does_not_require_a_model_sdk():
    src = str(Path(__file__).resolve().parents[2])
    code = f"import sys; sys.path.insert(0,{src!r}); from openpi.reasoning.backend import OpenAICompatibleBackend; assert not {{'torch','jax','numpy','PIL','httpx','openai'}} & sys.modules.keys()"
    subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True, check=True)


def test_jpeg_is_sent_without_recompression(case):
    raw = io.BytesIO()
    Image.new("RGB", (8, 6), color=(40, 50, 60)).save(raw, format="JPEG")
    data = raw.getvalue()
    view = dataclasses.replace(
        case.request.current.views[0], sha256=hashlib.sha256(data).hexdigest(), uri="images/current.jpg"
    )
    current = dataclasses.replace(case.request.current, views=(view,))
    request = dataclasses.replace(case.request, current=current, references=())
    recipe = load_recipe("current_only_v1")
    config = dataclasses.replace(case.config, prompt=recipe.identity())
    payload = build_payload(render_prompt(request, config, recipe), config, lambda image: data)
    image_part = next(part for part in payload["messages"][1]["content"] if part["type"] == "image_url")
    prefix, encoded = image_part["image_url"]["url"].split(",", 1)
    assert prefix == "data:image/jpeg;base64"
    assert base64.b64decode(encoded) == data


def test_malformed_preview_manifest_does_not_trigger_a_request(api, preview, tmp_path):
    (preview / "manifest.json").write_text("[]")
    with pytest.raises(ValueError, match="complete reasoning prompt preview"):
        run_smoke(preview, tmp_path / "smoke")
    assert not api.records


def test_interrupted_smoke_preserves_inputs_and_marks_manifest(api, preview, tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise RuntimeError("mock interruption")

    monkeypatch.setattr(OpenAICompatibleBackend, "generate", fail)
    output = tmp_path / "smoke"
    with pytest.raises(RuntimeError, match="mock interruption"):
        run_smoke(preview, output)
    manifest = json.loads((output / "manifest.json").read_text())
    assert manifest["status"] == "interrupted"
    assert manifest["completed_count"] == 0
    assert (output / "requests/000000/prompt.json").exists()
    assert not api.records
