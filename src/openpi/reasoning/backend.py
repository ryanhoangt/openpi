"""Synchronous OpenAI-compatible multimodal client, with exact attempt records."""

import base64
from collections.abc import Callable
import dataclasses
import datetime
import hashlib
import http.client
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Protocol
import urllib.error
import urllib.parse
import urllib.request

from openpi.reasoning.contracts import ImagePart
from openpi.reasoning.contracts import ImageView
from openpi.reasoning.contracts import ReasoningRequest
from openpi.reasoning.contracts import RenderedPrompt
from openpi.reasoning.contracts import RunConfig
from openpi.reasoning.contracts import TextPart
from openpi.reasoning.contracts import TraceResult
from openpi.reasoning.prompts import RecipeDefinition
from openpi.reasoning.prompts import parse_response
from openpi.reasoning.prompts import render_prompt

TRANSPORT_VERSION = "openai_compatible_http_v1"
ImageLoader = Callable[[ImageView], bytes]


def directory_image_loader(directory: str | Path) -> ImageLoader:
    """Resolve local artifacts; online callers can supply an in-memory loader."""
    root = Path(directory).resolve()

    def load(view):
        relative = Path(view.uri)
        path = (root / relative).resolve()
        if relative.is_absolute() or ".." in relative.parts or "\\" in view.uri or not path.is_relative_to(root):
            raise ValueError("Expected a bundle-relative image artifact")
        return path.read_bytes()

    return load


def _data_uri(view, loader):
    from PIL import Image

    data = loader(view)
    if not isinstance(data, bytes) or hashlib.sha256(data).hexdigest() != view.sha256:
        raise ValueError("Image bytes do not match the rendered prompt checksum")
    with Image.open(io.BytesIO(data)) as image:
        if image.mode != "RGB" or image.size != (view.width, view.height) or image.format not in ("PNG", "JPEG"):
            raise ValueError("Expected an RGB PNG/JPEG matching the declared image dimensions")
        mime = {"PNG": "image/png", "JPEG": "image/jpeg"}[image.format]
        image.verify()
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def build_payload(prompt: RenderedPrompt, config: RunConfig, image_loader: ImageLoader) -> dict:
    """Preserve message/part order and original encoded image bytes exactly."""
    if prompt.config_sha256 != config.fingerprint():
        raise ValueError("Payload config identity mismatch")
    messages = []
    encoded_images = {}
    for message in prompt.messages:
        content = []
        for part in message.content:
            if isinstance(part, TextPart):
                content.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                view = part.image
                key = (view.sha256, view.width, view.height)
                if key not in encoded_images:
                    encoded_images[key] = _data_uri(view, image_loader)
                content.append({"type": "image_url", "image_url": {"url": encoded_images[key]}})
        messages.append({"role": message.role, "content": content})
    payload = {
        "model": config.model.model_id,
        "messages": messages,
        "max_tokens": config.sampling.max_new_tokens,
        "temperature": config.sampling.temperature,
        "top_p": config.sampling.top_p,
        "n": 1,
        "stream": False,
    }
    if config.sampling.seed is not None:
        payload["seed"] = config.sampling.seed
    if config.sampling.stop:
        payload["stop"] = list(config.sampling.stop)
    return payload


@dataclasses.dataclass(frozen=True)
class GenerationAttempt:
    result: TraceResult
    prompt: RenderedPrompt
    request_url: str
    request_body: bytes
    response_body: bytes | None
    http_status: int | None
    finish_reason: str | None
    request_headers: tuple[tuple[str, str], ...]
    response_headers: tuple[tuple[str, str], ...]
    started_at_utc: str
    preparation_ms: float

    def metadata(self) -> dict:
        return {
            "schema_version": 1,
            "kind": "reasoning_http_attempt",
            "transport_version": TRANSPORT_VERSION,
            "python_version": sys.version.split()[0],
            "method": "POST",
            "url": self.request_url,
            "started_at_utc": self.started_at_utc,
            "request_headers": dict(self.request_headers),
            "response_headers": dict(self.response_headers),
            "request_body_sha256": hashlib.sha256(self.request_body).hexdigest(),
            "response_body_sha256": None
            if self.response_body is None
            else hashlib.sha256(self.response_body).hexdigest(),
            "http_status": self.http_status,
            "finish_reason": self.finish_reason,
            "preparation_ms": self.preparation_ms,
            "http_elapsed_ms": self.result.latency_ms,
            "status": self.result.status,
            "image_encoding": "original_png_or_jpeg_base64_data_uri",
            "auto_retries": 0,
            "follow_redirects": False,
            "environment_proxies": False,
            "server_defaults_verified": False,
        }


class ReasoningBackend(Protocol):
    def generate(
        self, request: ReasoningRequest, config: RunConfig, recipe: RecipeDefinition, *, attempt: int = 1
    ) -> GenerationAttempt: ...


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate response JSON field: {key}")
        value[key] = item
    return value


def _nonfinite(value):
    raise ValueError(f"Non-finite response JSON value: {value}")


def _completion(body):
    value = json.loads(body, object_pairs_hook=_unique_object, parse_constant=_nonfinite)
    if not isinstance(value, dict) or not isinstance(value.get("choices"), list) or len(value["choices"]) != 1:
        raise ValueError("Expected exactly one chat completion choice")
    choice = value["choices"][0]
    if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
        raise ValueError("Missing assistant completion message")
    message = choice["message"]
    if message.get("role") != "assistant":
        raise ValueError("Expected an assistant completion message")
    text = message.get("content")
    if text is not None and not isinstance(text, str):
        raise ValueError("Expected assistant content to be text or null")
    finish = choice.get("finish_reason")
    if not isinstance(finish, str) or not finish.strip():
        raise ValueError("Missing completion finish_reason")
    fields = {"server_model_id": value.get("model"), "server_response_id": value.get("id")}
    for name, item in fields.items():
        if item is not None and (not isinstance(item, str) or not item.strip() or "\x00" in item):
            raise ValueError(f"Invalid completion {name}")
    usage = value.get("usage")
    if usage is not None and not isinstance(usage, dict):
        raise ValueError("Invalid completion usage object")
    for key in ("prompt_tokens", "completion_tokens"):
        count = None if usage is None else usage.get(key)
        if count is not None and (type(count) is not int or count < 0):
            raise ValueError(f"Invalid completion usage: {key}")
        fields[key] = count
    return text, finish, fields


class OpenAICompatibleBackend:
    """One synchronous non-streaming call; no model loading or automatic retry."""

    def __init__(self, image_loader: ImageLoader):
        self.image_loader = image_loader

    def generate(self, request, config, recipe, *, attempt=1) -> GenerationAttempt:
        if config.backend.implementation != "openai_compatible" or config.backend.endpoint is None:
            raise ValueError("Configure an openai_compatible backend with an API base endpoint")
        base = config.backend.endpoint.rstrip("/")
        parsed = urllib.parse.urlsplit(base)
        if parsed.port is not None and parsed.port < 1:
            raise ValueError("Backend port must be positive")
        if base.endswith("/chat/completions"):
            raise ValueError("Endpoint must be an API base URL, usually http://HOST:PORT/v1")
        if type(attempt) is not int or attempt < 1:
            raise ValueError("Attempt numbers must be positive integers")
        started_at = datetime.datetime.now(datetime.UTC).isoformat()
        preparation_start = time.perf_counter()
        prompt = render_prompt(request, config, recipe)
        payload = build_payload(prompt, config, self.image_loader)
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "X-Request-ID": f"{request.fingerprint()}-{attempt}",
        }
        public_headers = tuple(headers.items())
        if config.backend.api_key_env is not None:
            key = os.environ.get(config.backend.api_key_env)
            if not key or "\r" in key or "\n" in key:
                raise ValueError("Configured API-key environment variable is missing, empty or invalid")
            headers["Authorization"] = f"Bearer {key}"
        url = base + "/chat/completions"
        http_request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())
        preparation_ms = (time.perf_counter() - preparation_start) * 1000
        start = time.perf_counter()
        response_body = None
        status = None
        response_headers = ()
        error = None
        try:
            try:
                response = opener.open(http_request, timeout=config.backend.timeout_seconds)
            except urllib.error.HTTPError as failure:
                response = failure
            with response:
                status = response.status
                response_headers = tuple(
                    (name, response.headers[name])
                    for name in ("Content-Type", "X-Request-ID", "Retry-After")
                    if name in response.headers
                )
                response_body = response.read()
            if status != 200:
                error = f"Chat completion HTTP status {status}"
        except http.client.IncompleteRead as failure:
            response_body = failure.partial
            error = "Incomplete HTTP response body"
        except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as failure:
            error = f"Chat completion transport failure: {type(failure).__name__}"
        elapsed_ms = (time.perf_counter() - start) * 1000
        finish = None
        result = None
        if error is None:
            try:
                text, finish, fields = _completion(response_body)
                result = parse_response(
                    text if text is not None else "",
                    request=request,
                    config=config,
                    prompt=prompt,
                    recipe=recipe,
                    attempt=attempt,
                    latency_ms=elapsed_ms,
                    **fields,
                )
                if finish != "stop" or text is None:
                    reason = f"Incomplete/non-text generation: finish_reason={finish}"
                    if result.error is not None:
                        reason += f"; {result.error}"
                    result = dataclasses.replace(result, status="invalid", trace=None, error=reason)
            except (ValueError, RecursionError) as failure:
                error = f"Invalid chat completion envelope: {failure}"
        if error is not None:
            result = TraceResult(
                request_id=request.request_id,
                request_sha256=request.fingerprint(),
                run_id=config.run_id,
                config_sha256=config.fingerprint(),
                rendered_prompt_sha256=prompt.fingerprint(),
                status="error",
                attempt=attempt,
                error=error,
                latency_ms=elapsed_ms,
            )
        result.require_inputs(request, config, prompt)
        return GenerationAttempt(
            result=result,
            prompt=prompt,
            request_url=url,
            request_body=body,
            response_body=response_body,
            http_status=status,
            finish_reason=finish,
            request_headers=public_headers,
            response_headers=response_headers,
            started_at_utc=started_at,
            preparation_ms=preparation_ms,
        )
