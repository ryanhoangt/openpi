"""Small sequential smoke runs against an external VLM; no retries or resume."""

import datetime
import hashlib
import json
import os
from pathlib import Path
import platform

from openpi.reasoning.backend import TRANSPORT_VERSION
from openpi.reasoning.backend import OpenAICompatibleBackend
from openpi.reasoning.backend import directory_image_loader
from openpi.reasoning.contracts import ArtifactRef
from openpi.reasoning.contracts import ReasoningRequest
from openpi.reasoning.contracts import RenderedPrompt
from openpi.reasoning.contracts import RunConfig
from openpi.reasoning.pairs import file_sha256
from openpi.reasoning.pairs import resolve_artifact
from openpi.reasoning.prompts import load_recipe
from openpi.reasoning.prompts import prompt_text
from openpi.reasoning.prompts import render_prompt


def _read_artifact(root, value):
    artifact = ArtifactRef.from_dict(value)
    data = resolve_artifact(root, artifact.uri).read_bytes()
    if hashlib.sha256(data).hexdigest() != artifact.sha256:
        raise ValueError(f"Preview artifact checksum mismatch: {artifact.name}")
    return artifact, data


def _copy(root, uri, data):
    destination = resolve_artifact(root, uri)
    if destination.exists() and destination.read_bytes() != data:
        raise ValueError("Conflicting smoke-run artifact paths")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(data)


def _artifact(root, name, path):
    return ArtifactRef(name=name, uri=path.relative_to(root).as_posix(), sha256=file_sha256(path)).to_dict()


def _json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_smoke(preview_dir: str | Path, output_dir: str | Path, *, max_requests: int = 1) -> dict:
    """Verify preview inputs, then persist every request/response on a fresh run.

    A complete manifest means calls finished, not that traces passed validation.
    Partial logs are retained on interruption; use a new directory for another run.
    """
    if type(max_requests) is not int or max_requests < 1:
        raise ValueError("max_requests must be a positive integer")
    preview, output = Path(preview_dir).expanduser(), Path(output_dir).expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh smoke output directory; no resume is implemented in unit 4")
    source_bytes = (preview / "manifest.json").read_bytes()
    source = json.loads(source_bytes)
    if (
        not isinstance(source, dict)
        or type(source.get("schema_version")) is not int
        or source["schema_version"] != 1
        or source.get("kind") != "reasoning_prompt_preview"
        or source.get("status") != "preview_only"
        or not isinstance(source.get("entries"), list)
        or not source["entries"]
        or type(source.get("request_count")) is not int
        or source.get("request_count") != len(source["entries"])
    ):
        raise ValueError("Expected a complete reasoning prompt preview")
    config_artifact, config_bytes = _read_artifact(preview, source["config"])
    recipe_artifact, recipe_bytes = _read_artifact(preview, source["recipe"])
    config = RunConfig.from_json(config_bytes.decode("utf-8"))
    recipe = load_recipe(resolve_artifact(preview, recipe_artifact.uri))
    if config.prompt != recipe.identity():
        raise ValueError("Preview recipe identity mismatch")
    if config.model.model_id == "preview-only" or config.backend.endpoint is None:
        raise ValueError("Render a new preview with an actual model ID and --endpoint before running inference")
    copied = [(config_artifact.uri, config_bytes), (recipe_artifact.uri, recipe_bytes)]
    for artifact in config.source_artifacts:
        _, data = _read_artifact(preview, artifact.to_dict())
        copied.append((artifact.uri, data))
    selected, ordinals, request_ids = [], set(), set()
    for entry in source["entries"][:max_requests]:
        if not isinstance(entry, dict):
            raise ValueError("Invalid preview entry")
        index = entry.get("pair_index")
        if type(index) is not int or index < 0 or index in ordinals:
            raise ValueError("Invalid/duplicate preview pair index")
        _, request_bytes = _read_artifact(preview, entry["request"])
        _, prompt_bytes = _read_artifact(preview, entry["prompt"])
        _, transcript_bytes = _read_artifact(preview, entry["transcript"])
        request = ReasoningRequest.from_json(request_bytes.decode("utf-8"))
        prompt = RenderedPrompt.from_json(prompt_bytes.decode("utf-8"))
        if request.request_id != entry.get("request_id") or request.request_id in request_ids:
            raise ValueError("Invalid/duplicate preview request identity")
        if prompt != render_prompt(request, config, recipe) or transcript_bytes.decode("utf-8") != prompt_text(prompt):
            raise ValueError("Preview messages do not match the recipe/config/request")
        selected.append((index, request, prompt))
        ordinals.add(index)
        request_ids.add(request.request_id)
    # Verify all selected image bytes before the first model request.
    images = {}
    for _, request, _ in selected:
        for observation in (request.current, *(ref.observation for ref in request.references)):
            for view in observation.views:
                if Path(view.uri).parts[0] != "images":
                    raise ValueError("Smoke images must use images/ artifact URIs")
                data = resolve_artifact(preview, view.uri).read_bytes()
                if hashlib.sha256(data).hexdigest() != view.sha256:
                    raise ValueError("Selected smoke image checksum mismatch")
                if view.uri in images and images[view.uri] != data:
                    raise ValueError("Conflicting smoke image bytes")
                images[view.uri] = data
    output.mkdir(parents=True)
    for uri, data in (*copied, *images.items(), ("source/preview_manifest.json", source_bytes)):
        _copy(output, uri, data)
    manifest = {
        "schema_version": 1,
        "kind": "reasoning_smoke",
        "status": "running",
        "transport_version": TRANSPORT_VERSION,
        "started_at_utc": datetime.datetime.now(datetime.UTC).isoformat(),
        "hostname": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
        "source_preview": _artifact(output, "source_preview", output / "source" / "preview_manifest.json"),
        "config": _artifact(output, "config", output / config_artifact.uri),
        "recipe": _artifact(output, "recipe", output / recipe_artifact.uri),
        "request_count": len(selected),
        "completed_count": 0,
        "counts": {"ok": 0, "invalid": 0, "error": 0},
        "entries": [],
    }
    _json(output / "manifest.json", manifest)
    backend = OpenAICompatibleBackend(directory_image_loader(output))
    try:
        for index, request, prompt in selected:
            record = output / "requests" / f"{index:06d}"
            request.save(record / "request.json")
            prompt.save(record / "prompt.json")
            (record / "prompt.txt").write_text(prompt_text(prompt), encoding="utf-8")
            attempt = backend.generate(request, config, recipe)
            (record / "request.body.json").write_bytes(attempt.request_body)
            if attempt.response_body is not None:
                (record / "response.body").write_bytes(attempt.response_body)
            if attempt.result.raw_response is not None:
                (record / "model_output.txt").write_text(attempt.result.raw_response, encoding="utf-8")
            attempt.result.save(record / "result.json")
            if attempt.result.trace is not None:
                attempt.result.trace.save(record / "trace.json")
            _json(record / "transport.json", attempt.metadata())
            artifacts = [_artifact(output, path.name, path) for path in sorted(record.iterdir()) if path.is_file()]
            manifest["entries"].append(
                {
                    "pair_index": index,
                    "request_id": request.request_id,
                    "status": attempt.result.status,
                    "artifacts": artifacts,
                }
            )
            manifest["completed_count"] += 1
            manifest["counts"][attempt.result.status] += 1
            _json(output / "manifest.json", manifest)
    except BaseException as failure:
        manifest["status"] = "interrupted"
        manifest["error"] = f"{type(failure).__name__}: {failure}"
        _json(output / "manifest.json", manifest)
        raise
    manifest["status"] = "complete"
    _json(output / "manifest.json", manifest)
    return manifest
