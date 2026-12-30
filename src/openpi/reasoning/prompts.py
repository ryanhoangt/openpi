"""Versioned prompt recipes and output validation, without a VLM dependency."""

import dataclasses
import hashlib
from importlib import resources
import json
from pathlib import Path
import re
from string import Template
from typing import Literal

from openpi.reasoning.contracts import DifferentialTrace
from openpi.reasoning.contracts import ImagePart
from openpi.reasoning.contracts import PromptMessage
from openpi.reasoning.contracts import PromptRecipe
from openpi.reasoning.contracts import ReasoningRequest
from openpi.reasoning.contracts import RenderedPrompt
from openpi.reasoning.contracts import RunConfig
from openpi.reasoning.contracts import TextPart
from openpi.reasoning.contracts import TraceResult
from openpi.reasoning.serialization import Contract
from openpi.reasoning.serialization import VersionedContract

RENDERER_VERSION = "reasoning_messages_v1"
PARSER_VERSION = "reasoning_json_v1"
_TRACE_FIELDS = ("context_cue", "visual_delta", "next_effect_action", "avoid_status")


def trace_json_schema() -> dict:
    """Output shape shared by both recipes; this is not visual-quality scoring."""
    return {
        "type": "object",
        "properties": {
            "schema_version": {"type": "integer", "const": 1},
            **{name: {"type": "string", "minLength": 1} for name in _TRACE_FIELDS},
            "uncertainty": {"type": ["string", "null"], "minLength": 1},
        },
        "required": ["schema_version", *_TRACE_FIELDS],
        "additionalProperties": False,
    }


@dataclasses.dataclass(frozen=True, kw_only=True)
class OutputPolicy(Contract):
    allow_json_fence: bool = True
    max_response_characters: int = 32768
    max_field_characters: int | None = None
    max_total_characters: int | None = None

    def _validate(self):
        for name in ("max_response_characters", "max_field_characters", "max_total_characters"):
            if (value := getattr(self, name)) is not None and value < 1:
                raise ValueError(f"{name} must be positive")


def _template(text, allowed, required, name):
    template = Template(text)
    if not text.strip() or not template.is_valid():
        raise ValueError(f"Invalid {name} template")
    identifiers = set(template.get_identifiers())
    if identifiers - allowed or required - identifiers:
        raise ValueError(f"Unsupported or missing placeholders in {name}: {sorted(identifiers)}")


@dataclasses.dataclass(frozen=True, kw_only=True)
class RecipeDefinition(VersionedContract):
    """Editable recipe data. Identity includes templates, policies and protocol.

    Templates use string.Template placeholders, not Python expressions. Text
    inserted into a placeholder is never interpolated a second time.
    """

    recipe_id: str
    version: str
    input_mode: Literal["current_only", "differential"]
    system_template: str
    user_template: str
    current_label_template: str
    reference_label_template: str | None = None
    image_order: Literal["reference_first", "current_first"] = "reference_first"
    output_policy: OutputPolicy = dataclasses.field(default_factory=OutputPolicy)

    def _validate(self):
        if not self.recipe_id.strip() or not self.version.strip():
            raise ValueError("Recipe needs an ID and version")
        _template(self.system_template, {"trace_schema"}, {"trace_schema"}, "system")
        _template(self.user_template, {"instruction_json"}, {"instruction_json"}, "user")
        _template(self.current_label_template, {"camera"}, {"camera"}, "current label")
        if self.input_mode == "differential" and self.reference_label_template is None:
            raise ValueError("Differential recipes need a reference label template")
        if self.reference_label_template is not None:
            allowed = {"reference_index", "reference_role", "camera"}
            _template(self.reference_label_template, allowed, allowed, "reference label")

    def identity(self) -> PromptRecipe:
        definition = {
            "definition": self.to_dict(),
            "renderer_version": RENDERER_VERSION,
            "parser_version": PARSER_VERSION,
            "trace_schema": trace_json_schema(),
        }
        encoded = json.dumps(definition, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        return PromptRecipe(
            recipe_id=self.recipe_id, version=self.version, template_sha256=hashlib.sha256(encoded.encode()).hexdigest()
        )


def load_recipe(name_or_path: str | Path) -> RecipeDefinition:
    """Load an explicit JSON path or the packaged current_only_v1/differential_v1."""
    if isinstance(name_or_path, Path) or str(name_or_path).endswith(".json"):
        return RecipeDefinition.load(Path(name_or_path).expanduser())
    if name_or_path not in ("current_only_v1", "differential_v1"):
        raise ValueError("Unknown built-in recipe; use current_only_v1, differential_v1, or an explicit JSON path")
    text = resources.files("openpi.reasoning").joinpath("recipes", f"{name_or_path}.json").read_text(encoding="utf-8")
    return RecipeDefinition.from_json(text)


def _require_recipe(recipe, config):
    if config.prompt != recipe.identity():
        raise ValueError("Run config prompt identity does not match the loaded recipe")


def render_prompt(request: ReasoningRequest, config: RunConfig, recipe: RecipeDefinition) -> RenderedPrompt:
    """Build exact ordered client messages for either offline or online requests.

    Source IDs, scores, filenames and artifact hashes stay in debug metadata;
    they are not inserted into the VLM's text prompt. This function does no I/O.
    """
    _require_recipe(recipe, config)
    if recipe.input_mode == "differential" and not request.references:
        raise ValueError("Differential reasoning requires at least one reference observation")
    current_parts, reference_parts = [], []
    for view in request.current.views:
        label = Template(recipe.current_label_template).substitute(camera=view.camera)
        current_parts.extend(
            (TextPart(text=label), ImagePart(image=view, source_image_id=view.image_id, role="current"))
        )
    if recipe.input_mode == "differential":
        for index, reference in enumerate(request.references, start=1):
            for view in reference.observation.views:
                label = Template(recipe.reference_label_template).substitute(
                    reference_index=index, reference_role=reference.role, camera=view.camera
                )
                reference_parts.extend(
                    (
                        TextPart(text=label),
                        ImagePart(
                            image=view,
                            source_image_id=view.image_id,
                            role="reference",
                            reference_id=reference.reference_id,
                        ),
                    )
                )
    groups = (
        (reference_parts, current_parts)
        if recipe.image_order == "reference_first"
        else (current_parts, reference_parts)
    )
    system = Template(recipe.system_template).substitute(trace_schema=json.dumps(trace_json_schema(), indent=2))
    user = Template(recipe.user_template).substitute(
        instruction_json=json.dumps(request.instruction, ensure_ascii=False)
    )
    prompt = RenderedPrompt(
        request_id=request.request_id,
        request_sha256=request.fingerprint(),
        config_sha256=config.fingerprint(),
        messages=(
            PromptMessage(role="system", content=(TextPart(text=system),)),
            PromptMessage(role="user", content=(TextPart(text=user), *(part for group in groups for part in group))),
        ),
    )
    prompt.require_request(request, config)
    return prompt


def prompt_text(prompt: RenderedPrompt) -> str:
    """Readable debug transcript; image markers are not literal VLM text tokens."""
    lines = []
    for message in prompt.messages:
        lines.append(f"=== {message.role.upper()} ===")
        for part in message.content:
            if isinstance(part, TextPart):
                lines.append(part.text)
            else:
                lines.append(
                    f"[IMAGE role={part.role} camera={part.image.camera} "
                    f"uri={part.image.uri} sha256={part.image.sha256}]"
                )
    return "\n\n".join(lines) + "\n"


class TraceValidationError(ValueError):
    """A response failed format/schema/length checks; no repair was attempted."""


def parse_trace(raw_response: str, recipe: RecipeDefinition) -> DifferentialTrace:
    """Accept one JSON object, optionally in a single complete JSON code fence.

    No prose extraction, required-field filling, substring recovery or semantic
    judging is performed. The caller retains the original response separately.
    """
    if not isinstance(raw_response, str):
        raise TraceValidationError("Expected response text")
    policy = recipe.output_policy
    if len(raw_response) > policy.max_response_characters:
        raise TraceValidationError("Response exceeds max_response_characters")
    content = raw_response.strip()
    if content.startswith("```"):
        if not policy.allow_json_fence:
            raise TraceValidationError("JSON code fences are disabled by the recipe")
        match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", content, flags=re.DOTALL | re.IGNORECASE)
        if match is None:
            raise TraceValidationError("Expected a single complete JSON code fence without extra text")
        content = match[1]
    try:
        trace = DifferentialTrace.from_json(content)
    except (ValueError, RecursionError) as error:
        raise TraceValidationError(f"Invalid trace JSON/schema: {error}") from error
    values = [getattr(trace, name) for name in (*_TRACE_FIELDS, "uncertainty") if getattr(trace, name) is not None]
    if policy.max_field_characters is not None and any(len(value) > policy.max_field_characters for value in values):
        raise TraceValidationError("Trace exceeds max_field_characters")
    if policy.max_total_characters is not None and sum(map(len, values)) > policy.max_total_characters:
        raise TraceValidationError("Trace exceeds max_total_characters")
    return trace


def parse_response(
    raw_response: str,
    *,
    request: ReasoningRequest,
    config: RunConfig,
    prompt: RenderedPrompt,
    recipe: RecipeDefinition,
    attempt: int = 1,
    latency_ms: float | None = None,
    prompt_tokens: int | None = None,
    completion_tokens: int | None = None,
    server_model_id: str | None = None,
    server_response_id: str | None = None,
) -> TraceResult:
    """Record valid/invalid model output with untouched raw text and provenance.

    Input/config mismatches are caller errors and raise rather than becoming
    invalid model-output records. Transport failures belong to the VLM backend.
    """
    if prompt != render_prompt(request, config, recipe):
        raise ValueError("Rendered prompt does not match the recipe/input messages")
    if not isinstance(raw_response, str):
        raise ValueError("Expected response text before recording a model output")
    try:
        trace, error, status = parse_trace(raw_response, recipe), None, "ok"
    except TraceValidationError as failure:
        trace, error, status = None, str(failure), "invalid"
    result = TraceResult(
        request_id=request.request_id,
        request_sha256=request.fingerprint(),
        run_id=config.run_id,
        config_sha256=config.fingerprint(),
        rendered_prompt_sha256=prompt.fingerprint(),
        status=status,
        attempt=attempt,
        trace=trace,
        raw_response=raw_response,
        error=error,
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        server_model_id=server_model_id,
        server_response_id=server_response_id,
    )
    result.require_inputs(request, config, prompt)
    return result
