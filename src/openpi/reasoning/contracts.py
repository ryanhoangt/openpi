"""Version-one reasoning inputs, traces, configuration, and debug records.

These types deliberately do not depend on RA-VLA, LeRobot, Torch, JAX, an HTTP
client, or a particular VLM. Hint providers and inference are later units.
"""

import dataclasses
import re
from typing import Literal
from urllib.parse import urlsplit

from openpi.reasoning.serialization import Contract
from openpi.reasoning.serialization import VersionedContract


def _text(value: str, name: str) -> None:
    if not value.strip() or "\x00" in value:
        raise ValueError(f"{name}: expected nonempty text without null characters")


def _digest(value: str, name: str) -> None:
    if re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{name}: expected a lowercase SHA-256 digest")


def _nonnegative(value: int | float, name: str) -> None:
    if value < 0:
        raise ValueError(f"{name}: expected a nonnegative value")


@dataclasses.dataclass(frozen=True, kw_only=True)
class ObservationRef(Contract):
    """A dataset frame or a numbered online observation within an episode.

    Dataset episode/task IDs are local to dataset_id. Online episode IDs are
    local to session_id; frame_id is the observation sequence within that episode.
    """

    source_type: Literal["dataset", "online"]
    episode_id: int
    frame_id: int
    dataset_id: str | None = None
    session_id: str | None = None
    task_id: int | None = None

    def _validate(self):
        _nonnegative(self.episode_id, "episode_id")
        _nonnegative(self.frame_id, "frame_id")
        if self.task_id is not None:
            _nonnegative(self.task_id, "task_id")
        namespace = self.dataset_id if self.source_type == "dataset" else self.session_id
        other = self.session_id if self.source_type == "dataset" else self.dataset_id
        if namespace is None or other is not None:
            raise ValueError("Source needs exactly its dataset_id or session_id")
        _text(namespace, "source namespace")

    def episode_key(self) -> tuple[str, str, int]:
        return (self.source_type, self.dataset_id or self.session_id, self.episode_id)


@dataclasses.dataclass(frozen=True, kw_only=True)
class ImageView(Contract):
    """A particular RGB image artifact, in its declared pixel coordinate system.

    sha256 identifies the encoded image bytes at uri. Width/height describe the
    decoded artifact after any resize/rotation/overlay, not the original camera.
    Image order in an observation/message is significant.
    """

    image_id: str
    camera: str
    uri: str
    sha256: str
    width: int
    height: int

    def _validate(self):
        for name in ("image_id", "camera", "uri"):
            _text(getattr(self, name), name)
        _digest(self.sha256, "image sha256")
        if min(self.width, self.height) < 1:
            raise ValueError("Image dimensions must be positive")


@dataclasses.dataclass(frozen=True, kw_only=True)
class Observation(Contract):
    source: ObservationRef
    views: tuple[ImageView, ...]

    def _validate(self):
        if not self.views or len({view.camera for view in self.views}) != len(self.views):
            raise ValueError("Observation needs nonempty views with unique cameras")
        if len({view.image_id for view in self.views}) != len(self.views):
            raise ValueError("Duplicate image IDs in observation")


@dataclasses.dataclass(frozen=True, kw_only=True)
class ContextReference(Contract):
    reference_id: str
    role: Literal["cross_episode_demo", "in_episode_history"]
    observation: Observation
    retrieval_rank: int | None = None
    retrieval_score: float | None = None

    def _validate(self):
        _text(self.reference_id, "reference_id")
        if self.retrieval_rank is not None and self.retrieval_rank < 1:
            raise ValueError("Retrieval ranks are one-based")


@dataclasses.dataclass(frozen=True, kw_only=True)
class ReasoningRequest(VersionedContract):
    """Reasoner-visible evidence, without query action targets or future frames.

    Empty references support current-only reasoning. Different phases are valid;
    there is no phase label or mandatory phase matching in this contract.
    """

    request_id: str
    instruction: str
    current: Observation
    references: tuple[ContextReference, ...] = ()
    source_fingerprint: str | None = None

    def _validate(self):
        _text(self.request_id, "request_id")
        _text(self.instruction, "instruction")
        if self.source_fingerprint is not None:
            _digest(self.source_fingerprint, "source_fingerprint")
        if len({ref.reference_id for ref in self.references}) != len(self.references):
            raise ValueError("Duplicate reference IDs")
        source_frames = [
            (ref.observation.source.episode_key(), ref.observation.source.frame_id) for ref in self.references
        ]
        if len(set(source_frames)) != len(source_frames):
            raise ValueError("Duplicate reference source frames")
        image_ids = [
            view.image_id for obs in (self.current, *(r.observation for r in self.references)) for view in obs.views
        ]
        if len(set(image_ids)) != len(image_ids):
            raise ValueError("Image IDs must be unique across the request")
        for ref in self.references:
            source = ref.observation.source
            same_episode = source.episode_key() == self.current.source.episode_key()
            if ref.role == "cross_episode_demo" and same_episode:
                raise ValueError("Cross-episode demos must exclude the current episode")
            if ref.role == "in_episode_history" and (
                not same_episode or source.frame_id >= self.current.source.frame_id
            ):
                raise ValueError("History must come from an earlier frame of the same episode")


@dataclasses.dataclass(frozen=True, kw_only=True)
class DifferentialTrace(VersionedContract):
    context_cue: str
    visual_delta: str
    next_effect_action: str
    avoid_status: str
    uncertainty: str | None = None

    def _validate(self):
        for name in ("context_cue", "visual_delta", "next_effect_action", "avoid_status"):
            _text(getattr(self, name), name)
        if self.uncertainty is not None:
            _text(self.uncertainty, "uncertainty")


@dataclasses.dataclass(frozen=True, kw_only=True)
class ArtifactRef(Contract):
    """Content identity for an input manifest, template or optional later artifact."""

    name: str
    uri: str
    sha256: str

    def _validate(self):
        _text(self.name, "artifact name")
        _text(self.uri, "artifact uri")
        _digest(self.sha256, "artifact sha256")


@dataclasses.dataclass(frozen=True, kw_only=True)
class ModelIdentity(Contract):
    """Configured model identity; unset revision/hash explicitly means unknown.

    This is not proof of which weights a remote server actually loaded. Runners
    must record any server-reported identity separately when it is available.
    """

    model_id: str
    revision: str | None = None
    weights_sha256: str | None = None
    deployment_id: str | None = None

    def _validate(self):
        _text(self.model_id, "model_id")
        for name in ("revision", "deployment_id"):
            if (value := getattr(self, name)) is not None:
                _text(value, name)
        if self.weights_sha256 is not None:
            _digest(self.weights_sha256, "weights_sha256")


@dataclasses.dataclass(frozen=True, kw_only=True)
class BackendConfig(Contract):
    implementation: str = "openai_compatible"
    endpoint: str | None = None
    api_key_env: str | None = None
    timeout_seconds: float = 60.0

    def _validate(self):
        _text(self.implementation, "backend implementation")
        if self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if self.api_key_env is not None and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", self.api_key_env) is None:
            raise ValueError("api_key_env must name an environment variable, not contain credentials")
        if self.endpoint is not None:
            parsed = urlsplit(self.endpoint)
            if (
                parsed.scheme not in ("http", "https")
                or not parsed.hostname
                or parsed.username is not None
                or parsed.password is not None
                or parsed.query
                or parsed.fragment
                or any(char.isspace() for char in self.endpoint)
            ):
                raise ValueError("Backend endpoint must be an HTTP(S) URL without credentials, query or fragment")


@dataclasses.dataclass(frozen=True, kw_only=True)
class PromptRecipe(Contract):
    recipe_id: str
    version: str
    template_sha256: str

    def _validate(self):
        _text(self.recipe_id, "recipe_id")
        _text(self.version, "prompt version")
        _digest(self.template_sha256, "template_sha256")


@dataclasses.dataclass(frozen=True, kw_only=True)
class SamplingConfig(Contract):
    max_new_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int | None = None
    stop: tuple[str, ...] = ()

    def _validate(self):
        if self.max_new_tokens < 1 or self.temperature < 0 or not 0 < self.top_p <= 1:
            raise ValueError("Invalid generation token budget, temperature or top_p")
        if self.seed is not None:
            _nonnegative(self.seed, "seed")
        for stop in self.stop:
            _text(stop, "stop sequence")


@dataclasses.dataclass(frozen=True, kw_only=True)
class RunConfig(VersionedContract):
    run_id: str
    mode: Literal["offline", "online"]
    model: ModelIdentity
    prompt: PromptRecipe
    backend: BackendConfig = dataclasses.field(default_factory=BackendConfig)
    sampling: SamplingConfig = dataclasses.field(default_factory=SamplingConfig)
    source_artifacts: tuple[ArtifactRef, ...] = ()

    def _validate(self):
        _text(self.run_id, "run_id")
        if len({artifact.name for artifact in self.source_artifacts}) != len(self.source_artifacts):
            raise ValueError("Source artifact names must be unique")


@dataclasses.dataclass(frozen=True, kw_only=True)
class TextPart(Contract):
    text: str
    type: Literal["text"] = "text"

    def _validate(self):
        _text(self.text, "message text")


@dataclasses.dataclass(frozen=True, kw_only=True)
class ImagePart(Contract):
    """Image sent to the reasoner; source_image_id can identify a later overlay."""

    image: ImageView
    source_image_id: str
    role: Literal["current", "reference"]
    reference_id: str | None = None
    type: Literal["image"] = "image"

    def _validate(self):
        _text(self.source_image_id, "source_image_id")
        if self.role == "reference":
            if self.reference_id is None:
                raise ValueError("Reference image messages need a reference_id")
            _text(self.reference_id, "reference_id")
        elif self.reference_id is not None:
            raise ValueError("Current image messages cannot have a reference_id")


@dataclasses.dataclass(frozen=True, kw_only=True)
class PromptMessage(Contract):
    role: Literal["system", "user", "assistant"]
    content: tuple[TextPart | ImagePart, ...]

    def _validate(self):
        if not self.content:
            raise ValueError("Prompt messages must have content")


@dataclasses.dataclass(frozen=True, kw_only=True)
class RenderedPrompt(VersionedContract):
    """Expanded client messages in exact order, with encoded-image identities.

    Images stay as artifacts rather than inline base64 in readable logs. This is
    not the server's chat-template expansion or the model's final token sequence.
    """

    request_id: str
    request_sha256: str
    config_sha256: str
    messages: tuple[PromptMessage, ...]

    def _validate(self):
        _text(self.request_id, "request_id")
        _digest(self.request_sha256, "request_sha256")
        _digest(self.config_sha256, "config_sha256")
        if not self.messages or not any(message.role == "user" for message in self.messages):
            raise ValueError("Rendered prompt must include a user message")

    def require_request(self, request: ReasoningRequest, config: RunConfig) -> None:
        """Check provenance before an adapter sends or replays this prompt."""
        if self.request_id != request.request_id or self.request_sha256 != request.fingerprint():
            raise ValueError("Rendered prompt request identity mismatch")
        if self.config_sha256 != config.fingerprint():
            raise ValueError("Rendered prompt config identity mismatch")
        sources = {view.image_id: ("current", None, view) for view in request.current.views}
        for ref in request.references:
            sources.update({view.image_id: ("reference", ref.reference_id, view) for view in ref.observation.views})
        for message in self.messages:
            for part in message.content:
                if not isinstance(part, ImagePart):
                    continue
                source = sources.get(part.source_image_id)
                if source is None or source[:2] != (part.role, part.reference_id):
                    raise ValueError("Prompt image does not match its request source/role")
                if part.image.image_id in sources and part.image.image_id != part.source_image_id:
                    raise ValueError("Prompt image_id belongs to another request source")
                if part.image.image_id == part.source_image_id and part.image != source[2]:
                    raise ValueError("Changed prompt image must have a distinct artifact image_id")
                if part.image.camera != source[2].camera:
                    raise ValueError("Prompt image camera does not match its request source")


@dataclasses.dataclass(frozen=True, kw_only=True)
class TraceResult(VersionedContract):
    """One generation attempt, linked to its request, config and expanded prompt."""

    request_id: str
    request_sha256: str
    run_id: str
    config_sha256: str
    rendered_prompt_sha256: str
    status: Literal["ok", "invalid", "error"]
    attempt: int = 1
    trace: DifferentialTrace | None = None
    raw_response: str | None = None
    error: str | None = None
    latency_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    server_model_id: str | None = None
    server_response_id: str | None = None

    def _validate(self):
        for name in ("request_id", "run_id"):
            _text(getattr(self, name), name)
        for name in ("request_sha256", "config_sha256", "rendered_prompt_sha256"):
            _digest(getattr(self, name), name)
        if self.attempt < 1:
            raise ValueError("Attempt numbers are one-based")
        for name in ("latency_ms", "prompt_tokens", "completion_tokens"):
            if (value := getattr(self, name)) is not None:
                _nonnegative(value, name)
        for name in ("server_model_id", "server_response_id"):
            if (value := getattr(self, name)) is not None:
                _text(value, name)
        if self.status == "ok":
            if self.trace is None or self.raw_response is None or self.error is not None:
                raise ValueError("Successful results need a trace and raw response, without an error")
        else:
            if self.trace is not None or self.error is None:
                raise ValueError("Failed results need an error and no parsed trace")
            _text(self.error, "generation error")
            if self.status == "invalid" and self.raw_response is None:
                raise ValueError("Invalid output must retain the raw response")

    def require_inputs(self, request: ReasoningRequest, config: RunConfig, prompt: RenderedPrompt) -> None:
        prompt.require_request(request, config)
        if (
            self.request_id != request.request_id
            or self.request_sha256 != request.fingerprint()
            or self.run_id != config.run_id
            or self.config_sha256 != config.fingerprint()
            or self.rendered_prompt_sha256 != prompt.fingerprint()
        ):
            raise ValueError("Trace result input identity mismatch")
