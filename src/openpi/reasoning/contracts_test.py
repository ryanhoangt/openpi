import dataclasses
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from openpi.reasoning import contracts as c


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _observation(episode=0, frame=10, *, source_type="dataset", prefix="current"):
    source = c.ObservationRef(
        source_type=source_type,
        dataset_id="ravla/libero_10" if source_type == "dataset" else None,
        session_id="rollout-session" if source_type == "online" else None,
        episode_id=episode,
        frame_id=frame,
        task_id=0,
    )
    return c.Observation(
        source=source,
        views=tuple(
            c.ImageView(
                image_id=f"{prefix}-{camera}",
                camera=camera,
                uri=f"images/{prefix}-{camera}.png",
                sha256=_sha(f"{prefix}-{camera}"),
                width=224,
                height=224,
            )
            for camera in ("external", "wrist")
        ),
    )


@pytest.fixture
def reasoning_request():
    return c.ReasoningRequest(
        request_id="libero-10-task0-query0-frame10",
        instruction="Put the mug on the plate.\nGiữ nguyên nội dung instruction.",
        current=_observation(),
        references=(
            c.ContextReference(
                reference_id="top-1",
                role="cross_episode_demo",
                observation=_observation(episode=22, frame=48, prefix="demo"),
                retrieval_rank=1,
                retrieval_score=0.91,
            ),
        ),
        source_fingerprint=_sha("retrieval cache"),
    )


@pytest.fixture
def config():
    return c.RunConfig(
        run_id="differential-pilot-001",
        mode="offline",
        model=c.ModelIdentity(model_id="example/vlm", revision="test-revision"),
        prompt=c.PromptRecipe(recipe_id="differential", version="v1", template_sha256=_sha("template")),
        backend=c.BackendConfig(endpoint="http://localhost:8002/v1", api_key_env="REASONING_API_KEY"),
        sampling=c.SamplingConfig(seed=42),
        source_artifacts=(c.ArtifactRef(name="pairs", uri="pairs.jsonl", sha256=_sha("pairs")),),
    )


@pytest.fixture
def trace():
    return c.DifferentialTrace(
        context_cue="The reference shows the mug next to the plate.",
        visual_delta="The current mug is farther from the gripper.",
        next_effect_action="Approach the mug before attempting a grasp.",
        avoid_status="Avoid the plate; the task is incomplete.",
        uncertainty="The handle is partly occluded.",
    )


@pytest.fixture
def prompt(reasoning_request, config):
    return c.RenderedPrompt(
        request_id=reasoning_request.request_id,
        request_sha256=reasoning_request.fingerprint(),
        config_sha256=config.fingerprint(),
        messages=(
            c.PromptMessage(role="system", content=(c.TextPart(text="Use the supplied observations."),)),
            c.PromptMessage(
                role="user",
                content=(
                    c.TextPart(text=reasoning_request.instruction),
                    c.ImagePart(
                        image=reasoning_request.references[0].observation.views[0],
                        source_image_id="demo-external",
                        role="reference",
                        reference_id="top-1",
                    ),
                    c.ImagePart(
                        image=reasoning_request.current.views[0], source_image_id="current-external", role="current"
                    ),
                    c.ImagePart(
                        image=reasoning_request.current.views[1], source_image_id="current-wrist", role="current"
                    ),
                ),
            ),
        ),
    )


@pytest.fixture
def result(reasoning_request, config, prompt, trace):
    return c.TraceResult(
        request_id=reasoning_request.request_id,
        request_sha256=reasoning_request.fingerprint(),
        run_id=config.run_id,
        config_sha256=config.fingerprint(),
        rendered_prompt_sha256=prompt.fingerprint(),
        status="ok",
        trace=trace,
        raw_response=trace.to_json(),
        latency_ms=125.5,
        prompt_tokens=1500,
        completion_tokens=120,
        server_model_id="served-example-vlm",
        server_response_id="completion-123",
    )


def test_snapshot_round_trip_and_exact_prompt_order(tmp_path, reasoning_request, config, prompt, trace, result):
    for contract in (reasoning_request, config, prompt, trace, result):
        path = tmp_path / type(contract).__name__ / "snapshot.json"
        contract.save(path)
        restored = type(contract).load(path)
        assert restored == contract
        assert restored.fingerprint() == contract.fingerprint()
        assert json.loads(path.read_text())["schema_version"] == 1
    result.require_inputs(reasoning_request, config, prompt)
    restored_prompt = c.RenderedPrompt.from_json(prompt.to_json())
    parts = restored_prompt.messages[1].content
    assert parts[0].text == reasoning_request.instruction
    assert [part.image.image_id for part in parts[1:]] == ["demo-external", "current-external", "current-wrist"]
    assert "Giữ nguyên" in restored_prompt.to_json()
    assert "data:image" not in restored_prompt.to_json()


def test_current_only_and_online_requests(reasoning_request):
    current_only = dataclasses.replace(reasoning_request, references=())
    assert c.ReasoningRequest.from_dict(current_only.to_dict()) == current_only
    online = dataclasses.replace(reasoning_request, current=_observation(source_type="online"))
    assert c.ReasoningRequest.from_json(online.to_json()) == online


def test_history_is_earlier_and_same_episode(reasoning_request):
    history = c.ContextReference(
        reference_id="previous", role="in_episode_history", observation=_observation(frame=2, prefix="history")
    )
    accepted = dataclasses.replace(reasoning_request, references=(history,))
    assert c.ReasoningRequest.from_json(accepted.to_json()) == accepted
    for source in (
        dataclasses.replace(history.observation.source, frame_id=10),
        dataclasses.replace(history.observation.source, frame_id=11),
        dataclasses.replace(history.observation.source, episode_id=1),
    ):
        bad_history = dataclasses.replace(history, observation=dataclasses.replace(history.observation, source=source))
        with pytest.raises(ValueError, match="earlier frame"):
            dataclasses.replace(reasoning_request, references=(bad_history,))


def test_online_history_is_scoped_to_session_and_episode(reasoning_request):
    online = dataclasses.replace(reasoning_request, current=_observation(source_type="online"), references=())
    history = c.ContextReference(
        reference_id="previous",
        role="in_episode_history",
        observation=_observation(frame=2, source_type="online", prefix="history"),
    )
    dataclasses.replace(online, references=(history,))
    other_session = dataclasses.replace(history.observation.source, session_id="another-session")
    with pytest.raises(ValueError, match="earlier frame"):
        dataclasses.replace(
            online,
            references=(
                dataclasses.replace(
                    history, observation=dataclasses.replace(history.observation, source=other_session)
                ),
            ),
        )


def test_demo_exclusion_is_whole_episode_and_dataset_local(reasoning_request):
    reference = reasoning_request.references[0]
    same_episode = dataclasses.replace(reference.observation.source, episode_id=0, frame_id=999)
    with pytest.raises(ValueError, match="exclude the current episode"):
        dataclasses.replace(
            reasoning_request,
            references=(
                dataclasses.replace(
                    reference, observation=dataclasses.replace(reference.observation, source=same_episode)
                ),
            ),
        )
    other_dataset = dataclasses.replace(same_episode, dataset_id="another/libero")
    accepted = dataclasses.replace(
        reference, observation=dataclasses.replace(reference.observation, source=other_dataset)
    )
    dataclasses.replace(reasoning_request, references=(accepted,))


@pytest.mark.parametrize("field", ["query_actions", "future_frames", "success", "phase"])
def test_request_rejects_targets_and_unsupported_fields(reasoning_request, field):
    value = reasoning_request.to_dict()
    value[field] = "not reasoner-visible evidence"
    with pytest.raises(ValueError, match="unknown fields"):
        c.ReasoningRequest.from_dict(value)


@pytest.mark.parametrize("version", [0, 2, True, "1"])
def test_schema_version_is_explicit_and_strict(reasoning_request, version):
    value = reasoning_request.to_dict()
    value["schema_version"] = version
    with pytest.raises(ValueError, match="schema_version"):
        c.ReasoningRequest.from_dict(value)


def test_missing_version_and_nested_unknown_fields(reasoning_request):
    value = reasoning_request.to_dict()
    del value["schema_version"]
    with pytest.raises(ValueError, match="missing fields"):
        c.ReasoningRequest.from_dict(value)
    value = reasoning_request.to_dict()
    value["current"]["views"][0]["actions"] = [1, 2]
    with pytest.raises(ValueError, match="unknown fields"):
        c.ReasoningRequest.from_dict(value)


def test_dictionary_field_names_must_be_strings():
    with pytest.raises(ValueError, match="field names must be strings"):
        c.SamplingConfig.from_dict({1: "invalid key", "another": 2})


@pytest.mark.parametrize(
    "payload", ["[]", '{"schema_version": 1, "schema_version": 1}', '{"x": NaN}', '{"x": Infinity}']
)
def test_malformed_json_is_rejected(payload):
    with pytest.raises(ValueError, match="JSON object|Duplicate JSON field|Non-finite JSON number"):
        c.ReasoningRequest.from_json(payload)


@pytest.mark.parametrize("bad_value", [True, -1, "3", 2.5])
def test_frame_ids_are_nonnegative_integers(reasoning_request, bad_value):
    value = reasoning_request.to_dict()
    value["current"]["source"]["frame_id"] = bad_value
    with pytest.raises(ValueError, match="frame_id"):
        c.ReasoningRequest.from_dict(value)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dataset_id": None},
        {"session_id": "unexpected-session"},
        {"dataset_id": " "},
        {"episode_id": True},
        {"task_id": -1},
    ],
)
def test_invalid_source_namespaces(reasoning_request, kwargs):
    with pytest.raises(ValueError, match="Source needs|namespace|episode_id|task_id"):
        dataclasses.replace(reasoning_request.current.source, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"width": 0}, {"height": True}, {"sha256": "bad"}, {"camera": ""}, {"uri": "\x00bad"}],
)
def test_invalid_image_metadata(reasoning_request, kwargs):
    with pytest.raises(ValueError, match="dimensions|height|sha256|camera|uri"):
        dataclasses.replace(reasoning_request.current.views[0], **kwargs)


def test_duplicate_cameras_images_and_references(reasoning_request):
    external, wrist = reasoning_request.current.views
    with pytest.raises(ValueError, match="unique cameras"):
        dataclasses.replace(reasoning_request.current, views=(external, dataclasses.replace(wrist, camera="external")))
    with pytest.raises(ValueError, match="Duplicate image"):
        dataclasses.replace(
            reasoning_request.current, views=(external, dataclasses.replace(wrist, image_id=external.image_id))
        )
    reference = reasoning_request.references[0]
    with pytest.raises(ValueError, match="Duplicate reference IDs"):
        dataclasses.replace(reasoning_request, references=(reference, reference))
    with pytest.raises(ValueError, match="Duplicate reference source"):
        dataclasses.replace(
            reasoning_request, references=(reference, dataclasses.replace(reference, reference_id="duplicate-source"))
        )
    same_id = dataclasses.replace(reference.observation.views[0], image_id=external.image_id)
    with pytest.raises(ValueError, match="unique across"):
        dataclasses.replace(
            reasoning_request,
            references=(
                dataclasses.replace(
                    reference, observation=dataclasses.replace(reference.observation, views=(same_id,))
                ),
            ),
        )


def test_contracts_copy_mutable_inputs_and_are_frozen(reasoning_request):
    views = list(reasoning_request.current.views)
    observation = dataclasses.replace(reasoning_request.current, views=views)
    views.clear()
    assert len(observation.views) == 2
    with pytest.raises(dataclasses.FrozenInstanceError):
        observation.source.frame_id = 42
    value = reasoning_request.to_dict()
    value["current"]["views"].clear()
    assert len(reasoning_request.current.views) == 2


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), True, 10**400])
def test_invalid_numeric_sampling_or_retrieval_values(reasoning_request, value):
    with pytest.raises(ValueError, match="temperature"):
        c.SamplingConfig(temperature=value)
    with pytest.raises(ValueError, match="retrieval_score"):
        dataclasses.replace(reasoning_request.references[0], retrieval_score=value)


@pytest.mark.parametrize(
    "kwargs",
    [{"max_new_tokens": 0}, {"temperature": -0.1}, {"top_p": 0}, {"top_p": 1.1}, {"seed": -1}, {"stop": [""]}],
)
def test_invalid_sampling_configuration(kwargs):
    with pytest.raises(ValueError, match="generation token budget|seed|stop sequence"):
        c.SamplingConfig(**kwargs)


@pytest.mark.parametrize(
    "endpoint",
    [
        "file:///tmp/server",
        "http://secret@localhost/v1",
        "https://server/v1?api_key=secret",
        "https://server/#key",
        "http://bad host/v1",
    ],
)
def test_backend_config_does_not_store_url_credentials(endpoint):
    with pytest.raises(ValueError, match="Backend endpoint"):
        c.BackendConfig(endpoint=endpoint)


def test_backend_logs_credential_reference_only(config):
    assert config.backend.api_key_env == "REASONING_API_KEY"
    value = config.to_dict()
    value["backend"]["api_key"] = "do-not-persist"
    with pytest.raises(ValueError, match="unknown fields"):
        c.RunConfig.from_dict(value)
    with pytest.raises(ValueError, match="environment variable"):
        c.BackendConfig(api_key_env="Bearer example-token")


def test_fingerprints_track_generation_inputs_and_preserve_array_order(reasoning_request, config, prompt):
    for changed in (
        dataclasses.replace(config, model=dataclasses.replace(config.model, revision="new-revision")),
        dataclasses.replace(config, sampling=dataclasses.replace(config.sampling, temperature=0.1)),
        dataclasses.replace(config, prompt=dataclasses.replace(config.prompt, template_sha256=_sha("new template"))),
        dataclasses.replace(
            config, source_artifacts=(dataclasses.replace(config.source_artifacts[0], sha256=_sha("new pairs")),)
        ),
    ):
        assert changed.fingerprint() != config.fingerprint()
    reordered = dict(reversed(list(config.to_dict().items())))
    assert c.RunConfig.from_dict(reordered).fingerprint() == config.fingerprint()
    assert dataclasses.replace(prompt, messages=tuple(reversed(prompt.messages))).fingerprint() != prompt.fingerprint()
    changed_image = dataclasses.replace(reasoning_request.current.views[0], sha256=_sha("different image bytes"))
    changed_request = dataclasses.replace(
        reasoning_request, current=dataclasses.replace(reasoning_request.current, views=(changed_image,))
    )
    assert changed_request.fingerprint() != reasoning_request.fingerprint()


def test_rendered_prompt_checks_request_config_and_image_roles(reasoning_request, config, prompt):
    prompt.require_request(reasoning_request, config)
    with pytest.raises(ValueError, match="request identity"):
        prompt.require_request(dataclasses.replace(reasoning_request, instruction="A different task"), config)
    with pytest.raises(ValueError, match="config identity"):
        prompt.require_request(reasoning_request, dataclasses.replace(config, run_id="other-run"))
    wrong_part = c.ImagePart(image=reasoning_request.current.views[0], source_image_id="unknown-image", role="current")
    wrong_prompt = dataclasses.replace(prompt, messages=(c.PromptMessage(role="user", content=(wrong_part,)),))
    with pytest.raises(ValueError, match="source/role"):
        wrong_prompt.require_request(reasoning_request, config)
    with pytest.raises(ValueError, match="reference_id"):
        c.ImagePart(image=reasoning_request.current.views[0], source_image_id="current-external", role="reference")


def test_prompt_image_artifacts_cannot_silently_change_identity(reasoning_request, config, prompt):
    original = reasoning_request.current.views[0]

    def with_image(image):
        part = c.ImagePart(image=image, source_image_id=original.image_id, role="current")
        return dataclasses.replace(prompt, messages=(c.PromptMessage(role="user", content=(part,)),))

    changed = dataclasses.replace(original, sha256=_sha("different encoded bytes"))
    with pytest.raises(ValueError, match="distinct artifact"):
        with_image(changed).require_request(reasoning_request, config)
    with pytest.raises(ValueError, match="another request source"):
        with_image(dataclasses.replace(changed, image_id="current-wrist")).require_request(reasoning_request, config)
    with pytest.raises(ValueError, match="camera"):
        with_image(dataclasses.replace(changed, image_id="new-camera-image", camera="wrist")).require_request(
            reasoning_request, config
        )
    # A future overlay/resizing adapter can declare a new artifact with an
    # explicit source link, without altering or pretending to be the source.
    transformed = dataclasses.replace(
        changed, image_id="resized-current", uri="images/resized.png", width=112, height=112
    )
    replay = with_image(transformed)
    replay.require_request(reasoning_request, config)
    assert c.RenderedPrompt.from_json(replay.to_json()) == replay


def test_result_identity_rejects_reuse_across_input_or_prompt_changes(reasoning_request, config, prompt, result):
    result.require_inputs(reasoning_request, config, prompt)
    for changed in (
        dataclasses.replace(result, request_id="other-query"),
        dataclasses.replace(result, request_sha256=_sha("other observation")),
        dataclasses.replace(result, run_id="other-run"),
        dataclasses.replace(result, config_sha256=_sha("other config")),
        dataclasses.replace(result, rendered_prompt_sha256=_sha("other prompt")),
    ):
        with pytest.raises(ValueError, match="input identity"):
            changed.require_inputs(reasoning_request, config, prompt)


def test_trace_has_no_phase_requirement_and_can_express_uncertainty(trace):
    value = trace.to_dict()
    del value["next_effect_action"]
    with pytest.raises(ValueError, match="missing fields"):
        c.DifferentialTrace.from_dict(value)
    with pytest.raises(ValueError, match="nonempty text"):
        dataclasses.replace(trace, visual_delta=" ")
    assert dataclasses.replace(trace, uncertainty=None).uncertainty is None


def test_invalid_output_and_backend_errors_preserve_attempts(result):
    invalid = dataclasses.replace(result, status="invalid", trace=None, error="Output was not valid JSON", attempt=2)
    assert c.TraceResult.from_json(invalid.to_json()) == invalid
    error = dataclasses.replace(invalid, status="error", raw_response=None, error="Backend timed out", attempt=3)
    assert c.TraceResult.from_json(error.to_json()) == error
    for changes in (
        {"trace": None},
        {"error": "unexpected error"},
        {"raw_response": None},
        {"status": "invalid", "trace": None, "error": "bad output", "raw_response": None},
        {"attempt": 0},
        {"latency_ms": -1},
        {"completion_tokens": True},
    ):
        with pytest.raises(ValueError, match="Successful|raw response|Attempt|latency_ms|completion_tokens"):
            dataclasses.replace(result, **changes)


def test_contract_import_needs_only_standard_library():
    src = str(Path(__file__).resolve().parents[2])
    code = (
        "import sys; "
        f"sys.path.insert(0, {src!r}); "
        "from openpi.reasoning.contracts import ReasoningRequest; "
        "assert not {'torch', 'jax', 'numpy', 'PIL', 'httpx', 'pydantic'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-I", "-S", "-c", code], check=True, capture_output=True, text=True)
