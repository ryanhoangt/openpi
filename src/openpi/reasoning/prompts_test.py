import dataclasses
import hashlib
import io
import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from openpi.reasoning import prompts
from openpi.reasoning.contracts import ArtifactRef
from openpi.reasoning.contracts import ContextReference
from openpi.reasoning.contracts import DifferentialTrace
from openpi.reasoning.contracts import ImagePart
from openpi.reasoning.contracts import ImageView
from openpi.reasoning.contracts import ModelIdentity
from openpi.reasoning.contracts import Observation
from openpi.reasoning.contracts import ObservationRef
from openpi.reasoning.contracts import PromptMessage
from openpi.reasoning.contracts import ReasoningRequest
from openpi.reasoning.contracts import RenderedPrompt
from openpi.reasoning.contracts import RunConfig
from openpi.reasoning.contracts import TextPart
from openpi.reasoning.contracts import TraceResult


def _sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def _observation(episode, prefix, frame=5):
    return Observation(
        source=ObservationRef(
            source_type="dataset", dataset_id="test/libero", task_id=0, episode_id=episode, frame_id=frame
        ),
        views=tuple(
            ImageView(
                image_id=f"{prefix}-{camera}",
                camera=camera,
                uri=f"images/{prefix}-{camera}.png",
                sha256=_sha(f"{prefix}-{camera}"),
                width=8,
                height=6,
            )
            for camera in ("external", "wrist")
        ),
    )


@pytest.fixture
def pair():
    return ReasoningRequest(
        request_id="pair-query-0",
        instruction='Put the mug on the plate.\nLiteral $camera and {braces}; "quoted" text. Cốc.',
        current=_observation(0, "query"),
        references=(
            ContextReference(
                reference_id="demo-1",
                role="cross_episode_demo",
                observation=_observation(10, "demo"),
                retrieval_rank=1,
                retrieval_score=0.91,
            ),
        ),
        source_fingerprint=_sha("cache"),
    )


@pytest.fixture
def recipe():
    return prompts.load_recipe("differential_v1")


def _config(recipe):
    return RunConfig(
        run_id="preview", mode="offline", model=ModelIdentity(model_id="preview-only"), prompt=recipe.identity()
    )


@pytest.fixture
def trace():
    return DifferentialTrace(
        context_cue="The reference shows a mug near a plate.",
        visual_delta="The current mug is farther from the gripper.",
        next_effect_action="Approach the mug before attempting a grasp.",
        avoid_status="Avoid the plate; completion is uncertain.",
        uncertainty="The mug handle is partially occluded.",
    )


def _image_parts(prompt):
    return [part for message in prompt.messages for part in message.content if isinstance(part, ImagePart)]


def test_differential_labels_order_instruction_and_metadata_isolation(pair, recipe):
    config = _config(recipe)
    prompt = prompts.render_prompt(pair, config, recipe)
    assert [part.image.image_id for part in _image_parts(prompt)] == [
        "demo-external",
        "demo-wrist",
        "query-external",
        "query-wrist",
    ]
    assert [part.role for part in _image_parts(prompt)] == ["reference", "reference", "current", "current"]
    text = "\n".join(part.text for message in prompt.messages for part in message.content if isinstance(part, TextPart))
    assert json.dumps(pair.instruction, ensure_ascii=False) in text
    assert "REFERENCE 1 | role=cross_episode_demo | camera=external" in text
    assert "CURRENT | camera=wrist" in text
    assert pair.request_id not in text
    assert pair.source_fingerprint not in text
    assert pair.references[0].reference_id not in text
    assert "0.91" not in text
    assert "test/libero" not in text
    assert RenderedPrompt.from_json(prompt.to_json()) == prompt
    prompt.require_request(pair, config)


def test_current_only_never_sends_reference_images_or_their_labels(pair):
    recipe = prompts.load_recipe("current_only_v1")
    config = _config(recipe)
    prompt = prompts.render_prompt(pair, config, recipe)
    without_references = prompts.render_prompt(dataclasses.replace(pair, references=()), config, recipe)
    assert prompt.messages == without_references.messages
    assert [part.role for part in _image_parts(prompt)] == ["current", "current"]
    assert all(part.reference_id is None for part in _image_parts(prompt))
    assert "demo-1" not in prompts.prompt_text(prompt)
    assert "No reference observation supplied." in prompt.messages[0].content[0].text


def test_differential_requires_context_and_explicit_image_order(pair, recipe):
    with pytest.raises(ValueError, match="at least one reference"):
        prompts.render_prompt(dataclasses.replace(pair, references=()), _config(recipe), recipe)
    changed = dataclasses.replace(recipe, image_order="current_first")
    prompt = prompts.render_prompt(pair, _config(changed), changed)
    assert [part.role for part in _image_parts(prompt)] == ["current", "current", "reference", "reference"]
    assert changed.identity() != recipe.identity()


def test_multiple_contexts_and_history_have_distinct_labels(pair, recipe):
    history = ContextReference(
        reference_id="history-1", role="in_episode_history", observation=_observation(0, "history", frame=1)
    )
    pair = dataclasses.replace(pair, references=(*pair.references, history))
    prompt = prompts.render_prompt(pair, _config(recipe), recipe)
    images = _image_parts(prompt)
    assert len(images) == 6
    assert [part.reference_id for part in images] == ["demo-1", "demo-1", "history-1", "history-1", None, None]
    assert "REFERENCE 2 | role=in_episode_history | camera=external" in prompts.prompt_text(prompt)


def test_templates_can_be_loaded_and_extended_without_changing_renderer(tmp_path, pair, recipe):
    changed = dataclasses.replace(
        recipe,
        recipe_id="my_comparison",
        version="v2",
        user_template=recipe.user_template + "\nDescribe only visible relationships.",
    )
    path = tmp_path / "custom.json"
    changed.save(path)
    loaded = prompts.load_recipe(path)
    assert loaded == changed
    assert prompts.load_recipe(str(path)).identity() == loaded.identity()
    prompt = prompts.render_prompt(pair, _config(loaded), loaded)
    assert "Describe only visible relationships." in prompts.prompt_text(prompt)
    reordered = dict(reversed(list(changed.to_dict().items())))
    assert prompts.RecipeDefinition.from_dict(reordered).identity() == changed.identity()


@pytest.mark.parametrize("name", ["missing", "../differential_v1", "differential_v9"])
def test_unknown_builtin_names_are_rejected(name):
    with pytest.raises(ValueError, match="Unknown built-in"):
        prompts.load_recipe(name)


@pytest.mark.parametrize(
    "change",
    [
        {"system_template": "No output schema."},
        {"system_template": "$trace_schema $unknown"},
        {"user_template": "$future_actions"},
        {"user_template": "$instruction_json $"},
        {"current_label_template": "Unlabeled image"},
        {"reference_label_template": None},
        {"reference_label_template": "$camera"},
    ],
)
def test_recipe_placeholders_are_checked_at_load_time(recipe, change):
    with pytest.raises(ValueError, match="template|placeholders"):
        dataclasses.replace(recipe, **change)


def test_recipe_identity_tracks_policies_protocol_and_schema(recipe, monkeypatch):
    original = recipe.identity()
    changed_policy = dataclasses.replace(recipe.output_policy, max_total_characters=500)
    assert dataclasses.replace(recipe, output_policy=changed_policy).identity() != original
    monkeypatch.setattr(prompts, "PARSER_VERSION", "new-parser-protocol")
    assert recipe.identity() != original
    schema = prompts.trace_json_schema()
    schema["properties"].clear()
    assert "context_cue" in prompts.trace_json_schema()["properties"]


def test_render_rejects_a_stale_recipe_identity(pair, recipe):
    config = _config(recipe)
    changed = dataclasses.replace(recipe, system_template=recipe.system_template + "\nUse short sentences.")
    with pytest.raises(ValueError, match="prompt identity"):
        prompts.render_prompt(pair, config, changed)


@pytest.mark.parametrize("wrapper", ["{}", " \n{}\n ", "```json\n{}\n```", "```JSON\r\n{}\r\n```", "```\n{}\n```"])
def test_parser_accepts_one_complete_json_object_without_changing_values(recipe, trace, wrapper):
    raw = wrapper.format(trace.to_json())
    assert prompts.parse_trace(raw, recipe) == trace
    value = trace.to_dict()
    del value["uncertainty"]
    assert prompts.parse_trace(json.dumps(value), recipe).uncertainty is None


@pytest.mark.parametrize(
    "change",
    [
        {"schema_version": True},
        {"schema_version": 2},
        {"context_cue": " "},
        {"next_effect_action": ["move"]},
        {"avoid_status": None},
        {"uncertainty": ""},
        {"extra": "unsupported"},
    ],
)
def test_parser_rejects_invalid_trace_fields(recipe, trace, change):
    with pytest.raises(prompts.TraceValidationError, match="JSON/schema"):
        prompts.parse_trace(json.dumps({**trace.to_dict(), **change}), recipe)


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "not JSON",
        "[]",
        "null",
        '{"schema_version": 1, "schema_version": 1}',
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"schema_version":1}',
        "{} {}",
        "Here is the result: {}",
        "```json\n{}",
        "```json\n{}\n```\nextra",
        "```json\n{}\n```\n```json\n{}\n```",
    ],
)
def test_parser_does_not_repair_partial_or_ambiguous_output(recipe, raw):
    with pytest.raises(prompts.TraceValidationError, match="JSON|trace"):
        prompts.parse_trace(raw, recipe)


@pytest.mark.parametrize("raw", [None, {}, []])
def test_parser_rejects_nontext_before_json_processing(recipe, raw):
    with pytest.raises(prompts.TraceValidationError, match="response text"):
        prompts.parse_trace(raw, recipe)


def test_excessively_nested_output_is_an_invalid_trace_instead_of_a_runner_crash(recipe):
    with pytest.raises(prompts.TraceValidationError, match="JSON/schema"):
        prompts.parse_trace("[" * 2000 + "]" * 2000, recipe)


@pytest.mark.parametrize(
    ("limits", "error"),
    [
        ({"max_response_characters": 10}, "max_response"),
        ({"max_field_characters": 10}, "max_field"),
        ({"max_total_characters": 10}, "max_total"),
    ],
)
def test_recipe_character_limits_are_explicit_and_optional(recipe, trace, limits, error):
    changed = dataclasses.replace(recipe, output_policy=prompts.OutputPolicy(**limits))
    with pytest.raises(prompts.TraceValidationError, match=error):
        prompts.parse_trace(trace.to_json(), changed)
    assert prompts.parse_trace(trace.to_json(), recipe) == trace


def test_json_fence_policy_is_recorded_in_recipe_identity(recipe, trace):
    changed = dataclasses.replace(
        recipe, output_policy=dataclasses.replace(recipe.output_policy, allow_json_fence=False)
    )
    with pytest.raises(prompts.TraceValidationError, match="fences are disabled"):
        prompts.parse_trace("```json\n" + trace.to_json() + "\n```", changed)
    assert prompts.parse_trace(trace.to_json(), changed) == trace
    assert changed.identity() != recipe.identity()


def test_parse_response_preserves_full_raw_text_attempts_and_usage(pair, recipe, trace):
    config = _config(recipe)
    prompt = prompts.render_prompt(pair, config, recipe)
    raw = " \n```json\n" + trace.to_json() + "\n```\n "
    result = prompts.parse_response(
        raw,
        request=pair,
        config=config,
        prompt=prompt,
        recipe=recipe,
        attempt=2,
        latency_ms=123.5,
        prompt_tokens=500,
        completion_tokens=100,
        server_model_id="served-model",
        server_response_id="response-1",
    )
    assert result.status == "ok"
    assert result.trace == trace
    assert result.raw_response == raw
    assert result.attempt == 2
    assert result.prompt_tokens == 500
    assert result.server_response_id == "response-1"
    assert TraceResult.from_json(result.to_json()) == result
    result.require_inputs(pair, config, prompt)
    invalid = prompts.parse_response(
        "unfinished {", request=pair, config=config, prompt=prompt, recipe=recipe, attempt=3
    )
    assert invalid.status == "invalid"
    assert invalid.trace is None
    assert invalid.raw_response == "unfinished {"
    assert "JSON/schema" in invalid.error


def test_response_parsing_rejects_provenance_and_message_mismatches(pair, recipe, trace):
    config = _config(recipe)
    prompt = prompts.render_prompt(pair, config, recipe)
    changed = dataclasses.replace(
        prompt, messages=(PromptMessage(role="user", content=(TextPart(text="Another prompt"),)),)
    )
    with pytest.raises(ValueError, match="does not match"):
        prompts.parse_response(trace.to_json(), request=pair, config=config, prompt=changed, recipe=recipe)
    with pytest.raises(ValueError, match="does not match"):
        prompts.parse_response(
            trace.to_json(),
            request=dataclasses.replace(pair, instruction="Another task"),
            config=config,
            prompt=prompt,
            recipe=recipe,
        )
    with pytest.raises(ValueError, match="prompt identity"):
        prompts.parse_response(
            trace.to_json(), request=pair, config=config, prompt=prompt, recipe=prompts.load_recipe("current_only_v1")
        )


def test_prompt_module_and_packaged_recipes_need_only_standard_library():
    src = str(Path(__file__).resolve().parents[2])
    code = (
        "import sys; "
        f"sys.path.insert(0, {src!r}); "
        "from openpi.reasoning.prompts import load_recipe; "
        "assert load_recipe('differential_v1').input_mode == 'differential'; "
        "assert not {'torch', 'jax', 'numpy', 'PIL', 'httpx', 'pydantic'} & sys.modules.keys()"
    )
    subprocess.run([sys.executable, "-I", "-S", "-c", code], check=True, capture_output=True, text=True)


@pytest.fixture
def pair_bundle(tmp_path, pair):
    from PIL import Image

    from openpi.reasoning.pairs import PairManifest
    from openpi.reasoning.pairs import PairSelection
    from openpi.reasoning.pairs import file_sha256

    root = tmp_path / "pairs"
    (root / "images").mkdir(parents=True)
    observations = []
    for index, observation in enumerate((pair.current, pair.references[0].observation)):
        views = []
        for camera, view in enumerate(observation.views):
            data = io.BytesIO()
            Image.new("RGB", (8, 6), color=(index * 80, camera * 100, 40)).save(data, format="PNG")
            digest = hashlib.sha256(data.getvalue()).hexdigest()
            uri = f"images/{digest}.png"
            (root / uri).write_bytes(data.getvalue())
            views.append(dataclasses.replace(view, uri=uri, sha256=digest))
        observations.append(dataclasses.replace(observation, views=tuple(views)))
    pair = dataclasses.replace(
        pair,
        current=observations[0],
        references=(dataclasses.replace(pair.references[0], observation=observations[1]),),
    )
    (root / "pairs.jsonl").write_text(json.dumps(pair.to_dict()) + "\n")
    source = {
        "schema_version": 1,
        "kind": "pi05_dataset_retrieval",
        "status": "complete",
        "fingerprint": pair.source_fingerprint,
        "entries": [
            {
                "ordinal": 0,
                "episode": {"dataset_id": "test/libero", "episode_id": 0, "task_id": 0},
                "file": "episode_000000.npz",
                "sha256": _sha("fixture-npz"),
                "queries": 1,
                "prompt": pair.instruction,
            }
        ],
    }
    (root / "source").mkdir()
    (root / "source" / "manifest.json").write_text(json.dumps(source))
    manifest = PairManifest(
        source_cache_manifest=ArtifactRef(
            name="cache", uri="source/manifest.json", sha256=file_sha256(root / "source" / "manifest.json")
        ),
        source_fingerprint=pair.source_fingerprint,
        selection=PairSelection(),
        partition="evaluation",
        pairs=ArtifactRef(name="pairs", uri="pairs.jsonl", sha256=file_sha256(root / "pairs.jsonl")),
        pair_count=1,
        image_count=4,
        image_encoder="test-png",
    )
    manifest.save(root / "manifest.json")
    return root


@pytest.mark.parametrize(("recipe_name", "image_inputs"), [("differential_v1", 4), ("current_only_v1", 2)])
def test_cli_preview_is_portable_and_records_exact_messages_without_a_vlm(
    pair_bundle, tmp_path, recipe_name, image_inputs
):
    from openpi.reasoning.pairs import file_sha256
    from openpi.reasoning.pairs import resolve_artifact

    repo = Path(__file__).resolve().parents[3]
    output = tmp_path / recipe_name
    script = repo / "scripts" / "reasoning" / "render_prompts.py"
    argv = [
        str(script),
        "--pairs-dir",
        str(pair_bundle),
        "--output-dir",
        str(output),
        "--recipe",
        recipe_name,
        "--model-id",
        "preview-only",
        "--max-requests",
        "1",
    ]
    code = f"import sys, runpy; sys.path.insert(0, {str(repo / 'src')!r}); sys.argv={argv!r}; runpy.run_path({str(script)!r}, run_name='__main__'); assert not {{'torch', 'jax', 'httpx'}} & sys.modules.keys()"
    process = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert json.loads(process.stdout) == {"status": "preview_only", "request_count": 1, "image_count": 4}
    relocated = tmp_path / f"relocated-{recipe_name}"
    shutil.copytree(output, relocated)
    manifest = json.loads((relocated / "manifest.json").read_text())
    config = RunConfig.load(relocated / manifest["config"]["uri"])
    recipe = prompts.load_recipe(relocated / "recipe.json")
    entry = manifest["entries"][0]
    pair = ReasoningRequest.load(relocated / entry["request"]["uri"])
    prompt = RenderedPrompt.load(relocated / entry["prompt"]["uri"])
    assert len(_image_parts(prompt)) == image_inputs
    assert prompt == prompts.render_prompt(pair, config, recipe)
    assert (relocated / entry["transcript"]["uri"]).read_text() == prompts.prompt_text(prompt)
    for artifact in (
        manifest["config"],
        manifest["recipe"],
        manifest["source_pair_manifest"],
        entry["request"],
        entry["prompt"],
        entry["transcript"],
    ):
        assert file_sha256(relocated / artifact["uri"]) == artifact["sha256"]
    assert all(
        file_sha256(resolve_artifact(relocated, part.image.uri)) == part.image.sha256 for part in _image_parts(prompt)
    )
    assert not list(relocated.rglob("response.json"))
    assert not list(relocated.rglob("trace.json"))
    original_manifest = (output / "manifest.json").read_bytes()
    repeated = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert repeated.returncode != 0
    assert "fresh output directory" in repeated.stderr
    assert (output / "manifest.json").read_bytes() == original_manifest


def test_preview_checks_selected_image_bytes_before_publication(pair_bundle, tmp_path):
    repo = Path(__file__).resolve().parents[3]
    module = runpy.run_path(str(repo / "scripts" / "reasoning" / "render_prompts.py"))
    request = ReasoningRequest.from_json((pair_bundle / "pairs.jsonl").read_text().strip())
    image = pair_bundle / request.current.views[0].uri
    image.write_bytes(image.read_bytes() + b"changed")
    output = tmp_path / "preview"
    args = SimpleNamespace(
        pairs_dir=pair_bundle,
        output_dir=output,
        recipe="differential_v1",
        model_id="preview-only",
        model_revision=None,
        endpoint=None,
        run_id=None,
        max_new_tokens=512,
        temperature=0.0,
        seed=None,
        max_requests=1,
        max_queries_per_episode=2,
    )
    with pytest.raises(ValueError, match="image checksum mismatch"):
        module["write_preview"](args)
    assert not output.exists()
    assert not list(tmp_path.glob(".preview-*"))
