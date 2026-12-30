"""Preview full reasoning prompts on exported pairs; no VLM is called."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tempfile

from PIL import Image

from openpi.reasoning.contracts import ArtifactRef
from openpi.reasoning.contracts import BackendConfig
from openpi.reasoning.contracts import ModelIdentity
from openpi.reasoning.contracts import RunConfig
from openpi.reasoning.contracts import SamplingConfig
from openpi.reasoning.pairs import PairManifest
from openpi.reasoning.pairs import file_sha256
from openpi.reasoning.pairs import read_pairs
from openpi.reasoning.pairs import resolve_artifact
from openpi.reasoning.prompts import PARSER_VERSION
from openpi.reasoning.prompts import RENDERER_VERSION
from openpi.reasoning.prompts import load_recipe
from openpi.reasoning.prompts import prompt_text
from openpi.reasoning.prompts import render_prompt


def _artifact(root, name, path):
    return ArtifactRef(name=name, uri=path.relative_to(root).as_posix(), sha256=file_sha256(path))


def write_preview(args):
    if args.max_requests < 1 or args.max_queries_per_episode < 1:
        raise ValueError("Preview limits must be positive")
    output = args.output_dir.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError("Choose a fresh output directory; previews are never overwritten")
    recipe = load_recipe(args.recipe)
    source_path = args.pairs_dir.expanduser() / "manifest.json"
    source_bytes = source_path.read_bytes()
    pair_manifest, requests = read_pairs(args.pairs_dir, verify_images=False)
    if PairManifest.from_json(source_bytes.decode("utf-8")) != pair_manifest:
        raise ValueError("Pair manifest changed while preparing the preview")
    selected, counts = [], defaultdict(int)
    for index, request in enumerate(requests):
        episode = request.current.source.episode_key()
        if counts[episode] < args.max_queries_per_episode:
            selected.append((index, request))
            counts[episode] += 1
        if len(selected) == args.max_requests:
            break
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        root = Path(temporary)
        (root / "source").mkdir()
        source_copy = root / "source" / "pairs_manifest.json"
        source_copy.write_bytes(source_bytes)
        recipe.save(root / "recipe.json")
        config = RunConfig(
            run_id=args.run_id or output.name,
            mode="offline",
            model=ModelIdentity(model_id=args.model_id, revision=args.model_revision),
            prompt=recipe.identity(),
            backend=BackendConfig(
                endpoint=args.endpoint,
                timeout_seconds=getattr(args, "timeout_seconds", 60.0),
                api_key_env=getattr(args, "api_key_env", None),
            ),
            sampling=SamplingConfig(
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_p=getattr(args, "top_p", 1.0),
                seed=args.seed,
                stop=getattr(args, "stop", ()),
            ),
            source_artifacts=(
                _artifact(root, "pairs_manifest", source_copy),
                _artifact(root, "recipe_definition", root / "recipe.json"),
            ),
        )
        config.save(root / "config.json")
        images, entries = {}, []
        for index, request in selected:
            prompt = render_prompt(request, config, recipe)
            # Keep the original pair available for human comparison. Only the
            # ImageParts actually in prompt.json become VLM inputs in unit 4.
            for observation in (request.current, *(ref.observation for ref in request.references)):
                for view in observation.views:
                    image_identity = (view.sha256, view.width, view.height)
                    if view.uri in images:
                        if images[view.uri] != image_identity:
                            raise ValueError("Conflicting preview image metadata")
                        continue
                    data = resolve_artifact(args.pairs_dir, view.uri).read_bytes()
                    if hashlib.sha256(data).hexdigest() != view.sha256:
                        raise ValueError("Selected preview image checksum mismatch")
                    destination = resolve_artifact(root, view.uri)
                    # The pair exporter writes images under this directory.
                    # Refuse an artifact path that could overwrite debug files.
                    if Path(view.uri).parts[0] != "images":
                        raise ValueError("Preview images must use an images/ artifact URI")
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    destination.write_bytes(data)
                    with Image.open(destination) as image:
                        if image.mode != "RGB" or image.format != "PNG" or image.size != (view.width, view.height):
                            raise ValueError("Selected preview image format/dimensions mismatch")
                        image.verify()
                    images[view.uri] = image_identity
            record_dir = root / "requests" / f"{index:06d}"
            request.save(record_dir / "request.json")
            prompt.save(record_dir / "prompt.json")
            (record_dir / "prompt.txt").write_text(prompt_text(prompt), encoding="utf-8")
            entries.append(
                {
                    "pair_index": index,
                    "request_id": request.request_id,
                    "request": _artifact(root, "request", record_dir / "request.json").to_dict(),
                    "prompt": _artifact(root, "prompt", record_dir / "prompt.json").to_dict(),
                    "transcript": _artifact(root, "transcript", record_dir / "prompt.txt").to_dict(),
                }
            )
        manifest = {
            "schema_version": 1,
            "kind": "reasoning_prompt_preview",
            "status": "preview_only",
            "renderer_version": RENDERER_VERSION,
            "parser_version": PARSER_VERSION,
            "config": _artifact(root, "config", root / "config.json").to_dict(),
            "recipe": _artifact(root, "recipe", root / "recipe.json").to_dict(),
            "source_pair_manifest": _artifact(root, "pairs_manifest", source_copy).to_dict(),
            "selection": {
                "max_requests": args.max_requests,
                "max_queries_per_episode": args.max_queries_per_episode,
            },
            "request_count": len(entries),
            "image_count": len(images),
            "entries": entries,
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        if output.exists() or output.is_symlink():
            raise FileExistsError("Output appeared during preview; choose a fresh destination")
        root.rename(output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--recipe", default="differential_v1", help="Built-in recipe name or custom .json file")
    parser.add_argument(
        "--model-id", required=True, help="Configured model ID; use preview-only before selecting a VLM"
    )
    parser.add_argument("--model-revision")
    parser.add_argument("--endpoint")
    parser.add_argument("--timeout-seconds", type=float, default=60.0)
    parser.add_argument("--api-key-env", help="Environment-variable NAME only; credential values are not logged")
    parser.add_argument("--run-id")
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--stop", nargs="+", default=[])
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-requests", type=int, default=20)
    parser.add_argument("--max-queries-per-episode", type=int, default=2)
    manifest = write_preview(parser.parse_args())
    print(json.dumps({name: manifest[name] for name in ("status", "request_count", "image_count")}, indent=2))


if __name__ == "__main__":
    main()
