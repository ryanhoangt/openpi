"""Run a small verified prompt preview against a real or mock VLM endpoint."""

import argparse
import json
from pathlib import Path

from openpi.reasoning.smoke import run_smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preview-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--max-requests", type=int, default=1)
    args = parser.parse_args()
    manifest = run_smoke(args.preview_dir, args.output_dir, max_requests=args.max_requests)
    print(
        json.dumps(
            {name: manifest[name] for name in ("status", "request_count", "completed_count", "counts")}, indent=2
        )
    )
    if manifest["counts"]["invalid"] or manifest["counts"]["error"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
