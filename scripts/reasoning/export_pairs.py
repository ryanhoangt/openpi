"""Export current/reference image pairs without loading models or a simulator."""

import argparse
import json
from pathlib import Path

from openpi.reasoning.pairs import PairSelection
from openpi.reasoning.pairs import export_pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--top-k", type=int, default=1)
    parser.add_argument("--dataset-ids", nargs="+", default=[])
    parser.add_argument("--task-ids", nargs="+", type=int, default=[])
    parser.add_argument("--episode-ids", nargs="+", type=int, default=[])
    parser.add_argument("--query-stride", type=int, default=1)
    parser.add_argument("--max-queries-per-episode", type=int)
    args = parser.parse_args()
    selection = PairSelection(
        top_k=args.top_k,
        dataset_ids=args.dataset_ids,
        task_ids=args.task_ids,
        episode_ids=args.episode_ids,
        query_stride=args.query_stride,
        max_queries_per_episode=args.max_queries_per_episode,
    )
    manifest = export_pairs(args.cache_dir, args.output_dir, selection=selection)
    print(
        json.dumps(
            {
                "output_dir": str(args.output_dir.resolve()),
                "pairs": manifest.pair_count,
                "images": manifest.image_count,
                "partition": manifest.partition,
                "source_fingerprint": manifest.source_fingerprint,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
