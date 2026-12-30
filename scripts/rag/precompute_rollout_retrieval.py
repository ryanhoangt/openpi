"""Recompute ranked retrieval from saved two-camera rollout videos."""

import json
import logging

import tyro

from openpi.rag.rollout_diagnostics import ArgsConfig
from openpi.rag.rollout_diagnostics import run_export

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    print(json.dumps(run_export(tyro.cli(ArgsConfig)), indent=2))
