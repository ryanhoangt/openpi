"""Stage 2 of RA-VLA: build a task-scoped memory from selected support demos."""

import logging

import tyro

from openpi.rag.memory_building import ArgsConfig
from openpi.rag.memory_building import run_build

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    run_build(tyro.cli(ArgsConfig))
