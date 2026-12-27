"""Stage 1 of RA-VLA: train the action-aware retriever on explicit train episodes."""

import logging

import tyro

from openpi.rag.retriever_training import ArgsConfig
from openpi.rag.retriever_training import run_training

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    run_training(tyro.cli(ArgsConfig))
