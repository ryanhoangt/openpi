"""Stage 3 of RA-VLA: train an RA-pi05 policy from a fixed retrieval memory."""

import logging

import tyro

from openpi.rag.training import ArgsConfig
from openpi.rag.training import run_training

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    run_training(tyro.cli(ArgsConfig))
