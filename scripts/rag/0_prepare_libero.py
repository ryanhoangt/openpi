"""Prepare a leave-one-suite-out LIBERO split and shared train-only statistics."""

import logging

import tyro

from openpi.rag.preparation import ArgsConfig
from openpi.rag.preparation import prepare_libero

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    prepare_libero(tyro.cli(ArgsConfig))
