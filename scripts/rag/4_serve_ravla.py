"""Stage 4 of RA-VLA: serve RA-pi05 using the standard OpenPI WebSocket protocol."""

import logging
import os

import tyro

from openpi.rag.policy import ArgsConfig
from openpi.rag.policy import create_policy
from openpi.serving.websocket_policy_server import WebsocketPolicyServer


def main(args: ArgsConfig):
    policy = create_policy(args)
    metadata = {**policy.metadata, "server_id": args.server_id, "pid": os.getpid()}
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=metadata).serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
    main(tyro.cli(ArgsConfig))
