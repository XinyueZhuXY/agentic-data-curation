"""Route on the scene perception verdict.

``found`` goes on to the grasp. Anything else raises with the perception's
own evidence, which the subgraph's ``on_error: not_found`` exit carries to
the top-level graph (a missing can or basket leaves nothing safe to do).
"""

import logging
from typing import TypedDict

from gap import NodeContext

logger = logging.getLogger(__name__)


class Output(TypedDict):
    route: str


def run(ctx: NodeContext, route: str, evidence: str = "") -> Output:
    logger.info("scene %s: %s", route, evidence)
    if route != "found":
        raise RuntimeError(f"scene not perceived: {evidence}")
    return {"route": "found"}
