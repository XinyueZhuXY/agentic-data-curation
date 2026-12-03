"""Terminal marker: names the subgraph's exit value in its ``route`` field."""

from typing import TypedDict

from gap import NodeContext


class Output(TypedDict):
    route: str


def run(ctx: NodeContext, route: str) -> Output:
    return {"route": route}
