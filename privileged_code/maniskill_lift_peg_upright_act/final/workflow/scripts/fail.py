"""Terminal failure marker: raise with the upstream evidence as the reason."""
from typing import Any, TypedDict

from gap import NodeContext


class Output(TypedDict):
    ok: bool


def run(ctx: NodeContext, reason: str = "", evidence: Any = None) -> Output:
    raise RuntimeError(f"{reason}: {evidence}")
