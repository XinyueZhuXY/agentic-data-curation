"""Choose the best of several looks at the stove switch.

The hand can hide the switch from the exterior camera (at the start it often
hovers right in front of it), so the switch is looked at more than once and
the look whose hinge estimate rests on the most evidence wins: the fully seen
off-state crown, then the round base, then the paddle alone.
"""

import logging
from typing import TypedDict

from gap import NodeContext

_log = logging.getLogger(__name__)

QUALITY = {"crown": 3.0, "base": 2.0, "paddle": 1.0}


class Output(TypedDict):
    hinge: dict
    quality: float
    source: str


def run(ctx: NodeContext, candidates: list | None = None, prior_hinge: dict | None = None,
        prior_quality: float = 0.0, required: bool = True, penalties: list | None = None) -> Output:
    """``penalties``: per candidate, subtracted from its quality (a farther camera's look ranks lower)."""
    best = (float(prior_quality or 0.0), prior_hinge, "prior")
    pen = list(penalties or [])
    looks = []
    for i, sw in enumerate(candidates or []):
        if not sw:
            continue
        q = QUALITY.get(sw.get("hinge_source", ""), 0.0) - (float(pen[i]) if i < len(pen) else 0.0)
        looks.append({"look": i, "source": sw.get("hinge_source"), "quality": q, "hinge": sw.get("hinge")})
        if q > best[0]:
            best = (q, sw["hinge"], f"look{i}:{sw.get('hinge_source')}")
    quality, hinge, source = best
    _log.info("switch", extra={"data": {"quality": quality, "source": source, "hinge": hinge, "looks": looks}})
    if quality <= 0.0 or not hinge:
        if required:
            raise RuntimeError("switch not located in any look")
        hinge = {"x": 0.0, "y": 0.0, "z": 0.0}
    return {"hinge": hinge, "quality": quality, "source": source}
