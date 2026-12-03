"""Object moves of `collect.py --perturb STEP:object:MM` on a ManiSkill scene."""

from __future__ import annotations

import numpy as np


def move_actor(u, name: str, dx) -> str | None:
    """Shift actor `name` (exact, else the first whose name contains it) of the unwrapped env u by dx (m), velocity
    zeroed. Returns the actor's name, or None if there is no such actor."""
    import torch

    actors = u.scene.actors
    key = name.lower().replace("_", "")
    actor = actors.get(name) or next((a for n, a in actors.items() if key in n.lower().replace("_", "")), None)
    if actor is None:
        return None
    s = actor.get_state().clone()
    s[..., :3] += torch.as_tensor(np.asarray(dx, dtype=np.float64), dtype=s.dtype, device=s.device)
    s[..., 7:] = 0.0
    actor.set_state(s)
    return actor.name
