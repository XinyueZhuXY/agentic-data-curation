"""Optional helpers for hand-written policies: rigid-body maths, phases, instrumentation.

Importing this is never required. It exists because every code policy otherwise
reopens the same three problems -- converting 4x4 poses, sequencing phases with
timeouts, and logging enough to diagnose a failure -- and the third one is the
one agents skip, which is why they end up guessing at fixes.

    from policy_utils import PhaseMachine, limit_fractions, servo

The runner reads `stage` (a label of your own), `events` and `terminal_reason` off the
policy object, so forward them when you keep the machine as a field:

    class Policy:
        def reset(self):
            self.m = PhaseMachine(BUDGETS, start="approach")
        stage = property(lambda self: self.m.phase)
        events = property(lambda self: self.m.events)
        terminal_reason = property(lambda self: self.m.terminal_reason)
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np


MAX_EVENTS = 4000


# --- rigid-body maths -------------------------------------------------------


def pose(matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    """Split a 4x4 homogeneous pose into (position, rotation)."""
    value = np.asarray(matrix, dtype=np.float64)
    return value[:3, 3].copy(), value[:3, :3].copy()


def unit(vector: Any) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float64)
    norm = float(np.linalg.norm(value))
    return value / norm if norm > 1e-12 else value


def log_so3(rotation: Any) -> np.ndarray:
    """Rotation matrix to axis-angle vector, stable at 0 and pi."""
    value = np.asarray(rotation, dtype=np.float64)
    angle = float(np.arccos(np.clip((np.trace(value) - 1.0) / 2.0, -1.0, 1.0)))
    if angle < 1e-9:
        return np.zeros(3)
    if angle > np.pi - 1e-6:
        # Near a half turn the skew part vanishes; read the axis off R + I instead.
        axis = np.sqrt(np.clip(np.diag(value) + 1.0, 0.0, None) / 2.0)
        index = int(np.argmax(axis))
        column = (value[:, index] + np.eye(3)[:, index]) / (2.0 * max(axis[index], 1e-9))
        return unit(column) * angle
    skew = (value - value.T) / (2.0 * np.sin(angle))
    return np.array([skew[2, 1], skew[0, 2], skew[1, 0]]) * angle


def rot_z(angle: float) -> np.ndarray:
    cos, sin = float(np.cos(angle)), float(np.sin(angle))
    return np.array([[cos, -sin, 0.0], [sin, cos, 0.0], [0.0, 0.0, 1.0]])


def to_frame(frame: Any, point: Any) -> np.ndarray:
    """Express a world point in the frame of a 4x4 pose."""
    origin, rotation = pose(frame)
    return rotation.T @ (np.asarray(point, dtype=np.float64) - origin)


def from_frame(frame: Any, point: Any) -> np.ndarray:
    origin, rotation = pose(frame)
    return origin + rotation @ np.asarray(point, dtype=np.float64)


def servo(
    p_cur: Any, R_cur: Any, p_des: Any, R_des: Any, grip: float, *,
    pos_scale: float, rot_scale: float, vmax: float = 0.030, wmax: float = 0.30,
    dims: int = 7,
) -> np.ndarray:
    """One normalized delta-pose action that moves toward a target pose.

    `pos_scale` and `rot_scale` are the controller's full-scale output per step;
    read them from the briefing's `control.output_range_per_action` rather than
    guessing, because they differ between controllers. `vmax` and `wmax` cap how
    much is requested per step, which is what keeps a long reach from saturating
    into an overshoot.
    """
    p_cur = np.asarray(p_cur, dtype=np.float64)
    delta = np.asarray(p_des, dtype=np.float64) - p_cur
    distance = float(np.linalg.norm(delta))
    if distance > vmax:
        delta = delta * (vmax / distance)
    twist = log_so3(np.asarray(R_des, dtype=np.float64) @ np.asarray(R_cur, dtype=np.float64).T)
    angle = float(np.linalg.norm(twist))
    if angle > wmax:
        twist = twist * (wmax / angle)
    action = np.zeros(dims)
    action[:3] = delta / pos_scale
    action[3:6] = twist / rot_scale
    action[6] = float(grip)
    return np.clip(action, -1.0, 1.0)


# --- instrumentation --------------------------------------------------------


def limit_fractions(state: Mapping[str, Any], joints: Iterable[str] | None = None) -> dict[str, float]:
    """Where each limited joint sits inside its own travel: 0.0 and 1.0 are the stops.

    Log this from the first episode. A joint pinned at 0.0 or 1.0 explains a whole
    class of failures that look like bad targets or weak gains but are neither: the
    arm is against a stop and cannot move the way the servo is asking.
    """
    limits = state["joint_limits"]
    names = list(joints) if joints is not None else list(limits)
    out: dict[str, float] = {}
    for name in names:
        low, high = (float(value) for value in limits[name])
        if high - low <= 1e-9:
            continue
        value = state["joints"][name]
        out[name] = round(float((float(np.ravel(value)[0]) - low) / (high - low)), 4)
    return out


def limit_alarm(
    state: Mapping[str, Any], joints: Iterable[str] | None = None, band: float = 0.1
) -> dict[str, float]:
    """Only the joints within `band` of a stop. Empty is the healthy case."""
    return {name: value for name, value in limit_fractions(state, joints).items()
            if value < band or value > 1.0 - band}


# --- phases -----------------------------------------------------------------


class PhaseMachine:
    """A phase sequencer with per-phase budgets and an audit trail.

    `budgets` maps phase id to its step limit. Every transition is recorded, so a
    failed episode carries its own explanation instead of needing a rerun to get one.
    """

    def __init__(self, budgets: Mapping[str, int], start: str):
        self.budgets = dict(budgets)
        self.start = start
        self.reset()

    def reset(self) -> None:
        self.t = 0
        self.phase_t = 0
        self.phase = self.start
        self.events: list[dict[str, Any]] = []
        self.terminal_reason: str | None = None
        self.counters: dict[str, int] = {}

    @property
    def over(self) -> bool:
        """True once this phase has used its budget."""
        return self.phase_t >= self.budgets.get(self.phase, 1 << 30)

    def tick(self) -> None:
        """Advance both clocks; call once per act()."""
        self.t += 1
        self.phase_t += 1

    def log(self, event: str, **fields: Any) -> None:
        if len(self.events) < MAX_EVENTS:
            self.events.append({"t": self.t, "phase": self.phase, "event": event, **fields})

    def go(self, phase: str, event: str, **fields: Any) -> None:
        self.log(event, next_phase=phase, **fields)
        self.phase = phase
        self.phase_t = 0

    def budget_left(self, phase: str | None = None) -> int:
        return int(self.budgets.get(phase or self.phase, 1 << 30)) - self.phase_t

    def attempt(self, name: str, limit: int) -> bool:
        """Consume one of `limit` bounded retries for `name`; False when spent.

        Recoveries have to be bounded, otherwise a policy that can always retry
        will spend the whole horizon retrying and report no reason for the loss.
        """
        used = self.counters.get(name, 0)
        if used >= limit:
            return False
        self.counters[name] = used + 1
        return True

    def finish(self, reason: str, **fields: Any) -> None:
        """Ask the runner to stop the episode and record why."""
        self.log(reason, **fields)
        self.terminal_reason = reason
        self.phase = "terminal"
