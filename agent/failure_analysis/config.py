"""Attribution vocabulary and settings.

The task's ordered stages (in the node view: the privileged code's nodes) are the smallest progress units.
The attribution checks timing, path and supported state over each whole stage; contact is an optional
observation inside a stage. Each deviation carries a plain name (timing, path, state, contact, stall) and
the detector fields the origin rule reads.
"""
from __future__ import annotations

from dataclasses import dataclass

PHASES = ("stage",)
PHASE_ENDS = {"stage": "the privileged-code-specific stage completion predicate holds"}


def unit_of(kind: str, feature: str, interval: str | None) -> dict | None:
    """Attach stage/check labels and the unit fields the ranker reads."""
    checks = {
        "delayed_progress": ("timing", "stage_duration"),
        "wandering": ("path", "stage_path"),
        "persistent_state": ("state", "stage_state"),
        "milestone": ("state", "stage_end_state"),
        "contact_pose": ("contact", "first_contact_pose"),
        "placement_offset": ("contact", "first_target_contact_offset"),
        "object_continuation": ("state", "joint_range"),
        "stall": ("stall", "completion"),
        "unexpected_contact": ("contact", "robot_contact"),
    }
    if kind not in checks:
        return None
    check, detail = checks[kind]
    return {"unit": "stage", "unit_name": interval or "stage", "check": check,
            "check_detail": detail, "legacy_unit": "stage"}

# detector kind -> evidence group
OLD_TO_CLASS = {
    "delayed_progress": "progress",
    "wandering": "transition", "contact_pose": "transition", "placement_offset": "transition",
    "object_continuation": "transition", "persistent_state": "state_support", "milestone": "state_support",
    "stall": "fallback",
}
# detector kind -> evidence family (recorded on each deviation)
FAMILY = {"placement_offset": "event_state", "contact_pose": "event_state",
          "object_continuation": "terminal_progress", "persistent_state": "knn_residual",
          "milestone": "knn_residual", "stall": "stall", "delayed_progress": "delayed_progress",
          "wandering": "interval_path", "unexpected_contact": "robot_contact"}
SEMANTIC = {"delayed_progress", "wandering", "contact_pose", "placement_offset", "object_continuation",
            "unexpected_contact"}
STATE_SUPPORT = {"persistent_state", "milestone"}

@dataclass
class Config:
    """Attribution settings."""
    alpha: float = 0.02                 # envelope tail (privileged code 98th percentile)
    benign_or: float = 2.0              # evidence this common in successes is recoverable
    conf_min: float = 0.6               # grounding confidence below this -> stage only
    sustain: int = 5                    # frames a stage flag must hold to count as completed
    # the stage's ordered phases; the last one always terminates on the stage predicate
    phases: tuple = PHASES
    legacy_stall: bool = True              # stall at 1.25 x privileged code max duration
    knn_tier: bool = False                 # state support may be an origin
    motion_candidates: bool = True         # wandering as its own evidence
    recovery_on_time: bool = False         # recovery requires the later stage ON TIME
    placement_stride: int = 1              # placement contact scan stride (frames)
    report_legacy_fields: bool = False     # compute additional report-only fields
    # Origin rule. Benign: a deviation is benign unless the 95% lower bound of its
    # failure-vs-success odds ratio is >= benign_or. Recovered: a deviation followed by a completed
    # later stage is recovered unless, among runs that completed the next stage, the 95% lower bound
    # of its failure risk ratio is >= benign_or (carried over). False: point odds ratio only, no recovery test.
    strict_origin: bool = True
    ci_z: float = 1.96


DEFAULT = Config()
