"""Kitchen_D1 backend; task-specific code stops at this boundary."""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.mimicgen import MimicGenBackend


BUTTON_JOINT = "Button1_hinge"
BURNER_GEOM = "Stove1_collision_burner"
POT_BOTTOM_GEOM = "PotObject_body_0"
BREAD_GEOM = "cube_bread_g0"


class KitchenBackend(MimicGenBackend):
    """The one benchmark here whose success predicate is not a function of the state.

    `Kitchen_D0._check_success` keeps two latches on the environment object, set the
    first time the scene passes through an intermediate configuration and never
    cleared. A policy that looks only at positions and contacts cannot tell a pot that
    was cooked from one that was carried straight to the serving region, and neither
    can a stage contract -- so the latches are reported as task flags, which is the
    one channel in the state that is allowed to remember something.
    """

    success_flag_description = "Kitchen benchmark success predicate"
    extra_flags = {
        "stove_on": "the burner switch is currently on (Kitchen.buttons_on[1])",
        "has_stove_turned_on": "latched: the burner has been on at some point this episode",
        "has_stove_turned_on_with_pot_and_object": (
            "latched: the burner was on while the pot sat on it with the bread inside. "
            "This is the cooking requirement, and nothing in the final scene shows it -- "
            "once it is false it stays false for the rest of the episode"
        ),
    }
    summary_bodies = {
        "pot_pose": "PotObject_root",
        "bread_pose": "cube_bread_main",
        "serving_region_pose": "ServingRegionRed_main",
    }
    summary_joints = {"button_qpos": BUTTON_JOINT}

    def task_flags(self, env: Any) -> Mapping[str, Any]:
        # The switch is not read from the scene: `buttons_on` is a Python flag the
        # environment updates from the hinge angle in `_post_process`, which only runs
        # inside `step`. Anything that restores a frame instead of stepping -- offline
        # replay of a demonstration -- would otherwise read a stove that is off forever
        # and a cooking latch that never sets. MimicGen hits the same problem and calls
        # `_post_process` from `_get_observations` "for scripts that reset to
        # intermediate demonstration states"; the call is a pure function of the hinge
        # angle, so repeating it after a live step changes nothing.
        env._post_process()
        # `_check_success` is what advances the latches, so it is called next and the
        # latches are read afterwards; reading them in the other order reports the
        # state of one control step ago.
        success = self.success(env)
        return {
            "native_success": success,
            "stove_on": bool(env.buttons_on[1]),
            "has_stove_turned_on": bool(env.has_stove_turned_on),
            "has_stove_turned_on_with_pot_and_object":
                bool(env.has_stove_turned_on_with_pot_and_object),
        }

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        return {
            "source": "Kitchen_D0._check_success",
            "predicate": "pot_in_serving_region AND stove_turned_off AND object_in_pot AND "
                         "has_stove_turned_on_with_pot_and_object",
            "terms": {
                "pot_in_serving_region": (
                    "the pot body is within 0.05 m in x, 0.10 m in y and 0.05 m in z of the "
                    "serving region body; it is a box test on body centres, not a contact"
                ),
                "stove_turned_off": (
                    f"state['task_flags']['stove_on'] is false, i.e. the switch at joint "
                    f"{BUTTON_JOINT!r} has been pushed back off"
                ),
                "object_in_pot": (
                    f"geom {BREAD_GEOM!r} is in contact with any pot geom"
                ),
                "has_stove_turned_on_with_pot_and_object": (
                    "a latch: at some earlier step the burner was on while geom "
                    f"{POT_BOTTOM_GEOM!r} touched {BURNER_GEOM!r} and the bread was in the "
                    "pot. It is reported in state['task_flags'] because it cannot be "
                    "recomputed from the current scene"
                ),
            },
            "observable_from_state": True,
            "note": (
                "The order matters and the predicate does not say so: the cooking latch must "
                "be set before the stove is turned off and the pot is served. Serving first "
                "and cooking afterwards fails, because serving moves the pot off the burner."
            ),
        }
