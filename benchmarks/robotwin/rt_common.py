"""Shared helpers: locate RoboTwin, build the task args dict exactly like RoboTwin's own scripts do.

RoboTwin uses relative paths (./task_config, ./assets), so every entry point chdirs into ROBOTWIN_ROOT first.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys

ROBOTWIN_ROOT = os.path.abspath(os.path.expanduser(os.environ.get("ROBOTWIN_ROOT", "RoboTwin")))
DATA_ROOT = os.path.abspath(os.path.expanduser(os.environ.get("DATA_ROOT", "data")))


def enter_robotwin() -> None:
    os.chdir(ROBOTWIN_ROOT)
    for p in (ROBOTWIN_ROOT, os.path.join(ROBOTWIN_ROOT, "policy"), os.path.join(ROBOTWIN_ROOT, "description/utils")):
        if p not in sys.path:
            sys.path.insert(0, p)


def load_task_class(task: str, code_dir: str | None = None):
    """The task class. code_dir/<task>.py (a copy of envs/<task>.py, possibly edited) overrides the official one."""
    enter_robotwin()
    if code_dir:
        path = os.path.join(os.path.abspath(code_dir), f"{task}.py")
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location(f"envs._code_{task}", path,
                                                          submodule_search_locations=None)
            mod = importlib.util.module_from_spec(spec)
            mod.__package__ = "envs"          # so `from ._base_task import Base_Task` resolves inside envs/
            sys.modules[spec.name] = mod
            spec.loader.exec_module(mod)
            return getattr(mod, task)
    mod = importlib.import_module(f"envs.{task}")
    return getattr(mod, task)


def task_args(task: str, task_config: str = "demo_clean", **overrides) -> dict:
    """Same dict RoboTwin's collect_data.py / eval_policy.py builds from task_config/<cfg>.yml."""
    import yaml
    enter_robotwin()
    from envs import CONFIGS_PATH
    with open(f"./task_config/{task_config}.yml", encoding="utf-8") as f:
        args = yaml.safe_load(f)
    args["task_name"] = task
    args["task_config"] = task_config
    with open(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"), encoding="utf-8") as f:
        emb_types = yaml.safe_load(f)
    emb = args["embodiment"]

    def emb_file(e):
        return emb_types[e]["file_path"]

    def emb_cfg(robot_file):
        with open(os.path.join(robot_file, "config.yml"), encoding="utf-8") as f:
            return yaml.safe_load(f)

    if len(emb) == 1:
        args["left_robot_file"] = args["right_robot_file"] = emb_file(emb[0])
        args["dual_arm_embodied"] = True
        args["embodiment_name"] = str(emb[0])
    else:
        args["left_robot_file"], args["right_robot_file"] = emb_file(emb[0]), emb_file(emb[1])
        args["embodiment_dis"] = emb[2]
        args["dual_arm_embodied"] = False
        args["embodiment_name"] = f"{emb[0]}+{emb[1]}"
    args["left_embodiment_config"] = emb_cfg(args["left_robot_file"])
    args["right_embodiment_config"] = emb_cfg(args["right_robot_file"])
    with open(os.path.join(CONFIGS_PATH, "_camera_config.yml"), encoding="utf-8") as f:
        cams = yaml.safe_load(f)
    head = args["camera"]["head_camera_type"]
    args["head_camera_h"], args["head_camera_w"] = cams[head]["h"], cams[head]["w"]
    args.update(overrides)
    return args


# ---------------------------------------------------------------- flat simulator state (replay / failure analysis)
# Layout: for every dynamic rigid body that is not an articulation link, in scene order: pose p(3) q(4) and
# linear(3)/angular(3) velocity; then for every articulation (robot, articulated objects): root pose p q (7),
# qpos (dof), qvel (dof). state_layout() names every block so recorded states stay readable.

def _dynamic_bodies(scene):
    import sapien
    out = []
    for ent in scene.get_entities():
        comp = ent.find_component_by_type(sapien.physx.PhysxRigidDynamicComponent)
        if comp is not None:
            out.append((ent, comp))
    return out


def state_layout(task_env) -> list[tuple[str, str, int]]:
    """[(kind, name, length)] in the order get_flat_state writes them."""
    scene = task_env.scene
    lay = [("body", ent.get_name(), 13) for ent, _ in _dynamic_bodies(scene)]
    for art in scene.get_all_articulations():
        lay.append(("articulation", art.get_name(), 7 + 2 * art.dof))
    return lay


def get_flat_state(task_env):
    import numpy as np
    scene = task_env.scene
    parts = []
    for ent, comp in _dynamic_bodies(scene):
        p = ent.get_pose()
        parts += [p.p, p.q, comp.get_linear_velocity(), comp.get_angular_velocity()]
    for art in scene.get_all_articulations():
        rp = art.get_root_pose()
        parts += [rp.p, rp.q, art.get_qpos(), art.get_qvel()]
    return np.concatenate([np.asarray(x, dtype=np.float64).ravel() for x in parts]) if parts else np.zeros(0)


def set_flat_state(task_env, s):
    import numpy as np
    import sapien
    s = np.asarray(s, dtype=np.float64)
    scene = task_env.scene
    i = 0
    for ent, comp in _dynamic_bodies(scene):
        ent.set_pose(sapien.Pose(s[i:i + 3], s[i + 3:i + 7]))
        comp.set_linear_velocity(s[i + 7:i + 10])
        comp.set_angular_velocity(s[i + 10:i + 13])
        i += 13
    for art in scene.get_all_articulations():
        n = art.dof
        art.set_root_pose(sapien.Pose(s[i:i + 3], s[i + 3:i + 7]))
        art.set_qpos(s[i + 7:i + 7 + n])
        art.set_qvel(s[i + 7 + n:i + 7 + 2 * n])
        i += 7 + 2 * n
    if i != len(s):
        raise ValueError(f"state length {len(s)} does not match this scene's layout ({i})")


def object_poses(task_env) -> dict:
    """Poses (x y z qw qx qy qz) of the task's objects: every Actor attribute of the task instance."""
    from envs.utils.actor_utils import Actor
    out = {}
    for k, v in vars(task_env).items():
        if isinstance(v, Actor):
            p = v.get_pose()
            out[k] = [float(x) for x in list(p.p) + list(p.q)]
    return out
