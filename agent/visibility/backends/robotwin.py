"""RoboTwin 2.0 backend (SAPIEN 3): each recorded episode rebuilt with the task's own setup_demo(seed), as the failure
analysis does it (benchmarks/robotwin/failure_analysis_scene.py: the privileged code's task class for demos and code
checks, RoboTwin's official one for policy runs; setup_demo without planners, which leaves the object layout
unchanged), the recorded flat simulator state written (rt_common.set_flat_state) and the policy cameras rendered with
SAPIEN's segmentation.

Cameras: RoboTwin's own camera objects of the episode (task_config demo_clean: head_camera, a D435 at 320x240, fovy
37; left_camera / right_camera, the D435 wrist cameras, posed from the robot's camera links before every render, as
RoboTwin's _update_render does), so intrinsics, pose and image orientation are those of the recorded frames.
Segmentation: SAPIEN's actor-level label (channel 1 of the "Segmentation" picture = the entity's per_scene_id).

Objects: task.json entities by `body` / `bodies` = attributes of the task object (an Actor, a list of Actors, a sapien
Entity, or an articulated Actor: all its links); multi-task settings read tasks/<task>.json beside the setting's
scene. Robot: the aloha-agilex links of each arm (`fl_*` + left_camera -> left_arm, `fr_*` + right_camera ->
right_arm) and the remaining robot links (`robot_base`). --objects NAME=PART+PART: a part is a task attribute, an
entity name or a robot link name.

`alone`: every other render body hidden (RenderBodyComponent.visibility = 0), one render per object for all cameras.

Episodes: the task is the episode's `task` attribute (multi-task demos), else the task id in a multi-task evaluation's
episode key (demo_<(task id + 1) * 10^8 + seed>) or file name (<task>_shard<k>.hdf5), else --opt task=..., else the
demos' env_args. Options: task=<task> (default for single-task settings: the setting's task),
task_config=demo_clean.
Needs RoboTwin's environment ($ROBOTWIN_ROOT) and a GPU with Vulkan.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from .base import Backend, parse_objects, task_entities, write_sources

SINGLE_TASK = {"robotwin_pick_dual_bottles_dp": "pick_dual_bottles"}
UID = 100_000_000          # multi-task evaluations: episode id = (task id + 1) * UID + scene seed
ARM_OF = {"fl_": "left_arm", "left_camera": "left_arm", "fr_": "right_arm", "right_camera": "right_arm"}


def _arm(link: str) -> str:
    for pre, arm in ARM_OF.items():
        if link.startswith(pre):
            return arm
    return "robot_base"


class RoboTwinBackend(Backend):
    name = "robotwin"

    def __init__(self, cfg):
        super().__init__(cfg)
        rt = Path(cfg.code) / "benchmarks" / "robotwin"
        if str(rt) not in sys.path:
            sys.path.insert(0, str(rt))
        import failure_analysis_scene as fas
        import rt_common
        self.fas, self.rt_common = fas, rt_common
        self.run_dir = write_sources(cfg.work, cfg.sources)
        self.task_config = cfg.opts.get("task_config", "demo_clean")
        self.env_args = {}
        if cfg.sources.get("demos"):
            import h5py
            with h5py.File(cfg.sources["demos"], "r") as f:
                ea = (f["data"] if "data" in f else f).attrs.get("env_args")
                self.env_args = json.loads(ea) if ea else {}
        self.scenes: dict[str, object] = {}
        self.env = None

    # ---- episodes
    def _task_of(self, ep: dict, attrs: dict) -> str:
        if attrs.get("task"):
            t = attrs["task"]
            return t.decode() if isinstance(t, bytes) else str(t)
        import multitask
        k = int(re.sub(r"\D", "", ep["key"]) or 0)
        if k >= UID:
            return multitask.TASKS[k // UID - 1]
        m = re.match(r"(.+)_shard\d+", Path(ep["file"]).stem)
        if m and m.group(1) in multitask.TASKS:
            return m.group(1)
        if self.cfg.opts.get("task"):
            return self.cfg.opts["task"]
        if self.cfg.setting in SINGLE_TASK:
            return SINGLE_TASK[self.cfg.setting]
        name = self.env_args.get("env_name")
        if name and name not in ("multitask", "robotwin10"):
            return name
        raise SystemExit(f"episode {ep['key']}: cannot tell its RoboTwin task (pass --opt task=...)")

    def _scene(self, task: str):
        sc = self.scenes.get(task)
        if sc is None:
            sc = self.fas.Scene(self.run_dir, task=task, task_config=self.task_config)
            td = (self.env_args.get("env_kwargs") or {}).get("teacher_dir")
            sc.code_dir = (os.path.join(td, task) if td and os.path.isdir(os.path.join(td, task)) else td)
            sc._args = self.rt_common.task_args(task, self.task_config, need_plan=False, save_data=False, render_freq=0)
            self.scenes[task] = sc
        return sc

    def open(self, ep: dict) -> int:
        import h5py
        with h5py.File(ep["file"], "r") as h:
            g = h[ep["group"]]
            attrs = dict(g.attrs)
            self.states = np.asarray(g["states"], np.float64)
        self.task = self._task_of(ep, attrs)
        # multi-task settings: the task, to keep the steps of different tasks apart (read by run.py if it supports it)
        self.label_prefix = "" if self.cfg.setting in SINGLE_TASK else self.task
        self.sc = self._scene(self.task)
        seed = int(attrs.get("seed", ep["seed"]))
        if seed >= UID:
            seed %= UID
        self.sc.open("policy" if ep["kind"] == "eval" else "demo", seed)
        self.env = self.sc.env
        self._index()
        return len(self.states)

    def _index(self) -> None:
        import sapien
        from envs.utils.actor_utils import Actor
        env = self.env
        key = lambda e: int(e.per_scene_id)

        def entities(v) -> list:
            if isinstance(v, (list, tuple)):
                return [x for item in v for x in entities(item)]
            if isinstance(v, sapien.Entity):
                return [v]
            if isinstance(v, Actor):
                e = getattr(v, "actor", None) or getattr(v, "entity", None) or v
                if hasattr(e, "per_scene_id"):
                    return [e]
                if hasattr(e, "get_links"):
                    return [link.entity for link in e.get_links()]
            return []
        attrs = {a: entities(v) for a, v in vars(env).items()
                 if isinstance(v, (Actor, sapien.Entity)) or (isinstance(v, (list, tuple)) and v
                                                              and all(isinstance(x, Actor) for x in v))}
        attrs = {a: es for a, es in attrs.items() if es}
        robot_links = {}
        for ent in (env.robot.left_entity, env.robot.right_entity):
            for link in ent.get_links():
                robot_links[link.get_name()] = link.entity
        by_name = {}
        for e in env.scene.get_entities():
            by_name.setdefault(e.get_name(), []).append(e)

        def resolve(part: str) -> list:
            if part in attrs:
                return attrs[part]
            if part in robot_links:
                return [robot_links[part]]
            return by_name.get(part, [])
        names, parts, robot, ids, missing = [], [], [], [], []
        explicit = parse_objects(self.cfg.objects)
        if explicit:
            for n, ps in explicit.items():
                bad = [p for p in ps if not resolve(p)]
                if bad:
                    raise SystemExit(f"--objects {n}: no task attribute, entity or robot link {bad} in this episode "
                                     f"(task attributes: {sorted(attrs)})")
                names.append(n); parts.append(ps); robot.append(False)
                ids.append({key(e) for p in ps for e in resolve(p)})
        else:
            tj = Path(self.cfg.code) / "agent" / "failure_analysis" / "tasks" / self.cfg.setting
            tj = tj / "task.json" if (tj / "task.json").exists() else tj / "tasks" / f"{self.task}.json"
            for n, e in task_entities(tj).items():
                ps = [b for b in ([e["body"]] if e.get("body") else []) + list(e.get("bodies") or [])]
                got = {key(x) for p in ps for x in resolve(p)}
                if not got:
                    missing.append(n)
                    continue
                names.append(n); parts.append(ps); robot.append(False); ids.append(got)
        taken = set().union(*ids) if ids else set()
        arms: dict[str, set] = {}
        for ln, e in robot_links.items():
            if key(e) not in taken:
                arms.setdefault(_arm(ln), set()).add(key(e))
        for arm in ("left_arm", "right_arm", "robot_base"):
            if arms.get(arm):
                names.append(arm); robot.append(True); ids.append(arms[arm])
                parts.append(sorted(ln for ln, e in robot_links.items() if key(e) in arms[arm]))
        self.names, self.parts, self.robot, self.missing = names, parts, robot, missing
        top = max([key(e) for e in env.scene.get_entities()] + [0]) + 1
        self.lut = np.full(top + 1, -1, np.int16)
        for gi, s in enumerate(ids):
            for i in s:
                if i <= top:
                    self.lut[i] = gi
        self.ids = ids
        self.bodies = []   # (per_scene_id, RenderBodyComponent)
        for e in env.scene.get_entities():
            c = e.find_component_by_type(sapien.render.RenderBodyComponent)
            if c is not None:
                self.bodies.append((key(e), c))
        cams = env.cameras
        table = {"left_camera": getattr(cams, "left_camera", None), "right_camera": getattr(cams, "right_camera", None)}
        table.update(zip(cams.static_camera_name, cams.static_camera_list))
        self.cams = {}
        for c in self.cfg.cams:
            if table.get(c) is None:
                raise SystemExit(f"camera {c} is not in this RoboTwin scene (cameras: {sorted(k for k, v in table.items() if v)})")
            self.cams[c] = table[c]

    def objects(self):
        return self.names, self.parts, self.robot

    # ---- rendering
    def _pictures(self) -> dict:
        env = self.env
        env.cameras.update_wrist_camera(env.robot.left_camera.get_pose(), env.robot.right_camera.get_pose())
        env.scene.update_render()
        out = {}
        for c, cam in self.cams.items():
            cam.take_picture()
            out[c] = cam
        return out

    def _labels(self, cam) -> np.ndarray:
        seg = np.asarray(cam.get_picture("Segmentation"))[..., 1].astype(np.int64)
        seg = np.clip(seg, 0, len(self.lut) - 1)
        return self.lut[seg]

    def render(self, t: int, rgb: bool = False) -> dict:
        self.sc.set_state(self.states[t])
        G = len(self.names)
        out = {}
        for c, cam in self._pictures().items():
            img = None
            if rgb:
                img = (np.asarray(cam.get_picture("Color"))[..., :3] * 255).clip(0, 255).astype(np.uint8)
            out[c] = {"labels": self._labels(cam), "alone": np.zeros(G, np.float64), "rgb": img}
        vis0 = [(c, b.visibility) for _, b in self.bodies for c in [b]]
        try:
            for g in range(G):
                for i, b in self.bodies:
                    b.visibility = 1.0 if i in self.ids[g] else 0.0
                for c, cam in self._pictures().items():
                    out[c]["alone"][g] = float((self._labels(cam) == g).sum())
        finally:
            for b, v in vis0:
                b.visibility = v
            self.env.scene.update_render()
        return out

    def close(self) -> None:
        for sc in self.scenes.values():
            try:
                sc.close()
            except Exception:  # noqa: BLE001
                pass
        self.scenes = {}
