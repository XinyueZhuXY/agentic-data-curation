"""ManiSkill3 backend (mani_skill 3.0.0b15, SAPIEN 3): LiftPegUpright-v1 with a Panda.

Each episode is rebuilt as the policy's frames are rendered (benchmarks/maniskill/render_states.py, eval.py):
gym.make(ENV_ID, obs_mode "rgb+segmentation", pd_ee_delta_pose, sensor shader "default", CPU simulation),
env.reset(seed), then every recorded flat state (`states`, the failure analysis's layout: actors then articulations,
names sorted) is written with set_state_dict. The policy camera (base_camera, 128x128) is the env's own sensor with
its own pose and intrinsics; the label image is its Segmentation texture (per-pixel per-scene ids: actors and
robot links, `segmentation_id_map`), in the orientation of the recorded frames (obs/base_camera_image).

Objects: task.json entities by `body` = actor name (peg; the table is not measured), then the robot (every link of
the Panda: `robot`). --objects NAME=PART+PART: a part is an actor or robot link name.
`alone`: the object's own render bodies rendered with every other render body (other actors, the ground, the table,
the robot) made invisible (RenderBodyComponent.visibility = 0), restored afterwards.
Needs one GPU for the renderer (Vulkan).
"""
from __future__ import annotations

import os

import numpy as np

from .base import Backend, parse_objects, task_entities

ENV_ID = "LiftPegUpright-v1"
CAMERA = "base_camera"


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class ManiSkillBackend(Backend):
    name = "maniskill"

    def __init__(self, cfg):
        super().__init__(cfg)
        if os.environ.get("FAILURE_ANALYSIS_CUDA") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
            os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["FAILURE_ANALYSIS_CUDA"]
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401
        import torch
        self.torch = torch
        env_id = cfg.opts.get("env_id", ENV_ID)
        self.env = gym.make(env_id, obs_mode="rgb+segmentation", control_mode="pd_ee_delta_pose", render_mode="rgb_array",
                            reward_mode="sparse", sensor_configs=dict(shader_pack="default"),
                            human_render_camera_configs=dict(shader_pack="default"), sim_backend="cpu",
                            reconfiguration_freq=1, max_episode_steps=int(cfg.opts.get("max_episode_steps", 100)))
        self.names = None

    # ---- episodes
    def open(self, ep: dict) -> int:
        import h5py
        import sapien
        with h5py.File(ep["file"], "r") as h:
            self.states = np.asarray(h[ep["group"]]["states"], np.float32)
        self.env.reset(seed=int(ep["seed"]))
        u = self.u = self.env.unwrapped
        for c, (hh, ww) in self.cfg.cams.items():
            if c not in u._sensors:
                raise SystemExit(f"camera {c} is not a sensor of this env (sensors: {list(u._sensors)})")
        sd = u.get_state_dict()
        self.layout = [(k, n, int(_np(sd[k][n]).shape[-1])) for k in ("actors", "articulations") for n in sorted(sd.get(k, {}))]
        # segmentation id -> object, and every render body (for `alone`)
        robot_links = {l.name: l for l in u.agent.robot.get_links()}
        actors = {(k[:-2] if k.endswith("_0") else k): a for k, a in u.scene.actors.items()}
        explicit = parse_objects(self.cfg.objects)
        missing = []
        if explicit:
            spec = explicit
            bad = [p for ps in spec.values() for p in ps if p not in actors and p not in robot_links]
            if bad:
                raise SystemExit(f"--objects: no actor or robot link {bad} (actors {sorted(actors)}, links {sorted(robot_links)})")
        else:
            spec = {}
            for n, e in task_entities(self.cfg.task_json).items():
                parts = [b for b in ([e["body"]] if e.get("body") else []) + list(e.get("bodies") or []) if b in actors]
                if parts:
                    spec[n] = parts
                else:
                    missing.append(n)
        names, parts, robot = list(spec), [list(v) for v in spec.values()], [False] * len(spec)
        claimed = {p for v in spec.values() for p in v}
        names.append("robot")
        parts.append(["panda (every link)"])
        robot.append(True)
        G = len(names)
        id_obj = {}
        for sid, obj in u.segmentation_id_map.items():
            nm = obj.name[:-2] if obj.name.endswith("_0") and obj.name[:-2] in actors else obj.name
            for gi, ps in enumerate(spec.values()):
                if nm in ps:
                    id_obj[int(sid)] = gi
            if nm in robot_links and nm not in claimed:
                id_obj[int(sid)] = G - 1
        self.lut = np.full(max(id_obj, default=0) + max(u.segmentation_id_map, default=0) + 2, -1, np.int16)
        for sid, gi in id_obj.items():
            self.lut[sid] = gi
        # render bodies per object (others: everything else in the scene)
        def bodies_of(entity_objs):
            out = []
            for o in entity_objs:
                ent = getattr(o, "entity", o)
                rb = ent.find_component_by_type(sapien.render.RenderBodyComponent)
                if rb is not None:
                    out.append(rb)
            return out
        every = []
        for ent in u.scene.sub_scenes[0].entities:
            rb = ent.find_component_by_type(sapien.render.RenderBodyComponent)
            if rb is not None:
                every.append(rb)
        own = []
        for gi in range(G):
            if gi < G - 1:
                objs = [o for p in parts[gi] for o in (actors[p]._objs if p in actors else robot_links[p]._objs)]
            else:
                objs = [o for nm, l in robot_links.items() if nm not in claimed for o in l._objs]
            own.append({id(rb) for rb in bodies_of(objs)})
        self.every, self.own = every, own
        self.names, self.parts, self.robot, self.missing = names, parts, robot, missing
        return len(self.states)

    def objects(self):
        return self.names, self.parts, self.robot

    def _write(self, s) -> None:
        torch = self.torch
        d, i = {"actors": {}, "articulations": {}}, 0
        for k, n, w in self.layout:
            d[k][n] = torch.from_numpy(np.asarray(s[i:i + w], np.float32).copy())[None]
            i += w
        if i != len(s):
            raise SystemExit(f"recorded state has {len(s)} numbers, this env's state {i}")
        self.u.set_state_dict(d)

    def _capture(self, cam: str, rgb: bool) -> tuple[np.ndarray, np.ndarray | None]:
        u = self.u
        u.scene.update_render()
        s = u._sensors[cam]
        s.capture()
        o = s.get_obs(rgb=rgb, segmentation=True)
        seg = _np(o["segmentation"])[0, ..., 0].astype(np.int64)
        img = _np(o["rgb"])[0].astype(np.uint8) if rgb else None
        return seg, img

    # ---- rendering
    def render(self, t: int, rgb: bool = False) -> dict:
        self._write(self.states[t])
        G = len(self.names)
        out = {}
        for c in self.cfg.cams:
            seg, img = self._capture(c, rgb)
            labels = self.lut[np.clip(seg, 0, len(self.lut) - 1)]
            alone = np.zeros(G, np.float64)
            vis0 = {id(rb): rb.visibility for rb in self.every}
            try:
                for g in range(G):
                    for rb in self.every:
                        rb.visibility = vis0[id(rb)] if id(rb) in self.own[g] else 0.0
                    sg, _ = self._capture(c, False)
                    alone[g] = float((self.lut[np.clip(sg, 0, len(self.lut) - 1)] == g).sum())
            finally:
                for rb in self.every:
                    rb.visibility = vis0[id(rb)]
            out[c] = {"labels": np.ascontiguousarray(labels.astype(np.int16)), "alone": alone, "rgb": img}
        return out

    def close(self) -> None:
        try:
            self.env.close()
        except Exception:
            pass
