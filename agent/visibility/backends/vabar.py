"""VABAR backend (RoboSimStudio / Newton, tool_hanging/scissors_level1, bimanual YAM).

Episodes are rebuilt and set exactly as the failure analysis does it (its Scene,
agent/failure_analysis/tasks/vabar_scissor_hanging_act/scene.py: the single-world `Env(task)` reset to the episode
id, the recorded `states` = joint_q written and Newton's forward kinematics run). The policy's cameras are the env
rig's own CameraSpecs scaled to the policy image size (`CameraSpec.scaled(W, H)`, as benchmarks/vabar/vabar_common.py
PolicyRig builds the policy's frames: eye_in_hand_left / eye_in_hand_right at 320x180, the wrist cameras following
their links). The policy's frames come from VABAR's RTX path tracer, which has no segmentation; segmentation is
rendered by RoboSimStudio's tiled backend (Newton's SensorTiledCamera) through the same CameraSpecs: exact pinhole
intrinsics, the same model shapes, a per-pixel shape index mapped to objects here.

Objects: task.json entities, each = the shapes of the capture manifest's entity of that name (the scissors' body
shapes; the static pegboard and hook shapes), or of the Newton body with that label; the robot = the shapes of the
bodies labelled left_* (left_arm) and right_* (right_arm). --objects NAME=PART+PART: a part is a manifest entity
name or a Newton body label.

`alone`: every other shape is moved 10 km away along its own -z axis (model.shape_transform, restored after; the
shape BVH is refit from it at every render) and the camera rendered again. Cameras keep their poses (bodies do not
move). Needs VABAR's interpreter and a CUDA GPU of compute capability >= 7.5 (or Warp's CUDA 12 build).
"""
from __future__ import annotations

import os

import numpy as np

from .base import Backend, load_scene_class, parse_objects, task_entities, write_sources

SETTING = "vabar_scissor_hanging_act"
AWAY = 1.0e4


def _quat_rotate_xyzw(q, v):
    x, y, z, w = q
    u = np.array([x, y, z])
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


class VabarBackend(Backend):
    name = "vabar"

    def __init__(self, cfg):
        super().__init__(cfg)
        if os.environ.get("FAILURE_ANALYSIS_CUDA") and not os.environ.get("CUDA_VISIBLE_DEVICES"):
            os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["FAILURE_ANALYSIS_CUDA"]
        run_dir = write_sources(cfg.work, cfg.sources)
        self.scene = load_scene_class(cfg.code, cfg.setting or SETTING)(run_dir)
        self.renderer = None

    # ---- episodes
    def open(self, ep: dict) -> int:
        import h5py
        self.scene.open("policy" if ep["kind"] == "eval" else "demo", int(ep["seed"]))
        with h5py.File(ep["file"], "r") as h:
            self.states = np.asarray(h[ep["group"]]["states"], np.float64)
        self.close()        # the reset may rebuild the model and poses the static parts per episode
        self._setup()
        return len(self.states)

    def _setup(self) -> None:
        from robosimstudio.record.capture import capture_manifest
        env = self.scene.env
        m = env.model
        man = capture_manifest(env)
        labels = [str(b).split("/")[-1] for b in m.body_label]
        sb = m.shape_body.numpy()
        ents = man["entities"]

        def shapes_of(part: str) -> list[int] | None:
            if part in ents:
                return [int(s) for s in ents[part].get("shapes", [])]
            if part in labels:
                b = labels.index(part)
                return [s for s in range(len(sb)) if int(sb[s]) == b]
            return None

        explicit = parse_objects(self.cfg.objects)
        names, parts, robot, groups, missing = [], [], [], [], []
        if explicit:
            for n, ps in explicit.items():
                got = [shapes_of(p) for p in ps]
                bad = [p for p, g in zip(ps, got) if g is None]
                if bad:
                    raise SystemExit(f"--objects {n}: no entity or body {bad} in this scene "
                                     f"(entities {sorted(ents)}, bodies {labels})")
                names.append(n); parts.append(ps); robot.append(False)
                groups.append(sorted({s for g in got for s in g}))
        else:
            for n, e in task_entities(self.cfg.task_json).items():
                part = e.get("body") or n
                got = shapes_of(part)
                if got is None:
                    missing.append(n)
                    continue
                names.append(n); parts.append([part]); robot.append(False); groups.append(got)
        claimed = {s for g in groups for s in g}
        for side in ("left", "right"):
            bodies = [b for b, lb in enumerate(labels) if lb.startswith(side + "_")]
            got = [s for s in range(len(sb)) if int(sb[s]) in bodies and s not in claimed]
            names.append(f"{side}_arm"); parts.append([f"{side}_* bodies"]); robot.append(True); groups.append(got)
        self.names, self.parts, self.robot, self.missing = names, parts, robot, missing
        self.shape_obj = np.full(m.shape_count, -1, np.int32)
        for gi, g in enumerate(groups):
            self.shape_obj[g] = gi
        rig = {c.name: c for c in env.cameras}
        bad = [c for c in self.cfg.cams if c not in rig]
        if bad:
            raise SystemExit(f"cameras {bad} are not in the env's rig ({sorted(rig)})")
        specs = [rig[c].scaled(w, h) for c, (h, w) in self.cfg.cams.items()]
        # label = object index + 1 (0 = background or any other shape)
        lut = {int(s): int(g) + 1 for s, g in enumerate(self.shape_obj) if g >= 0}
        self.renderer = env.make_renderer("tiled", cameras=specs, channels=("rgb", "seg"), shape_labels=lut)
        self.base_tf = m.shape_transform.numpy().copy()
        self.away_tf = {}
        for gi in range(len(names)):   # every shape that is not object gi, 10 km away along its own -z axis
            tf = self.base_tf.copy()
            for s in np.nonzero(self.shape_obj != gi)[0]:
                tf[s, :3] = tf[s, :3] + _quat_rotate_xyzw(tf[s, 3:7], np.array([0.0, 0.0, -AWAY]))
            self.away_tf[gi] = tf

    def objects(self):
        return self.names, self.parts, self.robot

    # ---- rendering
    def _frames(self) -> dict:
        fs = self.renderer.render(self.scene.env.state)
        return fs[0] if isinstance(fs, list) else fs

    def render(self, t: int, rgb: bool = False) -> dict:
        import warp as wp
        env = self.scene.env
        m = env.model
        self.scene.set_state(self.states[t])
        G = len(self.names)
        fr = self._frames()
        out = {}
        for c in self.cfg.cams:
            lab = np.asarray(fr[c]["seg"]).astype(np.int16) - 1
            out[c] = {"labels": np.ascontiguousarray(lab.reshape(lab.shape[:2])), "alone": np.zeros(G, np.float64),
                      "rgb": np.ascontiguousarray(np.asarray(fr[c]["rgb"])[..., :3]) if rgb else None}
        try:
            for g in range(G):
                m.shape_transform.assign(wp.array(self.away_tf[g], dtype=m.shape_transform.dtype, device=m.device))
                one = self._frames()
                for c in self.cfg.cams:
                    out[c]["alone"][g] = float((np.asarray(one[c]["seg"]) == g + 1).sum())
        finally:
            m.shape_transform.assign(wp.array(self.base_tf, dtype=m.shape_transform.dtype, device=m.device))
        return out

    def close(self) -> None:
        if self.renderer is not None and hasattr(self.renderer, "close"):
            try:
                self.renderer.close()
            except Exception:
                pass
        self.renderer = None
