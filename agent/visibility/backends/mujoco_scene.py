"""MuJoCo backends: the episodes' own MuJoCo models, rebuilt and set exactly as the failure analysis does it (its
Scene of the setting: agent/failure_analysis/tasks/<setting>/scene.py), rendered with MuJoCo's segmentation.

robosuite family (robomimic Square, MimicGen Coffee / Kitchen / Three Piece Assembly, LIBERO-Long): every recorded
episode carries its model (`model_file`) and states [time, qpos, qvel]; the policy cameras (agentview,
robot0_eye_in_hand) are rendered as robosuite renders them for the policy (collision geoms hidden: geomgroup 0 off),
at the policy image size, upright as robomimic hands them to the policy and as the training images are rendered
(--opt flip=1: upside down, OpenGL's orientation, as LIBERO's recorded frames are stored). ALOHA: the gym-aloha asset model named by `model_file`,
states [time, qpos, qvel], camera `top` at 640x480, upright (dm_control's render).

Objects: task.json entities by `body` / `bodies` (with their child bodies that no other object or the robot
claims), `geom_prefix` (geoms by name prefix) and `geom` (one geom: taken out of any body-level object); the robot is
every geom of Scene.robot_parts(), one object per arm (by kinematic root: `robot`, or `left_arm` / `right_arm`).
--objects NAME=PART+PART: a part is a body name (with its child bodies) or, when no body has that name, a geom name.

`alone`: the object's own geoms rendered with every other geom moved out of view in the same scene; skipped (0)
when none of its geoms' bounding spheres can reach the camera's view.
"""
from __future__ import annotations

import os

import numpy as np

from .base import Backend, load_scene_class, parse_objects, task_entities, write_sources

FAR = np.array([1e6, 1e6, 1e6])


def _frustum(pos, xmat, fovy_deg: float, aspect: float):
    """Can a sphere (center, radius) reach this camera's image (a MuJoCo camera looks along its -z axis)?
    Half-angle = the image diagonal's plus 10 degrees of margin."""
    tv = np.tan(np.radians(fovy_deg) / 2)
    half = min(np.arctan(tv * np.sqrt(1 + aspect * aspect)) + np.radians(10), np.radians(89))
    t, cos_h = np.tan(half), np.cos(half)

    def look(center, radius) -> bool:
        p = xmat.T @ (np.asarray(center) - pos)
        z = -p[2]
        if z < -radius:
            return False
        return float(np.hypot(p[0], p[1])) <= max(z, 0.0) * t + radius / cos_h
    return look


def seg_ids(r, buf: np.ndarray) -> np.ndarray:
    """Segmentation render of the renderer's current scene: per pixel the scene geom's segid + 1 (0 = background),
    row 0 at the top."""
    import mujoco
    flags = r.scene.flags.copy()
    r.scene.flags[mujoco.mjtRndFlag.mjRND_SEGMENT] = True
    r.scene.flags[mujoco.mjtRndFlag.mjRND_IDCOLOR] = True
    if r._gl_context:
        r._gl_context.make_current()
    mujoco.mjr_render(r._rect, r.scene, r._mjr_context)
    mujoco.mjr_readPixels(buf, None, r._rect, r._mjr_context)
    np.copyto(r.scene.flags, flags)
    ids = buf[:, :, 0].astype(np.int32) | (buf[:, :, 1].astype(np.int32) << 8) | (buf[:, :, 2].astype(np.int32) << 16)
    ids[ids > r.scene.ngeom] = 0          # what mujoco.Renderer does: anything else (e.g. the skybox) is background
    return np.ascontiguousarray(ids[::-1])


class MujocoSceneBackend(Backend):
    name = "mujoco"
    FLIP = False                 # labels flipped upside down (robosuite's image orientation)
    HIDE_GROUP0 = False          # collision geoms (geom group 0) hidden, as the policy's renderer does

    def __init__(self, cfg):
        super().__init__(cfg)
        os.environ.setdefault("MUJOCO_GL", "egl")
        self.flip = bool(int(cfg.opts.get("flip", self.FLIP)))
        self.hide0 = bool(int(cfg.opts.get("hide_group0", self.HIDE_GROUP0)))
        run_dir = write_sources(cfg.work, cfg.sources)
        self.scene = load_scene_class(cfg.code, cfg.setting)(run_dir)
        self.scene.textures = True
        self.model = None
        self.rend = {}

    # ---- episodes
    def open(self, ep: dict) -> int:
        import h5py
        self.scene.open("policy" if ep["kind"] == "eval" else "demo", int(ep["seed"]))
        with h5py.File(ep["file"], "r") as h:
            self.states = np.asarray(h[ep["group"]]["states"], np.float64)
        if self.scene.model is not self.model:
            self._model_changed()
        return len(self.states)

    def _model_changed(self) -> None:
        import mujoco
        for r in self.rend.values():
            r.close()
        self.model, self.data = self.scene.model, self.scene.data
        m = self.model
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, max(w for _, w in self.cfg.cams.values()))
        m.vis.global_.offheight = max(m.vis.global_.offheight, max(h for h, _ in self.cfg.cams.values()))
        self.rend, self.buf = {}, {}
        for c, (h, w) in self.cfg.cams.items():
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, c) < 0:
                raise SystemExit(f"camera {c} is not in this episode's model")
            self.rend[c] = mujoco.Renderer(m, h, w)
            self.buf[c] = np.empty((h, w, 3), np.uint8)
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0
        if self.hide0:
            self.opt.geomgroup[0] = 0
        self._groups()

    def _groups(self) -> None:
        import mujoco
        m = self.model
        bname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(m.nbody)]
        gname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(m.ngeom)]
        robot_geoms = self.scene.robot_parts()
        robot_bodies = {int(m.geom_bodyid[g]) for g in robot_geoms}
        geom_obj = np.full(m.ngeom, -1, np.int32)
        names, parts, robot = [], [], []
        explicit = parse_objects(self.cfg.objects)
        missing = []
        if explicit:
            spec = {}
            for n, ps in explicit.items():
                bad = [p for p in ps if p not in bname and p not in gname]
                if bad:
                    raise SystemExit(f"--objects {n}: no body or geom {bad} in this episode's model")
                spec[n] = {"bodies": [p for p in ps if p in bname], "geoms": [p for p in ps if p not in bname],
                           "label": [f"geom {p}" for p in ps if p not in bname]}
        else:
            spec = {}
            for n, e in task_entities(self.cfg.task_json).items():
                bodies = [b for b in ([e["body"]] if e.get("body") else []) + list(e.get("bodies") or []) if b in bname]
                geoms = [e["geom"]] if e.get("geom") in gname else []
                prefix = e.get("geom_prefix") or ""
                if prefix:
                    geoms += [g for g in gname if g and g.startswith(prefix)]
                if e.get("body") and not e.get("geom") and not bodies:
                    missing.append(n)
                    continue
                if not bodies and not geoms:
                    missing.append(n)
                    continue
                # an entity named by its geom alone (e.g. ALOHA's pin) takes that geom out of its body's object
                spec[n] = {"bodies": bodies if not (e.get("geom") and not e.get("body")) else [], "geoms": geoms,
                           "label": ([f"geom {e['geom']}"] if e.get("geom") in gname else [])
                           + ([f"geoms {prefix}*"] if prefix else [])}
        claimed = {b for s in spec.values() for b in s["bodies"]}
        for n, s in spec.items():
            gi = len(names)
            ids = {m.body(b).id for b in s["bodies"]}
            members = set(ids)
            for i in range(1, m.nbody):   # child bodies belong to the object unless another object or the robot owns them
                if bname[i] in claimed or i in robot_bodies:
                    continue
                p = i
                while p and p not in ids:
                    p = int(m.body_parentid[p])
                if p in ids:
                    members.add(i)
            for g in range(m.ngeom):
                if int(m.geom_bodyid[g]) in members and g not in robot_geoms:
                    geom_obj[g] = gi
            names.append(n)
            parts.append(sorted(bname[b] for b in members) + s["label"])
            robot.append(False)
        for n, s in spec.items():   # geom-level parts win over body-level ones
            gi = names.index(n)
            for g in s["geoms"]:
                geom_obj[m.geom(g).id] = gi
        roots: dict[int, list[int]] = {}
        for g in robot_geoms:
            roots.setdefault(int(m.body_rootid[m.geom_bodyid[g]]), []).append(g)
        for r, gs in sorted(roots.items()):
            rn = bname[r].lower()
            label = ("robot" if len(roots) == 1 else "left_arm" if "left" in rn else "right_arm" if "right" in rn
                     else bname[r])
            gi = len(names)
            geom_obj[gs] = gi
            names.append(label)
            parts.append([f"{bname[r]} and its child bodies"])
            robot.append(True)
        self.names, self.parts, self.robot, self.missing = names, parts, robot, missing
        self.geom_obj = np.append(geom_obj, -1).astype(np.int32)   # index -1 -> -1

    def objects(self):
        return self.names, self.parts, self.robot

    # ---- rendering
    def render(self, t: int, rgb: bool = False) -> dict:
        import mujoco
        m, d = self.model, self.data
        self.scene.set_state(self.states[t])
        G = len(self.names)
        out = {}
        for c, (h, w) in self.cfg.cams.items():
            r = self.rend[c]
            r.update_scene(d, camera=c, scene_option=self.opt)
            scn = r.scene
            n = scn.ngeom
            gid = np.full(n, -1, np.int32)
            lut = np.full(n + 1, -1, np.int16)
            for i in range(n):
                gg = scn.geoms[i]
                if gg.objtype == mujoco.mjtObj.mjOBJ_GEOM and gg.objid >= 0:
                    gid[i] = self.geom_obj[gg.objid]
                    if gg.segid >= 0:
                        lut[gg.segid + 1] = gid[i]
            labels = lut[seg_ids(r, self.buf[c])]
            alone = np.zeros(G, np.float64)
            pos = [scn.geoms[i].pos.copy() for i in range(n)]
            cid = m.camera(c).id
            look = _frustum(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3), float(m.cam_fovy[cid]), w / h)
            for g in range(G):
                own = np.nonzero(gid == g)[0]
                if not len(own) or not any(look(scn.geoms[i].pos, m.geom_rbound[scn.geoms[i].objid]) for i in own):
                    continue
                for i in range(n):
                    if gid[i] != g:
                        scn.geoms[i].pos[:] = FAR
                alone[g] = float((seg_ids(r, self.buf[c]) > 0).sum())
                for i in range(n):
                    scn.geoms[i].pos[:] = pos[i]
            img = None
            if rgb:
                img = r.render().copy()
            if self.flip:
                labels = labels[::-1]
                img = img[::-1] if img is not None else None
            out[c] = {"labels": np.ascontiguousarray(labels), "alone": alone,
                      "rgb": None if img is None else np.ascontiguousarray(img)}
        return out

    def close(self) -> None:
        for r in self.rend.values():
            r.close()
        self.rend = {}


class RobosuiteBackend(MujocoSceneBackend):
    name = "robosuite"
    HIDE_GROUP0 = True


class AlohaBackend(MujocoSceneBackend):
    name = "aloha"
