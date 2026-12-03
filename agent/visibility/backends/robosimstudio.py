"""RoboSimStudio backend: the twins' own native MuJoCo models (Insert Plate, Tape in Drawer), rendered as the twin's
native renderer renders the policy cameras.

Scene: every episode runs the native MjModel that the twin's `core.randomize.materialize(seed)` builds for its scene seed
(benchmarks/robosimstudio/twin_tasks/<twin>/core/randomize.py, under the twin's own per-seed lock, as its sampler
does): the scene's drawn shapes, sizes, poses and the calibrated cameras with the seed's camera jitter. The recorded
data hold no MuJoCo state; each frame is written from
  obs/state  [left arm joints (6), left gripper opening (0 closed .. 1 open), right arm joints (6), right opening]:
             the policy's sensor reading. The episode's sensor model (benchmarks/robosimstudio/common.py
             student_sensors(seed): per-episode offsets and per-step reading noise) is subtracted to recover the
             simulated joints when the episode carries it (demos: attribute student_sensors; evaluations: eval.json
             sensor_model; --opt sensors=0|1 overrides). Fingers = opening x 0.0475 m (both finger joints).
  states     the task's three object world poses [x y z qx qy qz qw]: free objects (the plate, the tape) are placed at
             their pose, the top drawer's slide at the value that puts it there (its droop hinge at the twin's
             spring reference for that opening, core/native_cpu.py droop_update), static parts stay the model's.
Cameras: zed_left, left_wrist, right_wrist rendered with mujoco.Renderer at the twin's camera sizes (cameras.py SIZES:
640x360, 640x400, 640x480; sites hidden), and the episode's radial lens distortion applied to the label images with
the remap maps of the twin's own image-effect function (core/visual_dr.py augment). Pixel counts are converted to the
policy image size by area (the policy frames are cv2.INTER_AREA resizes of these renders). The recorded frames of a
demonstration carry the sensor model's frame lag and hold, so an overlay may show the scene a few steps earlier.

Objects (common.TASKS objects): Insert Plate: plate (insert_plate), holder (insert_holder), boxes (insert_boxes,
insert_boxes_top); Tape in Drawer: tape (tape_tape_roll), top_drawer (drawer_top_drawer and its droop and inner
bodies), drawer_box (drawer_housing, drawer_bottom_drawer); each with its child bodies; then left_arm / right_arm
(every body named left_* / right_*, grippers and wrist cameras' mounts included). --objects NAME=BODY+BODY replaces
the task objects.
"""
from __future__ import annotations

import ast
import fcntl
import importlib
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

from .base import Backend, parse_objects
from .mujoco_scene import FAR, _frustum, seg_ids

FINGER_OPEN = 0.0475
ARMS = ("left", "right")
TASK_OF = {"robosimstudio_insert_plate_act": "insert_plate", "robosimstudio_tape_in_drawer_act": "tape_in_drawer"}
OBJECTS = {
    "insert_plate": {"plate": ["insert_plate"], "holder": ["insert_holder"], "boxes": ["insert_boxes", "insert_boxes_top"]},
    "tape_in_drawer": {"tape": ["tape_tape_roll"],
                       "top_drawer": ["drawer_top_drawer", "drawer_top_drawer_droop", "drawer_top_drawer_inner"],
                       "drawer_box": ["drawer_housing", "drawer_bottom_drawer"]},
}


class _RemapRecorder:
    """Stands in for the twin module's cv2 while its image-effect function runs once: records cv2.remap maps."""

    def __init__(self, cv2):
        self._cv2, self.maps = cv2, []

    def remap(self, src, map1, map2, *a, **k):
        self.maps.append((np.asarray(map1).copy(), np.asarray(map2).copy()))
        return src

    def __getattr__(self, name):
        return getattr(self._cv2, name)


def free_qpos(d, m, joint: str, pos, quat_xyzw) -> None:
    a = int(m.jnt_qposadr[m.joint(joint).id])
    q = np.asarray(quat_xyzw, dtype=np.float64)
    n = np.linalg.norm(q)
    d.qpos[a:a + 3] = pos
    d.qpos[a + 3:a + 7] = np.array([q[3], q[0], q[1], q[2]]) / (n if n > 0 else 1.0)


class RoboSimStudioBackend(Backend):
    name = "robosimstudio"
    CACHE = 4

    def __init__(self, cfg):
        super().__init__(cfg)
        os.environ.setdefault("MUJOCO_GL", "egl")
        code = Path(cfg.code)
        if str(code) not in sys.path:
            sys.path.insert(0, str(code))
        task = cfg.opts.get("task") or TASK_OF.get(cfg.setting)
        if not task:
            raise SystemExit(f"robosimstudio backend: no task for setting {cfg.setting} (--opt task=insert_plate|tape_in_drawer)")
        from benchmarks.robosimstudio import common as C
        self.C = C
        C.select(task)
        self.task = task
        self.twin = C.RSS_TASK.split("/")[0]                 # e.g. insert_plate_real
        root = str(C.TASK_ROOT)
        if root not in sys.path:
            sys.path.insert(0, root)
        self.randomize = importlib.import_module(f"{self.twin}.core.randomize")
        self.visual_dr = importlib.import_module("tape_v3_real.core.visual_dr")
        cams_py = Path(root) / "tape_v3_real" / "cameras.py"   # the shared cell's camera sizes {cam: (W, H)}
        m = re.search(r"^SIZES\s*=\s*(\{.*?\})\s*$", cams_py.read_text(), re.M)
        self.sizes = {k: (int(v[0]), int(v[1])) for k, v in ast.literal_eval(m.group(1)).items()}
        unknown = [c for c in cfg.cams if c not in self.sizes]
        if unknown:
            raise SystemExit(f"cameras {unknown}: the policy cameras are {list(self.sizes)}")
        self.sensors_opt = cfg.opts.get("sensors", "auto")
        self._models: dict[int, tuple] = {}
        self.model = None
        self.rend = {}

    # ---- scenes
    def _materialize(self, seed: int):
        locks = Path(self.randomize.__file__).resolve().parent / "run" / "dr_locks"   # the twin's own per-seed lock
        locks.mkdir(parents=True, exist_ok=True)
        with (locks / f"{seed}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return self.randomize.materialize(seed, profile="realistic")

    def _sensors_on(self, ep: dict, group) -> bool:
        if self.sensors_opt in ("0", "1"):
            return self.sensors_opt == "1"
        if ep["kind"] == "eval":
            ej = next((p / "eval.json" for p in Path(ep["file"]).parents[:2] if (p / "eval.json").exists()), None)
            if ej is None:   # a results folder of the benchmark's eval.py: <out stem>.json next to <out stem>_runs/
                d = Path(ep["file"]).parents[1]
                cand = d.parent / (d.name.removesuffix("_runs") + ".json")
                ej = cand if cand.exists() else None
            if ej is not None:
                return str(json.loads(ej.read_text()).get("sensor_model", "off")) != "off"
            return self.C.sensors_on()
        return str(group.attrs.get("student_sensors", "off")) != "off"

    def open(self, ep: dict) -> int:
        import h5py
        import mujoco
        seed = int(ep["seed"])
        with h5py.File(ep["file"], "r") as h:
            g = h[ep["group"]]
            s = np.asarray(g["obs/state"], np.float64)
            objs = np.asarray(g["states"], np.float64)
            denoise = self._sensors_on(ep, g)
        if denoise:   # the policy's reading = simulated joints + the episode's offsets and per-step noise
            err = np.asarray(self.C.student_sensors(seed).state_track(np.zeros_like(s)), np.float64)
            s = s - err
            s[:, [6, 13]] = np.clip(s[:, [6, 13]], 0.0, 1.0)
        self.state14, self.objs, self.denoised = s, objs, denoise
        if seed not in self._models:
            xml, draws = self._materialize(seed)
            if len(self._models) >= self.CACHE:
                self._models.pop(next(iter(self._models)))
            self._models[seed] = (mujoco.MjModel.from_xml_path(str(xml)), draws)
        m, self.draws = self._models[seed]
        if m is not self.model:
            self._model_changed(m)
        self.maps = {c: self._lens(c) for c in self.cfg.cams}
        return min(len(s), len(objs))

    def _lens(self, cam):
        """(map_x, map_y) of the episode's radial lens distortion for this camera, or None."""
        import cv2
        w, h = self.sizes[cam]
        mod = self.visual_dr
        rec = _RemapRecorder(cv2)
        old = mod.cv2
        mod.cv2 = rec
        try:
            mod.augment(np.zeros((h, w, 3), np.uint8), self.draws, cam, 0)
        finally:
            mod.cv2 = old
        return rec.maps[0] if rec.maps else None

    def _model_changed(self, m) -> None:
        import mujoco
        for r in self.rend.values():
            r.close()
        self.model, self.data = m, mujoco.MjData(m)
        m.vis.global_.offwidth = max(m.vis.global_.offwidth, max(w for w, _ in self.sizes.values()))
        m.vis.global_.offheight = max(m.vis.global_.offheight, max(h for _, h in self.sizes.values()))
        self.rend, self.buf = {}, {}
        for c in self.cfg.cams:
            w, h = self.sizes[c]
            self.rend[c] = mujoco.Renderer(m, h, w)
            self.buf[c] = np.empty((h, w, 3), np.uint8)
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0
        jq = lambda n: int(m.jnt_qposadr[m.joint(n).id])
        self.arm_q = {s: [jq(f"{s}_joint{i}") for i in range(1, 7)] for s in ARMS}
        self.finger_q = {s: [jq(f"{s}_joint7"), jq(f"{s}_joint8")] for s in ARMS}
        self.base_qpos = m.qpos0.copy()
        self.drawer = None
        if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "drawer_top_drawer_slide") >= 0:
            d = self.data
            j = m.joint("drawer_top_drawer_slide").id
            d.qpos[:] = self.base_qpos
            d.qpos[jq("drawer_top_drawer_slide")] = 0.0
            mujoco.mj_forward(m, d)
            pitch = jq("drawer_top_drawer_pitch") if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "drawer_top_drawer_pitch") >= 0 else None
            bx = self.draws["groups"]["box"]
            self.drawer = {"slide": jq("drawer_top_drawer_slide"), "range": m.jnt_range[j].copy(),
                           "p0": d.xpos[m.body("drawer_top_drawer").id].copy(), "axis": d.xaxis[j].copy(), "pitch": pitch,
                           "opening": float(bx["opening"]), "droop": float(bx.get("droop_mm", 0.0)) / 1000,
                           "L": .238 * bx["length"] / .25 * bx.get("drawer_depth_scale", 1.0)}
        self._groups()

    def _groups(self) -> None:
        import mujoco
        m = self.model
        bname = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(m.nbody)]
        spec = parse_objects(self.cfg.objects) or {n: list(b) for n, b in OBJECTS[self.task].items()}
        for n, bodies in spec.items():
            bad = [b for b in bodies if b not in bname]
            if bad:
                raise SystemExit(f"object {n}: no body {bad} in this episode's model")
        arm = lambda i: bname[i].startswith(("left_", "right_"))
        claimed = {b for v in spec.values() for b in v}
        groups = {n: set(m.body(b).id for b in bodies) for n, bodies in spec.items()}
        for n, ids in groups.items():   # child bodies belong to the object unless another object or an arm owns them
            for i in range(1, m.nbody):
                if bname[i] in claimed or arm(i):
                    continue
                p = i
                while p and p not in ids:
                    p = int(m.body_parentid[p])
                if p in ids:
                    ids.add(i)
        for side in ARMS:
            groups[f"{side}_arm"] = {i for i in range(m.nbody) if bname[i].startswith(side + "_")}
        body_obj = np.full(m.nbody, -1, np.int32)
        for gi, ids in enumerate(groups.values()):
            body_obj[sorted(ids)] = gi
        self.names = list(groups)
        self.parts = [sorted(bname[i] for i in ids) if not n.endswith("_arm") else [f"{n.split('_')[0]}_*"]
                      for n, ids in groups.items()]
        self.robot = [n.endswith("_arm") for n in groups]
        self.missing = []
        self.geom_obj = np.append(body_obj[m.geom_bodyid], -1).astype(np.int32)

    def objects(self):
        return self.names, self.parts, self.robot

    # ---- state
    def _set_state(self, t: int) -> None:
        import mujoco
        m, d = self.model, self.data
        s, o = self.state14[t], self.objs[t]
        d.qpos[:] = self.base_qpos
        for k, side in enumerate(ARMS):
            d.qpos[self.arm_q[side]] = s[7 * k:7 * k + 6]
            d.qpos[self.finger_q[side]] = float(np.clip(s[7 * k + 6], 0.0, 1.0)) * FINGER_OPEN
        for i, name in enumerate(self.C.OBJECTS):
            p = o[7 * i:7 * i + 7]
            if name == "plate":
                free_qpos(d, m, "insert_plate_free", p[:3], p[3:7])
            elif name == "tape":
                free_qpos(d, m, "tape_tape_free", p[:3], p[3:7])
            elif name == "top_drawer" and self.drawer:
                dr = self.drawer
                x = float(np.clip(np.dot(p[:3] - dr["p0"], dr["axis"]), *dr["range"]))
                d.qpos[dr["slide"]] = x
                if dr["pitch"] is not None:   # droop: the pitch spring's reference for this opening
                    d.qpos[dr["pitch"]] = -(dr["droop"] * max(dr["opening"] - x, 0.0) / .2) / dr["L"]
        d.qvel[:] = 0.0
        mujoco.mj_forward(m, d)

    def _fovy(self, cid: int) -> tuple[float, float]:
        """(vertical field of view in degrees, aspect) of a camera given by focal length and sensor size."""
        m = self.model
        ss, f = m.cam_sensorsize[cid], m.cam_intrinsic[cid]
        if ss[1] > 0 and f[1] > 0:
            return float(np.degrees(2 * np.arctan(ss[1] / (2 * f[1])))), float(ss[0] / ss[1])
        return float(m.cam_fovy[cid]), None

    # ---- rendering
    def render(self, t: int, rgb: bool = False) -> dict:
        import cv2
        import mujoco
        m, d = self.model, self.data
        self._set_state(t)
        G = len(self.names)
        out = {}
        for c in self.cfg.cams:
            r = self.rend[c]
            w, h = self.sizes[c]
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
            mp = self.maps[c]
            warp = (lambda x: cv2.remap(x, mp[0], mp[1], cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)) if mp else (lambda x: x)
            labels = warp(lut[seg_ids(r, self.buf[c])])
            alone = np.zeros(G, np.float64)
            pos = [scn.geoms[i].pos.copy() for i in range(n)]
            cid = m.camera(c).id
            fovy, aspect = self._fovy(cid)
            look = _frustum(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3), fovy, aspect or w / h)
            for g in range(G):
                own = np.nonzero(gid == g)[0]
                if not len(own) or not any(look(scn.geoms[i].pos, m.geom_rbound[scn.geoms[i].objid]) for i in own):
                    continue
                for i in range(n):
                    if gid[i] != g:
                        scn.geoms[i].pos[:] = FAR
                alone[g] = float(warp((seg_ids(r, self.buf[c]) > 0).view(np.uint8)).sum())
                for i in range(n):
                    scn.geoms[i].pos[:] = pos[i]
            img = warp(r.render().copy()) if rgb else None
            out[c] = {"labels": np.ascontiguousarray(labels), "alone": alone, "rgb": img}
        return out

    def close(self) -> None:
        for r in self.rend.values():
            r.close()
        self.rend = {}
