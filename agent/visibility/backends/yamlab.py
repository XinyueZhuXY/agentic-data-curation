"""SimScale backend (Isaac Sim / Isaac Lab, bimanual YAM, PutPotOnCooktop): the benchmark's own evaluation env
(benchmarks/yamlab/yam_env.make_env, num_envs 1: the scene, the calibrated top / left_wrist / right_wrist cameras at
320x240), rendered with Isaac's instance-id segmentation.

Recorded states (collect.py demos, code checks, eval.py records): [pot pose, cooktop pose (7 each: position in the env
frame + quaternion w x y z), left arm 6 joints + 2 finger joints, right arm 6 + 2] after each control step, the same
moment as the policy's frame of that step. Each state is written into the env without stepping physics (root poses
of pot and cooktop, joint positions of both arms, zero velocities), the articulations' link poses and Fabric are
updated (SimulationContext.forward) and the cameras re-rendered and force-updated, as yam_env.refresh_cameras does
after a reset. Policy cameras: `top`, `left`, `right` (the LeRobot keys) = the env's top_camera, left_wrist_camera,
right_wrist_camera; labels are in the policy frame's orientation (row 0 at the top), at the render size.

Objects: pot (/World/envs/env_0/pot), cooktop (/World/envs/env_0/cooktop), left_arm and right_arm (the LeftArm /
RightArm articulations, grippers included); everything else (workstation table and walls, ground) occludes but is not
measured. --objects NAME=PRIM+PRIM: prims under /World/envs/env_0 (e.g. pot=pot). `alone`: the object rendered with
every other measured object, the workstation and the ground made invisible (USD visibility), in the same state.

Needs SimScale's Isaac Sim interpreter, an RTX GPU, YAMLAB_DATA (the PutPotOnCooktop folder holding objects/Pot/pot_033
and objects/Cooktop/cooktop_033) and OMNI_KIT_ACCEPT_EULA=YES. One Isaac process per worker (run with --workers 1).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from .base import Backend, parse_objects

CAMS = {"top": "top", "left": "left_wrist", "right": "right_wrist"}   # policy camera key -> env camera
ENV = "/World/envs/env_0"
SEG = "instance_id_segmentation_fast"
SETTLE = 2            # renders after a state is written (RTX keeps the previous frame for one update)


def _add_segmentation() -> None:
    """Add instance-id segmentation (raw ids, not colorized) to the cameras of the cfg the env is built from (the
    policy's RGB is unchanged; as yam_env._enable_depth_render adds depth)."""
    import yamlab.envs.tasks.put_pot_on_cooktop_manager as m
    cls = m.PutPotOnCooktopManager
    if getattr(cls.__init__, "_seg_added", False):
        return
    orig = cls.__init__

    def init(self, cfg, *a, **k):
        for cam in CAMS.values():
            c = getattr(cfg.scene, f"{cam}_camera")
            if SEG not in c.data_types:
                c.data_types.append(SEG)
            c.colorize_instance_id_segmentation = False
        orig(self, cfg, *a, **k)
    init._seg_added = True
    cls.__init__ = init


class YamlabBackend(Backend):
    name = "yamlab"

    def __init__(self, cfg):
        super().__init__(cfg)
        os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        here = Path(cfg.code) / "benchmarks" / "yamlab"
        for p in (str(cfg.code), str(here)):
            if p not in sys.path:
                sys.path.insert(0, p)
        unknown = [c for c in cfg.cams if c not in CAMS]
        if unknown:
            raise SystemExit(f"cameras {unknown}: SimScale's policy cameras are {list(CAMS)}")
        import yam_env
        self.yam = yam_env
        self.app = yam_env.launch_app(device="cuda:0")
        _add_segmentation()
        self.env = yam_env.make_env(num_envs=1, device="cuda:0")
        self.env.reset()
        import torch
        self.torch = torch
        from pxr import UsdGeom
        self.UsdGeom = UsdGeom
        self.stage = self.env.scene.stage
        self.origin = self.env.scene.env_origins[0].detach().cpu().numpy().astype(np.float64)
        spec = parse_objects(cfg.objects) or {"pot": ["pot"], "cooktop": ["cooktop"]}
        for n, ps in spec.items():
            for p in ps:
                if not self.stage.GetPrimAtPath(f"{ENV}/{p}").IsValid():
                    raise SystemExit(f"--objects {n}: no prim {ENV}/{p}")
        self.names = list(spec) + ["left_arm", "right_arm"]
        self.parts = [list(v) for v in spec.values()] + [["LeftArm"], ["RightArm"]]
        self.robot = [False] * len(spec) + [True, True]
        self.prims = [[f"{ENV}/{p}" for p in ps] for ps in self.parts]
        # hidden for `alone`: every measured object's prims, the workstation and the ground
        self.scenery = [f"{ENV}/Workstation", "/World/ground"]
        self.n_arm = {a: int(self.env.scene[f"{a}_arm"].data.joint_pos.shape[1]) for a in ("left", "right")}
        self.missing = []

    def objects(self):
        return self.names, self.parts, self.robot

    # ---- episodes
    def open(self, ep: dict) -> int:
        import h5py
        with h5py.File(ep["file"], "r") as h:
            self.states = np.asarray(h[ep["group"]]["states"], np.float64)
        if self.states.ndim != 2 or self.states.shape[1] != 30:
            raise SystemExit(f"{ep['key']}: states {self.states.shape}, expected (T, 30)")
        return len(self.states)

    def _write(self, s: np.ndarray) -> None:
        torch, sc = self.torch, self.env.scene
        dev = self.env.device
        for i, o in enumerate(("pot", "cooktop")):
            p = s[7 * i:7 * i + 7].copy()
            p[:3] += self.origin
            obj = sc[o]
            obj.write_root_pose_to_sim(torch.tensor(p[None], dtype=torch.float32, device=dev))
            obj.write_root_velocity_to_sim(torch.zeros((1, 6), dtype=torch.float32, device=dev))
        for k, a in enumerate(("left", "right")):
            art = sc[f"{a}_arm"]
            q = art.data.joint_pos.clone()
            q[0, :8] = torch.tensor(s[14 + 8 * k:22 + 8 * k], dtype=q.dtype, device=q.device)
            art.write_joint_state_to_sim(q, torch.zeros_like(q))
        sc.write_data_to_sim()
        self.env.sim.forward()
        sc.update(dt=0.0)

    def _render(self) -> dict:
        for _ in range(SETTLE):
            self.env.sim.render()
        out = {}
        for c, cam in CAMS.items():
            if c not in self.cfg.cams:
                continue
            s = self.env.scene[f"{cam}_camera"]
            s.update(dt=0.0, force_recompute=True)
            out[c] = s
        return out

    def _labels(self, sensor) -> np.ndarray:
        """object index per pixel (-1 = anything else), from the instance ids and their prim paths"""
        ids = sensor.data.output[SEG][0].detach().cpu().numpy().reshape(sensor.data.output[SEG].shape[1:3])
        info = sensor.data.info[SEG] if isinstance(sensor.data.info, dict) else sensor.data.info[0][SEG]
        id2path = info.get("idToLabels") or {}
        lut = {}
        for k, path in id2path.items():
            path = path if isinstance(path, str) else str(path)
            for g, prims in enumerate(self.prims):
                if any(path == p or path.startswith(p + "/") for p in prims):
                    lut[int(k)] = g
        lab = np.full(ids.shape, -1, np.int16)
        for k, g in lut.items():
            lab[ids == k] = g
        return lab

    def _set_visible(self, paths, visible: bool) -> None:
        for p in paths:
            prim = self.stage.GetPrimAtPath(p)
            if prim.IsValid():
                im = self.UsdGeom.Imageable(prim)
                im.MakeVisible() if visible else im.MakeInvisible()

    def render(self, t: int, rgb: bool = False) -> dict:
        self._write(self.states[t])
        sensors = self._render()
        out = {}
        for c, s in sensors.items():
            img = None
            if rgb:
                x = s.data.output["rgb"][0].detach().cpu().numpy()
                img = ((x * 255) if x.dtype != np.uint8 and x.max() <= 1.0 else x).astype(np.uint8)[..., :3]
            out[c] = {"labels": self._labels(s), "alone": np.zeros(len(self.names)), "rgb": img}
        everything = [p for ps in self.prims for p in ps] + self.scenery
        for g, own in enumerate(self.prims):
            self._set_visible([p for p in everything if p not in own], False)
            try:
                for c, s in self._render().items():
                    out[c]["alone"][g] = float((self._labels(s) == g).sum())
            finally:
                self._set_visible(everything, True)
        return out

    def close(self) -> None:
        """The Isaac app is closed at interpreter exit: SimulationApp.close() ends the process, and the report is
        written after the backend closes."""
        import atexit
        self.env.close()
        atexit.register(self.app.close)
