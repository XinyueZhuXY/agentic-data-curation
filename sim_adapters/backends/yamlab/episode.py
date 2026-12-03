"""One SimScale PutPotOnCooktop episode inside the Isaac Sim process (the GaP backend's child runtime).

The environment is the benchmark's evaluation env (benchmarks/yamlab/yam_env.make_env, num_envs 1): the repo's evaluation
mode (GPU PhysX, is_evaluation_mode=True: pick held 8 steps, then place held 30 steps with both grippers released),
asset pot_033 + cooktop_033, no domain randomization, grasp clamp on, cameras top / left_wrist / right_wrist at
320x240 (RGB + distance-to-image-plane depth). A seed is a scene seed (yam_env.scene_draws): the task's own
pose distribution, the same as the table test. A frame is one env.step with the absolute 14-D action [left arm 6, left
finger, right arm 6, right finger] (fingers -0.0475 open .. 0 closed) at 30 Hz, exactly the policy's action. The
episode ends when the env terminates (success, an object off the table) or at the horizon (5400 frames).

Recording (`DemoRecorder`): per frame the observation returned by that step with that step's action -- the pairing
of SimScale's own LeRobot recorder (the official data) -- RGB of the three cameras and the 14-D state; the terminating
step's observation is already the auto-reset scene and is not recorded (as the official data end before it).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "benchmarks" / "yamlab"))   # yam_env

from . import kin  # noqa: E402

ARMS = ("left", "right")
CAMERAS = ("top", "left_wrist", "right_wrist")
FPS = 30
HORIZON = 5400
OBJECTS = ("pot", "cooktop")


def _python_logging_off_carb() -> None:
    """Python log records off Kit's carb handler (graph-thread log records stay in Python logging)."""
    import logging
    root = logging.getLogger()
    for h in list(root.handlers):
        if type(h).__name__ == "_CarbLogHandler":
            root.removeHandler(h)
    if not root.handlers:
        root.addHandler(logging.StreamHandler(sys.stderr))


class Episode:
    def __init__(self, device: int = 0, max_steps: int | None = None, record_depth: bool = True):
        t0 = time.time()
        import yam_env
        self.yam_env = yam_env
        self.app = yam_env.launch_app(device="cuda:0")
        _python_logging_off_carb()
        self.env = yam_env.make_env(num_envs=1, device="cuda:0", extra_modalities=("depth",) if record_depth else ())
        import torch
        self.torch = torch
        self.max_steps = max_steps
        self.frame_observers: list[Callable[[Any, Any], None]] = []
        self.frames = 0
        self.success_frame: int | None = None
        self.terminated = False
        self._success = False
        self.layout_seed: int | None = None
        self.obs = None
        self.last_action = None
        self.bases = {}
        for a in ARMS:
            art = self.env.scene[f"{a}_arm"]
            names = list(art.body_names)
            i = names.index("arm")
            p = art.data.body_pos_w[0, i].cpu().numpy() - self.env.scene.env_origins[0].cpu().numpy()
            self.bases[a] = kin.tf(p, art.data.body_quat_w[0, i].cpu().numpy())
        self.build_seconds = time.time() - t0

    # ------------------------------------------------------------------ handles
    def art(self, arm: str):
        return self.env.scene[f"{arm}_arm"]

    @property
    def horizon(self) -> int:
        return min(HORIZON, int(self.max_steps)) if self.max_steps else HORIZON

    # ------------------------------------------------------------------ episodes
    def reset(self, seed: int) -> None:
        self.yam_env.set_scenes(self.env, [int(seed)])
        self.obs, _ = self.env.reset()
        self.layout_seed = int(seed)
        self.frames = 0
        self.success_frame = None
        self.terminated = False
        self._success = False
        self.start_joints = {a: self.joints(a) for a in ARMS}
        self.finger_cmd = {a: float(self.finger(a)) for a in ARMS}
        self.last_action = self.hold_action()
        for fn in list(self.frame_observers):
            fn(self, None)

    @property
    def done(self) -> bool:
        return self.terminated or self.frames >= self.horizon

    @property
    def exhausted(self) -> bool:
        return self.done

    def success(self) -> bool:
        return bool(self._success)

    def joints(self, arm: str) -> np.ndarray:
        return self.art(arm).data.joint_pos[0, :6].cpu().numpy().astype(float)

    def finger(self, arm: str) -> float:
        return float(self.art(arm).data.joint_pos[0, 6].cpu())

    def step(self, action14) -> bool:
        """One frame: the absolute 14-D joint/finger target, through env.step (the policy's action space)."""
        if self.done:
            return False
        a = np.asarray(action14, dtype=np.float64).reshape(14).copy()
        a[6] = float(np.clip(a[6], kin.FINGER_OPEN, kin.FINGER_CLOSED))
        a[13] = float(np.clip(a[13], kin.FINGER_OPEN, kin.FINGER_CLOSED))
        self.finger_cmd = {"left": float(a[6]), "right": float(a[13])}
        t = self.torch
        stage = self.stage_flags()
        obs, _, term, trunc, info = self.env.step(t.as_tensor(a[None], dtype=t.float32, device=self.env.device))
        self.frames += 1
        ended = bool(term[0]) or bool(trunc[0])
        if ended:
            self.terminated = True
            self._success = bool(info["success"][0])
            self._final_stage = stage
            if self._success and self.success_frame is None:
                self.success_frame = self.frames
        else:
            self.obs = obs
        self.last_action = a
        self.last_obs_valid = not ended
        for fn in list(self.frame_observers):
            fn(self, a)
        return True

    def hold_action(self) -> np.ndarray:
        return np.r_[self.joints("left"), [self.finger_cmd["left"]], self.joints("right"), [self.finger_cmd["right"]]]

    # ------------------------------------------------------------------ observations
    def observe(self) -> dict[str, Any]:
        """The current frame's cameras (RGB uint8 HxWx3, depth float32 metres to the image plane, intrinsics, camera-to-
        world pose in OpenCV axes) from the env's own observation of the last step (no extra render)."""
        p = self.obs["policy"]
        out = {}
        origin = self.env.scene.env_origins[0].cpu().numpy()
        for cam in CAMERAS:
            sensor = self.env.scene[f"{cam}_camera"]
            rgb = p[f"{cam}_camera_rgb"][0].cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = (rgb * 255).astype(np.uint8) if rgb.max() <= 1.0 else rgb.astype(np.uint8)
            d = p.get(f"{cam}_camera_depth")
            depth = None if d is None else d[0].cpu().numpy().astype(np.float32).reshape(rgb.shape[:2])
            T = kin.tf(sensor.data.pos_w[0].cpu().numpy() - origin, sensor.data.quat_w_ros[0].cpu().numpy())
            out[cam] = {"rgb": rgb[..., :3], "depth": depth,
                        "intrinsics": sensor.data.intrinsic_matrices[0].cpu().numpy().astype(np.float64),
                        "pose_mat": T}
        return out

    def state14(self) -> np.ndarray:
        p = self.obs["policy"]
        f = lambda k: p[k][0].cpu().numpy().reshape(-1)  # noqa: E731
        return np.concatenate([f("left_arm_joint_pos"), f("left_gripper_state"), f("right_arm_joint_pos"),
                               f("right_gripper_state")]).astype(np.float32)

    def ee_T(self, arm: str) -> np.ndarray:
        """link_6 pose (4x4, world) from the simulator."""
        art = self.art(arm)
        i = list(art.body_names).index("link_6")
        origin = self.env.scene.env_origins[0].cpu().numpy()
        return kin.tf(art.data.body_pos_w[0, i].cpu().numpy() - origin, art.data.body_quat_w[0, i].cpu().numpy())

    def object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        o = self.env.scene[name]
        origin = self.env.scene.env_origins[0].cpu().numpy()
        return (o.data.root_pos_w[0].cpu().numpy() - origin).astype(float), o.data.root_quat_w[0].cpu().numpy().astype(float)

    def stage_flags(self) -> dict[str, Any]:
        e = self.env
        lg, rg = e.robot.is_grasping()
        return {"pick_latched": bool(e.stage1_success[0]), "place_latched": bool(e.stage2_success[0]),
                "pick_steps": int(e._consecutive_pick_steps[0]), "place_steps": int(e._consecutive_ontop_steps[0]),
                "left_grasping": bool(lg[0]), "right_grasping": bool(rg[0])}

    def privileged(self) -> dict[str, Any]:
        """Evaluator-only summary (steps.jsonl / final metrics; never a graph input under the vision profile)."""
        out: dict[str, Any] = {}
        try:
            e = self.env
            for name in OBJECTS:
                p, q = self.object_pose(name)
                up = kin.quat_to_mat(q)[:, 2]
                out[name] = {"pos": p.round(4).tolist(),
                             "yaw_deg": round(float(np.degrees(np.arctan2(2 * (q[0] * q[3] + q[1] * q[2]),
                                                                          1 - 2 * (q[2] ** 2 + q[3] ** 2)))), 1),
                             "tilt_deg": round(float(np.degrees(np.arccos(np.clip(up[2], -1, 1)))), 1)}
            pot, cook = np.array(out["pot"]["pos"]), np.array(out["cooktop"]["pos"])
            out["pot_lift_m"] = round(float(pot[2] - e.pot_init_z), 4)
            out["pot_minus_cooktop_xy_m"] = (pot[:2] - cook[:2]).round(4).tolist()
            out["ontop_xy_tolerance_m"] = round(float(e.ontop_xy_threshold), 4)
            out["ontop_expected_z_m"] = round(float(e.cooktop_init_z + e.cooktop_height / 2 + e.pot_height / 2), 4)
            if not self.terminated:
                out.update(self.stage_flags())
            for a in ARMS:
                out[f"{a}_finger"] = round(self.finger(a), 4)
        except Exception as exc:  # noqa: BLE001
            out["error"] = f"{type(exc).__name__}: {exc}"
        out["success_flag"] = self.success()
        out["frames"] = int(self.frames)
        return out


class DemoRecorder:
    """Record one episode in the official pairing (obs after step t, action t) to an .npz; kept only on success."""

    def __init__(self, ep: Episode, path: Path):
        self.ep, self.path = ep, Path(path)
        self.actions: list[np.ndarray] = []
        self.states: list[np.ndarray] = []
        self.images: dict[str, list[np.ndarray]] = {c: [] for c in CAMERAS}
        ep.frame_observers.append(self)

    def __call__(self, ep: Episode, action: Any) -> None:
        if action is None or not ep.last_obs_valid:
            return
        self.actions.append(np.asarray(action, np.float32))
        self.states.append(ep.state14())
        p = ep.obs["policy"]
        for c in CAMERAS:
            img = p[f"{c}_camera_rgb"][0].cpu().numpy()
            if img.dtype != np.uint8:
                img = (img * 255).astype(np.uint8) if img.max() <= 1.0 else img.astype(np.uint8)
            self.images[c].append(img[..., :3])

    def close(self, keep: bool) -> str | None:
        if self in self.ep.frame_observers:
            self.ep.frame_observers.remove(self)
        if not keep or not self.actions:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp.npz")
        np.savez(tmp, actions=np.stack(self.actions), state=np.stack(self.states),
                 top_rgb=np.stack(self.images["top"]), left_rgb=np.stack(self.images["left_wrist"]),
                 right_rgb=np.stack(self.images["right_wrist"]), seed=np.array(self.ep.layout_seed),
                 success_frame=np.array(self.ep.success_frame or -1))
        tmp.replace(self.path)
        return str(self.path)
