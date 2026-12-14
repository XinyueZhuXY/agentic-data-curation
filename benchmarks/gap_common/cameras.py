"""Read-only camera tools of the GaP connectors: RGB, metric depth, intrinsics and the pose of any camera of the scene,
rendered from the simulator's current state. Images have row 0 at the top, poses are camera-to-world with OpenCV axes
(x right, y down, z forward), and the intrinsics follow from the camera's vertical field of view."""
from __future__ import annotations

import mujoco
import numpy as np

from benchmarks.gap_common.geometry import pose, to_se3
from benchmarks.gap_common.sim_state import handles

SIZE = 512


class Cameras:
    """The camera tools of one connector. Renderers are made on first use, one per image size."""

    def __init__(self, env):
        self.env = env
        self._model, self._renderers = None, {}

    def tools(self) -> dict:
        """name -> (function, summary)"""
        return {
            "robot.list_cameras": (
                self.list_cameras, "The scene's cameras (name, vertical field of view, camera-to-world pose, OpenCV axes)."),
            "robot.get_camera_pose": (
                self.camera_pose, "One camera's world pose by name (camera-to-world, OpenCV axes)."),
            "robot.get_camera_frame": (
                self.frame, "One camera's current RGB (uint8 HxWx3), metric depth (float32 HxW, m), intrinsics K and "
                            "pose; segmentation=True adds per-pixel body ids and their names."),
        }

    def close(self):
        for r in self._renderers.values():
            r.close()
        self._model, self._renderers = None, {}

    def _names(self):
        m, _ = handles(self.env)
        return [m.camera(i).name for i in range(m.ncam)]

    def _id(self, name):
        names = self._names()
        if name not in names:
            from gap_core.errors import ToolError
            raise ToolError("robot.get_camera_frame", f"camera {name!r} not found (cameras: {names})")
        return names.index(name)

    def _renderer(self, m, w, h):
        if m is not self._model:   # a reset can rebuild the model
            self.close()
            self._model = m
        if (w, h) not in self._renderers:
            self._renderers[w, h] = mujoco.Renderer(m, height=h, width=w)
        return self._renderers[w, h]

    def _pose(self, cid) -> dict:
        _, d = handles(self.env)
        return to_se3(pose(d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3) @ np.diag([1.0, -1.0, -1.0])))

    def list_cameras(self) -> dict:
        m, _ = handles(self.env)
        return {"cameras": [{"name": n, "fovy_deg": float(m.cam_fovy[i]), "pose": self._pose(i)}
                            for i, n in enumerate(self._names())],
                "default_size": [SIZE, SIZE],
                "max_size": [int(m.vis.global_.offwidth), int(m.vis.global_.offheight)]}

    def camera_pose(self, camera_name: str) -> dict:
        return {"pose": self._pose(self._id(camera_name))}

    def frame(self, camera_name: str, width: int = SIZE, height: int = SIZE, depth: bool = True,
              segmentation: bool = False) -> dict:
        m, d = handles(self.env)
        cid = self._id(camera_name)
        w, h = min(int(width), int(m.vis.global_.offwidth)), min(int(height), int(m.vis.global_.offheight))
        r = self._renderer(m, w, h)

        def render():
            r.update_scene(d, camera=cid)
            return np.array(r.render())

        out = {"name": camera_name, "rgb": render()}
        if depth:
            r.enable_depth_rendering()
            out["depth"] = render().astype(np.float32)
            r.disable_depth_rendering()
        f = 0.5 * h / np.tan(np.radians(float(m.cam_fovy[cid])) / 2)
        out["intrinsics"] = np.array([[f, 0.0, (w - 1) / 2.0], [0.0, f, (h - 1) / 2.0], [0.0, 0.0, 1.0]])
        out["pose"] = self._pose(cid)
        if segmentation:
            r.enable_segmentation_rendering()
            seg = render()
            r.disable_segmentation_rendering()
            geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            ids = np.full(seg.shape[:2], -1, np.int32)
            ids[geom] = m.geom_bodyid[seg[..., 0][geom]]
            out["segmentation"] = ids
            out["segmentation_bodies"] = {int(b): m.body(int(b)).name for b in np.unique(ids) if b >= 0}
        return out

    def frames(self, cameras, width: int = SIZE, height: int = SIZE) -> list:
        """One frame per camera: "all" or a list of names."""
        return [self.frame(c, width, height) for c in (self._names() if cameras == "all" else cameras)]
