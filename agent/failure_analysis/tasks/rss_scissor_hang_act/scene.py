"""RSS scissor-hang twin (ScissorHang_NominalDR, sims/rss_tasks/scissor_hang): see rss_scene.py. Recorded objects:
scissors (the `scissors_B` body, on the free joint `scissors_free`), hook and board (static parts of the seed's model;
their recorded poses are the model's). The scissors' hinge is not recorded: it keeps the episode's drawn value."""
from __future__ import annotations

from .rss_scene import RssScene, free_qpos


class Scene(RssScene):
    TWIN = "sims/rss_tasks/scissor_hang"
    OBJECTS = ("scissors", "hook", "board")

    def _objects(self, draws):
        m, d = self.model, self.data
        d.qpos[m.jnt_qposadr[m.joint("scissors_hinge").id]] = float(draws["groups"]["scissors"]["hinge"])
        super()._objects(draws)

    def place(self, name, pos, quat_xyzw):
        if name == "scissors":
            free_qpos(self.data, self.model, "scissors_free", pos, quat_xyzw)
