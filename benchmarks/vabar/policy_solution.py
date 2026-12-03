"""An image policy (ACT) as a RoboSimStudio solution: ``--solve policy_solution:PolicySolution``.

Configuration by environment (VABAR passes no kwargs to custom solutions):
  POLICY_CKPT              checkpoint (RUN_DIR or checkpoints/last.pt)
  LEROBOT_PYTHON           interpreter with torch + LeRobot 0.4.4 (the policy runs there, policy_server.py);
                           default: this interpreter
  POLICY_DEVICE            default cuda
  STOP_AFTER_SUCCESS_STEPS end the episode once VABAR's goal has held this many consecutive control steps (0: never)
  REQUIRE_RELEASE          1: the goal counts only while no robot body touches the hung object (RELEASE_OBJECT,
                           default scissors_1)

Run with ``--renderer rtx --obs-render on-demand --num-worlds 1``: the policy renders its own cameras
(vabar_common.PolicyRig) on every 6th control step (10 Hz) and interpolates joint targets in between, exactly
the interface the demos were recorded with. The env's own observation cameras are not used.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import uuid
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from robosimstudio_bench.solutions.base import SolutionBase

sys.path.insert(0, str(Path(__file__).resolve().parent))
import vabar_common as C  # noqa: E402

HERE = Path(__file__).resolve().parent


class PolicySolution(SolutionBase):
    def __init__(self, env, **kwargs):
        super().__init__(env, **kwargs)
        ckpt = os.environ["POLICY_CKPT"]
        python = os.environ.get("LEROBOT_PYTHON", sys.executable)
        self.sock = os.path.join(tempfile.gettempdir(), f"vabar_pol_{os.getpid()}_{uuid.uuid4().hex[:6]}.sock")
        log = open(os.path.join(tempfile.gettempdir(), Path(self.sock).stem + ".log"), "w")
        self.proc = subprocess.Popen([python, str(HERE / "policy_server.py"), "--ckpt", ckpt, "--socket", self.sock,
                                      "--device", os.environ.get("POLICY_DEVICE", "cuda")],
                                     stdout=log, stderr=subprocess.STDOUT)
        deadline = time.time() + 600
        while True:
            try:
                self.conn = Client(self.sock, family="AF_UNIX", authkey=b"vabar-policy")
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if self.proc.poll() is not None or time.time() > deadline:
                    raise RuntimeError(f"policy server failed to start (see {log.name})")
                time.sleep(1.0)
        self.conn.send(("info",))
        self.info = self.conn.recv()
        self.cameras = list(self.info["cameras"])
        self.every = C.EVERY
        self.rig = C.PolicyRig()
        self._reset_plan()

    def _reset_plan(self):
        self.plan = []  # actions for the next control steps

    def configure_runtime(self, *, clock="free", obs_render="per-step"):
        if obs_render == "on-demand":  # as SolutionGraph does: the env must not render its own rig every step
            self.env.obs_render_enabled = False

    def reset(self, obs, info):
        self.conn.send(("reset",))
        self.conn.recv()
        self._reset_plan()
        self.rig.reset(self.env)
        self.held = 0
        self.hold_needed = int(os.environ.get("STOP_AFTER_SUCCESS_STEPS", "0") or 0)
        self.require_release = os.environ.get("REQUIRE_RELEASE", "0") == "1"
        self._robot_shapes = self._object_shapes = None
        if self.require_release:   # shape ids of every robot body and of the hung object (scissors_1), from the env's manifest
            from robosimstudio.record.capture import capture_manifest
            man = capture_manifest(self.env)
            obj = os.environ.get("RELEASE_OBJECT", "scissors_1")
            self._robot_shapes = np.asarray(sorted(man["robot_shapes"]), dtype=np.int64)
            self._object_shapes = np.asarray(sorted(man["entities"][obj]["shapes"]), dtype=np.int64)
        self.instruction = str(obs.get("instruction", ""))

    def _robot_touches_object(self) -> bool:
        c = self.env.model.collide(self.env.state)
        k = int(c.rigid_contact_count.numpy()[0])
        a, b = c.rigid_contact_shape0.numpy()[:k], c.rigid_contact_shape1.numpy()[:k]
        R, O = self._robot_shapes, self._object_shapes
        return bool(np.any((np.isin(a, R) & np.isin(b, O)) | (np.isin(b, R) & np.isin(a, O))))

    def get_action(self, obs):
        # STOP_AFTER_SUCCESS_STEPS=N (evaluation only; the policy never sees it): end the episode once the task's own
        # success check has held for N consecutive control steps; a brief touch of the goal does not count.
        if self.hold_needed:
            res = getattr(self.env, "last_result", None)
            ok = res is not None and bool(getattr(res, "success", False))
            if ok and self.require_release:
                # released: no robot body touches the scissors. VABAR's goal has no release clause, so a policy holding
                # the scissors on the hook would otherwise count. Contacts come from Newton's collision detection on the
                # current state (no physics step); the gripper reading is ignored.
                ok = not self._robot_touches_object()
            self.held = self.held + 1 if ok else 0
            if self.held >= self.hold_needed and self.env.termination_request is None:
                kind = "released success" if self.require_release else "success"
                self.env.termination_request = f"{kind} held {self.held} control steps"
        if not self.plan:
            if self.env.step_count % self.every != 0:
                raise RuntimeError(f"policy queried off its 10 Hz grid at step {self.env.step_count}")
            frames = self.rig.render(self.env)
            images = {c: frames[c] for c in self.cameras}
            state = C.state_vector(obs["proprio"])
            self.conn.send(("act", images, state, self.instruction))
            goal = np.asarray(self.conn.recv(), dtype=np.float32)
            start = C.target_action(self.env)
            n = self.every
            per_arm = len(goal) // len(C.ARMS)
            grip = [per_arm * (i + 1) - 1 for i in range(len(C.ARMS))]
            for i in range(1, n + 1):
                a = start + (goal - start) * (i / n)
                a[grip] = goal[grip]
                self.plan.append(a.astype(np.float32))
        return self.plan.pop(0)

    def close(self):
        self.rig.close()
        try:
            self.conn.send(("close",))
            self.conn.recv()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
