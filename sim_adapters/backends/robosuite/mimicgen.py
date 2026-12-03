"""MimicGen tasks on robosuite (Coffee, Square, Threading, MugCleanup, Kitchen, ...).

Task-specific knowledge -- what the success predicate means, which bodies a trial summary
records -- lives in `sim_adapters.backends.robosuite.mimicgen_tasks`; everything here is shared.
"""

from __future__ import annotations

from typing import Any, Mapping

from sim_adapters.backends.robosuite.common.backend import RobosuiteBackend
from sim_adapters.profiles import camera_size, cameras, uses_cameras


class MimicGenBackend(RobosuiteBackend):
    """A MimicGen environment, OSC_POSE control at 20 Hz, Panda arm."""

    def make_env(self, *, render: bool, camera: str, width: int, height: int, render_gpu: int,
                 env_name: str | None = None) -> Any:
        try:
            import mimicgen  # noqa: F401
            import robosuite
            from robosuite.controllers import load_controller_config
        except ImportError as error:
            raise RuntimeError("robosuite/mimicgen are not importable; see README (simulators)") from error
        if "env_args" in self.task["environment"]:
            return self._make_env_from_env_args(robosuite, render=render, camera=camera, width=width,
                                                height=height, render_gpu=render_gpu, env_name=env_name)
        env_name = env_name or self.task["environment"]["env_name"]
        if env_name not in robosuite.ALL_ENVIRONMENTS:
            raise RuntimeError(f"{env_name} is not registered")
        vision = uses_cameras(self.task)
        camera_names = cameras(self.task, camera) if vision else camera
        camera_width, camera_height = camera_size(self.task, width, height)
        return robosuite.make(
            env_name,
            robots="Panda",
            controller_configs=load_controller_config(default_controller="OSC_POSE"),
            has_renderer=False,
            has_offscreen_renderer=render or vision,
            use_camera_obs=vision,
            use_object_obs=True,
            control_freq=20,
            horizon=max(split["horizon"] for split in self.task["evaluation"]["splits"].values()),
            ignore_done=True,
            hard_reset=True,
            camera_names=camera_names,
            camera_widths=camera_width,
            camera_heights=camera_height,
            camera_depths=vision,
            render_gpu_device_id=render_gpu,
        )

    def vision_sim_tools(self) -> frozenset[str]:
        # vision graphs move only through robot.* / motion.* tools; no sim.* tool at all, not even sim.apply_policy_action. Older MimicGen tasks
        # (no env_args) keep the earlier profile so their workspaces still reproduce.
        if "env_args" in self.task["environment"]:
            return frozenset()
        return super().vision_sim_tools()

    def _make_env_from_env_args(self, robosuite: Any, *, render: bool, camera: str, width: int, height: int,
                                render_gpu: int, env_name: str | None) -> Any:
        """The environment exactly as the official dataset records it (`environment.env_args`, copied verbatim
        from the benchmark), built the way robomimic 0.3.1's EnvRobosuite builds it: no on-screen renderer,
        `ignore_done`, object observations, joint-position and eef-velocity observables on. Only the cameras the
        graph sees differ (names, size, depth); they render the scene and do not change the simulation."""
        import copy

        meta = copy.deepcopy(self.task["environment"]["env_args"])
        version = meta.get("env_version")
        if version and robosuite.__version__ != version:
            raise RuntimeError(f"task needs robosuite {version}, found {robosuite.__version__}")
        vision = uses_cameras(self.task)
        kwargs = dict(meta["env_kwargs"])
        kwargs.update(has_renderer=False, has_offscreen_renderer=bool(render or vision), ignore_done=True,
                      use_object_obs=True, use_camera_obs=vision, camera_depths=vision)
        if vision:
            camera_width, camera_height = camera_size(self.task, width, height)
            kwargs.update(camera_names=cameras(self.task, camera), camera_widths=camera_width,
                          camera_heights=camera_height)
        if render or vision:
            kwargs["render_gpu_device_id"] = int(render_gpu)
        env = robosuite.make(env_name or meta["env_name"], **kwargs)
        for name in env.observation_names:
            if "joint_pos" in name or "eef_vel" in name:
                env.modify_observable(observable_name=name, attribute="active", modifier=True)
        return env

    def control_digest(self, env: Any) -> Mapping[str, Any]:
        digest = dict(super().control_digest(env))
        digest["gripper"] = (
            "action[6] is the gripper command, not a pose term: positive closes, negative "
            "opens, and it is held rather than integrated."
        )
        digest["coupling"] = (
            "Position and orientation share one operational-space solve. Commanding both at "
            "once makes the controller trade position error against orientation error, and a "
            "fixed orientation is not free either because the wrist can reach a joint stop "
            "holding it. Check state['joint_limits'] before blaming the servo gains."
        )
        return digest

    def graph_runtime_digest(self, env: Any) -> Mapping[str, Any]:
        return {
            "pose_contract": [
                "robot.get_ee_pose and robot.go_to_pose / robot.go_to_pose_cartesian "
                "use the same connector-public TCP pose in the robot-base "
                "(connector-world) frame.",
                "The raw demonstration channels robot0_eef_pos/quaternion are the "
                "robosuite EEF site in MuJoCo world. For this Panda connector: "
                "tcp_pos_world = raw_eef_pos + raw_eef_R @ [0, 0, -0.107], and "
                "tcp_R_world = raw_eef_R @ Rz(pi/2), then express both in robot0_base. "
                "Do not compare raw demo EEF coordinates directly with connector TCP.",
                "sim.* object, feature and articulation geometry uses the same "
                "connector-world / robot-base frame as robot motion targets.",
            ],
            "tools": {
                "robot.get_ee_pose": "available; public TCP pose",
                "robot.get_joint_state": (
                    "available; named position, limits, normalized progress, margin and near_limit"
                ),
                "robot.go_to_pose": (
                    "available; blocking normalized OSC_POSE servo; default budget 200 "
                    "control ticks; a contact stall after 25 non-improving ticks is an "
                    "expected motion outcome and must be verified from task state"
                ),
                "robot.go_to_pose_cartesian": (
                    "available; same OSC servo and 200/25 tick budget; position and "
                    "orientation share one solve, so large simultaneous rotations can "
                    "starve translation"
                ),
                "robot.set_grip/open_gripper/close_gripper": "available",
                "robot.move_to_joints / robot.execute_trajectory / robot.go_home": (
                    "not registered on this OSC adapter: its action space accepts Cartesian "
                    "deltas, not joint targets; direct qpos writes are forbidden"
                ),
                "robot.solve_ik / curobo.*": "not configured for this benchmark connector",
                "sim.get_object_pose/get_object_obb/get_feature": "available",
                "sim.get_articulation/list_articulations": "available",
                "sim.get_contacts/evaluate_condition": "available",
            },
            "checkpoints": [
                "Sidecars are checkpoints/<subgraph-definition-name>.py, not the "
                "top-level subgraph node instance name.",
                "checkpoints='warn' records a failed validate=True checkpoint and "
                "continues; it never changes graph routing. Use graph routers or "
                "checkpoints='raise' when failure must stop execution.",
                "validate=False probes are evaluated and reported but never enforced.",
                "Checkpoint World exposes body(), body_names(), articulation(), "
                "articulation_names(), robot(), contacts and history. It does not "
                "expose raw MuJoCo model/data.",
            ],
        }

