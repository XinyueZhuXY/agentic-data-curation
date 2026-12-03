"""Shared backend for robosuite-based simulators: robosuite, MimicGen, LIBERO.

These run in the harness interpreter. A subclass says how to build the environment and
what its state and success mean; this class runs graph and code episodes, measures
the briefing, and writes the runtime notes that are true for every robosuite family task.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim_adapters import profiles, site
from sim_adapters.backends.base import InProcessBackend
from sim_adapters.backends.robosuite.common import state as rs
from sim_adapters.episodes import audit_trace, json_safe
from sim_adapters.evidence import LOGS_FILE, STEPS_FILE, ScriptLogs, StepLog, episode_evidence, joint_margins
from sim_adapters.graph_report import graph_trace_summary, settle_trace

def step_margins(state: Mapping[str, Any]) -> dict[str, float]:
    """Joint margins from a robosuite family privileged state."""
    positions = {name: float(np.ravel(state["joints"][name])[0]) for name in state["joint_limits"]}
    return joint_margins(positions, state["joint_limits"])


def validate_action(action: Any, action_spec: Mapping[str, Any]) -> np.ndarray:
    value = np.asarray(action, dtype=np.float64)
    expected = tuple(action_spec["shape"])
    if value.shape != expected:
        raise ValueError(f"Policy.act must return shape {expected}, got {value.shape}")
    if not np.all(np.isfinite(value)):
        raise ValueError("Policy.act returned a non-finite action")
    low, high = action_spec["range"]
    if np.any(value < low) or np.any(value > high):
        raise ValueError(f"Policy.act returned an action outside [{low}, {high}]")
    value.setflags(write=False)
    return value


class RobosuiteBackend(InProcessBackend):
    perception_support = frozenset({"tcp_offset"})
    #: Extra `state["task_flags"]` entries, name -> description (native_success is implied).
    extra_flags: Mapping[str, str] = {}
    #: What `trial_summary` records: display name -> simulator name.
    summary_bodies: Mapping[str, str] = {}
    summary_joints: Mapping[str, str] = {}
    success_flag_description = "benchmark success predicate"

    # --- state ---------------------------------------------------------------

    def task_flags(self, env: Any) -> Mapping[str, Any]:
        return {"native_success": self.success(env)}

    def state(self, env: Any, observation: Mapping[str, Any], timestep: int) -> Mapping[str, Any]:
        return rs.privileged_state(env, observation, timestep, dict(self.task_flags(env)))

    def success(self, env: Any) -> bool:
        return bool(env._check_success())

    def state_schema(self, env: Any | None = None) -> Mapping[str, Any]:
        result = rs.state_schema(env)
        result["task_flags"] = {"native_success": self.success_flag_description, **self.extra_flags}
        return result

    def observation(self, env: Any) -> Mapping[str, Any]:
        return env._get_observations(force_update=True)

    def render(self, env: Any, camera: str, width: int, height: int) -> Any:
        return env.sim.render(width=width, height=height, camera_name=camera)[::-1].copy()

    def trial_summary(self, state: Mapping[str, Any]) -> Mapping[str, Any]:
        summary: dict[str, Any] = {}
        for label, name in self.summary_bodies.items():
            summary[label] = state["bodies"][name]
        for label, name in self.summary_joints.items():
            summary[label] = state["joints"][name]
        summary.update(state.get("task_flags", {}))
        return summary

    def action_spec(self) -> Mapping[str, Any]:
        return {
            "controller": "normalized OSC_POSE",
            "shape": [7],
            "range": [-1.0, 1.0],
            "components": ["dx", "dy", "dz", "dax", "day", "daz", "gripper"],
            "strict_validation": True,
        }

    # --- briefing --------------------------------------------------------------

    def control_digest(self, env: Any) -> Mapping[str, Any]:
        return rs.control_digest(env)

    def success_digest(self, env: Any) -> Mapping[str, Any]:
        return {}

    def graph_runtime_digest(self, env: Any) -> Mapping[str, Any]:
        return {}

    def kinematic_digest(self, env: Any) -> Mapping[str, Any]:
        return rs.kinematic_digest(env)

    def anchor_frames(self, env: Any) -> Mapping[str, Any]:
        return rs.anchor_frames(env)

    def embodiment_digest(self, env: Any) -> Mapping[str, Any]:
        return rs.embodiment_digest(env)

    def measure(self, env: Any, briefing_seeds: int, determinism_seeds: int) -> dict[str, Any]:
        from sim_adapters.backends.robosuite.common.probe import measure
        return measure(self, env, reset_seeds=briefing_seeds, determinism_seeds=determinism_seeds)

    def agent_briefing(self, briefing: dict[str, Any] | None) -> dict[str, Any] | None:
        if briefing is None or self.profile != "vision":
            return briefing
        result = dict(briefing)
        result["graph_runtime"] = {
            "policy_surface": "vision-only",
            "cameras": profiles.cameras(self.task),
            "available": [
                "robot.get_observation with calibrated RGB-D cameras",
                "robot motion and gripper tools",
                "tools and skills admitted by the camera-based skill registry",
            ],
            "forbidden": ("privileged simulator scene queries, task flags, contacts, condition "
                          "evaluation, and dynamic ctx.tool calls are absent or rejected"),
            "debug_boundary": ("The harness may use privileged state for external scoring and "
                               "diagnostics; those values are never registered as graph tools or "
                               "graph dataflow"),
        }
        return result

    # --- prompt pieces -----------------------------------------------------------

    def rollout_env(self) -> str:
        return 'export MUJOCO_GL="${MUJOCO_GL:-egl}"\nexport MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"\n'

    def rollout_command(self, workspace: Path, mode: str) -> str:
        return super().rollout_command(workspace, mode).replace(
            f"&& {site.python()}", f"&& MUJOCO_GL=egl {site.python()}", 1)

    # --- episodes ----------------------------------------------------------------

    def run_one(self, env: Any, kind: str, artifact: Any, seed: int, config: Mapping[str, Any]
                ) -> dict[str, Any]:
        if kind == "graph":
            return self._graph_episode(env, Path(artifact), seed, config)
        return self._code_episode(env, artifact, seed, config)

    def _camera_env(self, raw_env: Any, seed: int, config: Mapping[str, Any],
                    cameras: list[str]) -> tuple[Any, dict[str, Any] | None]:
        """The calibrated RGB-D view of the env, with this run's perception errors if any."""
        from sim_adapters.backends.robosuite.common.vision_env import VisionRobosuiteEnvAdapter

        kwargs = dict(task_completed=self.success, camera_names=cameras, max_steps=config["horizon"],
                      video_stride=config["video_stride"])
        perception = config.get("perception_perturbation") or {}
        if not perception:
            return VisionRobosuiteEnvAdapter(raw_env, **kwargs), None
        from sim_adapters.backends.robosuite.common.perturbed_env import PerturbedVisionEnv

        wrapped = PerturbedVisionEnv(raw_env, preset=perception, seed=seed, **kwargs)
        summary = wrapped.model.summary()
        if config.get("perception_hidden"):
            from sim_adapters.perturb import record_hidden_draws
            record_hidden_draws(self.task, seed, summary)
            summary = None
        return wrapped, summary

    def _code_episode(self, env: Any, policy_type: type, seed: int, config: Mapping[str, Any]
                      ) -> dict[str, Any]:
        vision = self.profile == "vision"
        cameras = profiles.uses_cameras(self.task)   # vision and hybrid see the calibrated cameras
        observation = self.reset(env, seed)
        camera_env, perturbation = None, None
        if cameras:
            camera_env, perturbation = self._camera_env(env, seed, config, profiles.cameras(self.task))
            camera_env.start(observation)
        policy = policy_type()
        policy.reset()
        frames: list[Any] = []
        success, reward, steps, policy_error = False, 0.0, 0, None
        log = StepLog()
        video_path = Path(config["video_dir"]) / f"seed_{seed}.mp4" if config["video_dir"] else None
        spec = self.action_spec()
        state = self.state(env, observation, 0)
        for step in range(config["horizon"]):
            if video_path is not None and step % config["video_stride"] == 0:
                frames.append(self.render(env, config["camera"], config["width"], config["height"]))
            try:
                seen = (camera_env.get_observation() if vision else
                        {**observation, **camera_env.get_observation()} if cameras else observation)
                action = validate_action(policy.act(seen, None if vision else state), spec)
            except Exception as error:
                policy_error = f"{type(error).__name__}: {error}"
                break
            log.add(step, action, step_margins(state), self.trial_summary(state))
            if cameras:
                camera_env.apply_policy_action(np.array(action))
                observation, reward = camera_env.raw_observation, camera_env._current_reward
            else:
                observation, reward, _, _ = env.step(action)
            steps = step + 1
            state = self.state(env, observation, steps)
            success = self.success(env)
            if success or getattr(policy, "done", False):
                break
        log.add(steps, np.zeros(len(spec["components"])), step_margins(state), self.trial_summary(state))
        if video_path is not None:
            import imageio.v2 as imageio

            frames.append(self.render(env, config["camera"], config["width"], config["height"]))
            video_path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(video_path, frames, fps=max(1, 20 // config["video_stride"]), macro_block_size=1)
        reason = "native_success" if success else policy_error
        if reason is None:
            reason = getattr(policy, "terminal_reason", None) or "horizon_exhausted"
        close = ("success" if success else "policy_error" if policy_error
                 else "done" if getattr(policy, "done", False) else "horizon")
        evidence = episode_evidence(log.rows, int(config.get("trace_steps") or 0))
        return {
            "seed": seed, "success": success, "steps": steps, "reward": float(reward),
            "termination_reason": reason, "close_kind": close,
            "events": json_safe(getattr(policy, "events", [])),
            "initial": evidence["initial"], "final": evidence["final"],
            "joint_margin": evidence["joint_margin"], "pinned_joints": evidence["pinned_joints"],
            "trace": None if success else evidence["trace"],
            "video": str(video_path) if video_path is not None else None,
            "perception_perturbation": perturbation,
        }

    def _graph_episode(self, raw_env: Any, graph: Path, seed: int, config: Mapping[str, Any]
                       ) -> dict[str, Any]:
        """Execute one GAP workflow while measuring the same native task contract."""
        import gap
        from gap.connector import robosuite

        np.random.seed(seed)
        random.seed(seed)
        video_path = Path(config["video_dir"]) / f"seed_{seed}.mp4" if config["video_dir"] else None
        vision = profiles.uses_cameras(self.task)   # vision and hybrid: the calibrated camera view
        cameras = profiles.cameras(self.task, config["camera"]) if vision else (
            [config["camera"]] if video_path is not None else [])
        connector_env: Any = raw_env
        perturbation = None
        if vision:
            connector_env, perturbation = self._camera_env(raw_env, seed, config, cameras)
        connector = robosuite(
            # task flags read the simulator env itself, also when the connector sees the camera view
            connector_env, task_completed=self.success, task_flags=lambda _env: self.task_flags(raw_env),
            condition_definitions={}, cameras=cameras, seed=seed,
            record_video=video_path is not None, max_steps=config["horizon"],
            video_stride=config["video_stride"],
        )
        allowed = self.tool_allowed()
        if allowed is not None:
            profiles.filter_connector_tools(connector, allowed)
        connector.reset()
        wrapped = connector.env
        if self.profile != "vision":   # the shared privileged tools (sim_adapters/privileged_spec.py)
            from sim_adapters.backends.robosuite.common.privileged import install
            install(connector, raw_env, lambda: self.success(raw_env), lambda: wrapped._sim_step_count)
        log = StepLog()
        measure_error: list[str] = []

        def measure(action: Any, observation: Mapping[str, Any], reward: float, done: bool) -> None:
            try:
                state = self.state(raw_env, observation, wrapped._sim_step_count)
                log.add(wrapped._sim_step_count, np.asarray(action), step_margins(state), self.trial_summary(state))
            except Exception as error:  # diagnostics must never void an episode
                if not measure_error:
                    measure_error.append(f"{type(error).__name__}: {error}")

        wrapped.add_step_observer(measure)
        measure(np.zeros(7), wrapped.raw_observation, 0.0, False)
        trace_dir = Path(config["trace_dir"]) / f"seed_{seed}"
        logs = ScriptLogs([graph, trace_dir]).install()
        try:
            result = gap.execute(graph, connector, trace_dir=trace_dir, checkpoints="warn",
                                 skills=profiles.skill_paths(self.task) or None)
        finally:
            logs.remove()
        steps = int(wrapped._sim_step_count)
        # the trace audit: a tool the profile refuses voids the episode
        violations = audit_trace(Path(result.trace_path), allowed) if result.trace_path else []
        success = bool(self.success(raw_env)) and not violations
        if video_path is not None:
            connector.save_video(str(video_path), fps=max(1, 20 // config["video_stride"]))
        if violations:
            reason = f"surface_violation: {', '.join(violations)}"
        elif success:
            reason = "native_success"
        elif result.error is not None:
            reason = f"{type(result.error).__name__}: {result.error}"
        elif result.success:
            reason = "graph_success_without_native_success"
        else:
            reason = f"graph_{result.exit_status or 'failure'}"
        trace_path = str(result.trace_path) if result.trace_path else None
        if trace_path:
            log.dump(Path(trace_path) / STEPS_FILE)
            logs.dump(Path(trace_path) / LOGS_FILE)
        trace_summary = graph_trace_summary(trace_path)
        trace_path, failure_context = settle_trace(trace_path, success, config.get("trace_level", "summary"))
        evidence = episode_evidence(log.rows, int(config.get("trace_steps") or 0))
        row = {
            "seed": seed, "success": success, "steps": steps,
            "reward": float(wrapped.compute_reward()), "termination_reason": reason,
            "close_kind": result.exit_status,
            "events": (trace_summary or {}).get("logs", []),
            "measurement_error": measure_error[0] if measure_error else None,
            "initial": evidence["initial"], "final": evidence["final"],
            "joint_margin": evidence["joint_margin"], "pinned_joints": evidence["pinned_joints"],
            "trace": None if success else evidence["trace"],
            "video": str(video_path) if video_path is not None else None,
            "perception_perturbation": perturbation,
            "graph": {
                "exit_status": result.exit_status, "execution_success": result.success,
                "duration_seconds": result.duration_s, "trace_path": trace_path,
                "trace_summary": trace_summary,
                "checkpoints": json_safe(result.checkpoint_results),
                "error": str(result.error) if result.error else None,
            },
        }
        if failure_context is not None:
            row["graph_failure_context"] = failure_context
        return row
