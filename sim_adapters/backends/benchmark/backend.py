"""Tasks whose robot has its own GaP connector (DexMimicGen, Adroit, RoboCasa), in process.

The environment and the connector are the ones the rest of the repository uses: `benchmarks.<package>.env.make_env` and the
Env's `gap_connector`, so a seed names the same scene here, in the collections and in the evaluation. The task file
names the package (`environment.benchmark_package`), the task and the setting; the notes on the robot's tools and on the
environment are the setting's reference for the improvement agent (`agent/prompt/reference/<setting>/`).
"""
from __future__ import annotations

import importlib
import re
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from sim_adapters import profiles, site
from sim_adapters.backends.base import InProcessBackend
from sim_adapters.episodes import audit_trace, json_safe
from sim_adapters.evidence import LOGS_FILE, STEPS_FILE, ScriptLogs, StepLog, episode_evidence
from sim_adapters.graph_report import graph_trace_summary, settle_trace

REFERENCE = site.REPO_ROOT / "agent" / "prompt" / "reference"
NOTE_SECTIONS = ("This robot's connector tools", "This task's environment")


class EpisodeOver(Exception):
    """Ends a graph at the first successful step or at the horizon."""


class Stepper:
    """What the connector steps: the simulator, with the step log, the video frames and the end of the episode."""

    def __init__(self, env: Any, horizon: int, summary, video: tuple | None, stride: int):
        self.env, self.horizon, self.summary, self.video, self.stride = env, horizon, summary, video, stride
        self.t, self.reward, self.log, self.frames = 0, 0.0, StepLog(), []

    def step(self, action: Any) -> Any:
        if self.t >= self.horizon:
            raise EpisodeOver("horizon_exhausted")
        out = self.env.env.step(action)
        self.t, self.reward = self.t + 1, float(out[1])
        if hasattr(self.env, "track"):
            self.env.track()
        self.log.add(self.t, action, {}, self.summary())
        if self.video and self.t % self.stride == 0:
            camera, width, height = self.video
            self.frames.append(self.env.render(camera, h=height, w=width))
        if self.env.success():
            raise EpisodeOver("native_success")
        return out


class BenchmarkBackend(InProcessBackend):
    @property
    def replaces_scenes(self) -> bool:
        return bool(self.task["environment"].get("start_scene_check"))

    def make_env(self, *, render: bool, camera: str, width: int, height: int, render_gpu: int) -> Any:
        spec = self.task["environment"]
        module = importlib.import_module(f"benchmarks.{spec['benchmark_package']}.env")
        return module.make_env(spec["benchmark_task"], render=render or profiles.uses_cameras(self.task))

    def reset(self, env: Any, seed: int | None = None) -> Mapping[str, Any]:
        return env.reset(seed)

    def state(self, env: Any, observation: Mapping[str, Any], timestep: int) -> Mapping[str, Any]:
        return env.gap_connector().scene_state()

    def success(self, env: Any) -> bool:
        return bool(env.success())

    def state_schema(self, env: Any | None = None) -> Mapping[str, Any]:
        if env is None:
            return {"tool": "sim.get_scene_state"}
        connector = env.gap_connector()
        return {"tool": "sim.get_scene_state", "keys": sorted(connector.scene()),
                "entities": {name: kind for name, (kind, _) in connector.entities().items()},
                "features": sorted(connector.features())}

    def action_spec(self) -> Mapping[str, Any]:
        raise RuntimeError("the benchmark backend runs graphs only")

    def runtime_notes(self, mode: str) -> str:
        text = (REFERENCE / self.task["environment"]["setting"] / "privileged_code_graph.md").read_text()
        sections = dict(re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S))
        return "\n\n" + "\n\n".join(f"### {name}\n\n{sections[name].strip()}" for name in NOTE_SECTIONS)

    def measure(self, env: Any, briefing_seeds: int, determinism_seeds: int) -> dict[str, Any]:
        """The positions the resets randomize, and the tools of the connector."""
        development = self.task["evaluation"]["splits"]["development"]
        rows: dict[str, list] = {}
        for seed in range(development["seed_start"], development["seed_start"] + briefing_seeds):
            env.reset(seed)
            connector = env.gap_connector()
            for name in connector.entities():
                rows.setdefault(f"{name} position", []).append(np.asarray(connector.point(name)))
        low, high = ({k: np.min(v, axis=0) for k, v in rows.items()}, {k: np.max(v, axis=0) for k, v in rows.items()})
        tools = env.gap_connector().tool_registry.runtime_tools()
        return {
            "task": self.task["id"], "environment": self.task["environment"]["env_name"],
            "success": {"source": "the task's own success check", "predicate": self.task["goal"]},
            "graph_runtime": {"tools": {name: tool.summary for name, tool in sorted(tools.items())
                                        if self.tool_allowed()(name)}},
            "reset_distribution": {
                "num_seeds": briefing_seeds,
                "randomized": {k: {"kind": "position", "variation": float(np.max(high[k] - low[k])),
                                   "min": low[k].tolist(), "max": high[k].tolist()}
                               for k in rows if np.max(high[k] - low[k]) > 1e-4}},
        }

    def run_one(self, env: Any, kind: str, artifact: Any, seed: int, config: Mapping[str, Any]) -> dict[str, Any]:
        if kind != "graph":
            raise RuntimeError("the benchmark backend runs graphs only")
        import gap

        if self.replaces_scenes:
            env.reset(seed)
            if not env.scene_valid():
                return {"seed": seed, "excluded": True}
        graph = Path(artifact)
        video_path = Path(config["video_dir"]) / f"seed_{seed}.mp4" if config["video_dir"] else None
        connector: Any = None
        stepper = Stepper(env, int(config["horizon"]), lambda: connector.scene_state(),
                          (env.cameras[0], config["width"], config["height"]) if video_path else None,
                          int(config["video_stride"]))
        connector = env.gap_connector(stepper, seed)
        allowed = self.tool_allowed()
        profiles.filter_connector_tools(connector, allowed)
        connector.reset()
        trace_dir = Path(config["trace_dir"]) / f"seed_{seed}"
        logs = ScriptLogs([graph, trace_dir]).install()
        try:
            result = gap.execute(graph, connector, trace_dir=trace_dir, checkpoints="warn",
                                 skills=profiles.skill_paths(self.task) or None)
        finally:
            logs.remove()
        trace_path = str(result.trace_path) if result.trace_path else None
        violations = audit_trace(Path(trace_path), allowed) if trace_path else []
        success = self.success(env) and not violations
        if violations:
            reason = f"surface_violation: {', '.join(violations)}"
        elif success:
            reason = "native_success"
        elif result.error is not None:
            reason = f"{type(result.error).__name__}: {result.error}"
        else:
            reason = "graph_success_without_native_success" if result.success else f"graph_{result.exit_status or 'failure'}"
        if video_path is not None and stepper.frames:
            import imageio.v2 as imageio
            video_path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(video_path, stepper.frames, fps=max(1, 20 // stepper.stride), macro_block_size=1)
        if trace_path:
            stepper.log.dump(Path(trace_path) / STEPS_FILE)
            logs.dump(Path(trace_path) / LOGS_FILE)
        summary = graph_trace_summary(trace_path)
        trace_path, failure = settle_trace(trace_path, success, config.get("trace_level", "summary"))
        evidence = episode_evidence(stepper.log.rows, int(config.get("trace_steps") or 0))
        row = {
            "seed": seed, "success": success, "steps": stepper.t, "reward": stepper.reward, "termination_reason": reason,
            "close_kind": result.exit_status, "events": (summary or {}).get("logs", []),
            "initial": evidence["initial"], "final": evidence["final"], "joint_margin": {}, "pinned_joints": [],
            "trace": None if success else evidence["trace"], "video": str(video_path) if video_path else None,
            "graph": {"exit_status": result.exit_status, "execution_success": result.success,
                      "duration_seconds": result.duration_s, "trace_path": trace_path, "trace_summary": summary,
                      "checkpoints": json_safe(result.checkpoint_results),
                      "error": str(result.error) if result.error else None},
        }
        if hasattr(env, "episode_info"):
            row["episode_info"] = env.episode_info()
        if failure is not None:
            row["graph_failure_context"] = failure
        return row
