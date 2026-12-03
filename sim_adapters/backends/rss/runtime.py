"""The RoboSimStudio-native backend's child process, executed by the RSS interpreter (``backends.rss.python``).

``sim_adapters/backends/rss/backend.py`` never imports RoboSimStudio; it runs this module and reads back JSON, the
same split as every out-of-process backend. The task is an RSS task directory under a task root
(``environment.rss = {root, task}``), built on the CPU with the GL renderer (``episode.py``).

    probe      build the task, reset a few development seeds, measure what the briefing needs
    preflight  validate a workflow with this runtime's GaP and hold its tool names to the profile
    show       render a workflow as text
    run        run graph or code episodes; one row per seed in <out>/episode_results.jsonl, GaP
               traces in <out>/traces/NNNN, step and script-log evidence in <out>/evidence/NNNN,
               videos in --video-dir, hidden perception draws appended to --draws
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402

from sim_adapters.evidence import LOGS_FILE, STEPS_FILE, ScriptLogs, StepLog, joint_margins  # noqa: E402
from sim_adapters.profiles import surface_violations, vision_tool_allowed as tool_allowed  # noqa: E402

POST_GRAPH_STEPS = 100         # the scene runs on (arms holding) after the graph finishes, then is scored


# --- runtime guard -------------------------------------------------------------

def install_guard(profile: str) -> None:
    """Refuse every tool the profile forbids at call time (skill bundles register tools late)."""
    from sim_adapters.profiles import profile_tool_allowed
    allowed = profile_tool_allowed(profile)   # vision: sim.apply_policy_action only; otherwise the read-only sim.* tools
    from gap_core.tools import _registry

    original = _registry.ToolRegistry.invoke
    if getattr(original, "_rss_guard", False):
        return

    def invoke(self: Any, name: str, ctx: Any | None = None, **kwargs: Any) -> Any:
        if not allowed(name):
            raise PermissionError(f"tool {name!r} is forbidden by the {profile} profile of this run")
        return original(self, name, ctx, **kwargs)

    invoke._rss_guard = True  # type: ignore[attr-defined]
    _registry.ToolRegistry.invoke = invoke


# --- building one episode ---------------------------------------------------------

def _load_task(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _rss(task: Mapping[str, Any]) -> tuple[str, str]:
    """(task root, RSS task id) from environment.rss; a relative root is the repository's."""
    spec = (task.get("environment") or {}).get("rss") or {}
    root = Path(spec["root"])
    return str(root if root.is_absolute() else REPO_ROOT / root), str(spec["task"])


def _cameras(task: Mapping[str, Any]) -> tuple[str, ...]:
    profile = task.get("graph_profile") or {}
    values = (profile.get("cameras") if isinstance(profile, Mapping) else None) or \
        (task.get("environment") or {}).get("cameras")
    return tuple(values or ())


class Episode:
    """The owner thread, the env, the facade and the connector of one worker, reused for every seed it runs.

    RSS's ``Env.reset`` rebuilds the scene only when an episode's model differs, so a worker builds once
    and each seed is a reset; a seed's episode is the same whichever seeds ran before it.
    """

    def __init__(self, task: Mapping[str, Any], horizon: int, *, profile: str, render: bool = True,
                 perception: str | None = None, skills: list[str] | None = None):
        from robosimstudio_policy_agent.connector import make_connector
        from robosimstudio_policy_agent.ik import IKBackend

        from sim_adapters.backends.rss.episode import BUS_TIMEOUT_S, BeliefView, Owner, RssEpisode, SteppedBus, build_env

        root, task_id = _rss(task)
        self.bus = SteppedBus(timeout=BUS_TIMEOUT_S)
        self.owner = Owner(self.bus)
        self.preset = (json.loads(perception) if perception.startswith("{") else perception) if perception else None
        self.errors = None
        cameras = _cameras(task)
        env = self.bus.call(build_env, root, task_id, horizon)
        self.env = RssEpisode(env, self.bus, max_steps=horizon, cameras=cameras or tuple(c.name for c in env.cameras),
                              render=render)
        if self.preset is not None:
            from sim_adapters.backends.rss.perception import RssPerception
            RssPerception(self.preset, 0, self.env)     # sets what the renderer must draw (segmentation)
        # RSS's own IK, over the env as the robot believes it (perception errors)
        self.ik = IKBackend(BeliefView(self.env), self.bus, roll="auto")
        self.connector = make_connector(env, bus=self.bus, facade=self.env, privileged=profile != "vision",
                                        skills=skills or None, ik=self.ik)
        # the shared privileged sim.* scene tools (privileged.py), for the non-vision profiles, installed before the
        # profile filter so that the filter sees them; RSS_PRIVTOOLS=0 leaves the connector's own tools only
        self.privileged_tools = None
        if profile != "vision" and os.environ.get("RSS_PRIVTOOLS", "1") != "0":
            try:
                from sim_adapters.backends.rss.privileged import install as install_privileged_tools
                self.privileged_tools = install_privileged_tools(self.connector, self.env, self.bus)
            except Exception as error:  # noqa: BLE001 - the extra tools never stop an episode
                print(f"[rss] privileged tools not installed: {type(error).__name__}: {error}", file=sys.stderr)
        self.removed = _filter_tools(self.connector, profile)

    def reset(self, seed: int) -> dict[str, Any]:
        """A new episode at this seed, with this seed's perception errors."""
        self.env.observation_hook, self.env.image_delay, self.errors = None, {}, None
        self.env.clear_belief()
        info = self.env.reset(seed)
        if self.preset is not None:
            from sim_adapters.backends.rss.perception import RssPerception
            self.errors = RssPerception(self.preset, int(seed), self.env)
            self.errors.install(self.env)
            if self.errors.moves_base:
                self.ik._solvers.clear()        # rebuilt on the believed bases (the solver reads them at build)
        self.env.hold_here()
        return info

    def close(self) -> None:
        try:
            self.env.close()
        finally:
            self.owner.close()


def _filter_tools(connector: Any, profile: str) -> list[str]:
    from sim_adapters.profiles import filter_connector_tools, profile_tool_allowed
    return filter_connector_tools(connector, profile_tool_allowed(profile))


# --- probe -------------------------------------------------------------------

def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items() if k not in {"rgb", "depth", "images", "depth_data"}}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        listed = value.tolist()
        return listed if not isinstance(listed, list) or len(listed) <= 64 else f"array{list(value.shape)}"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _document(task: Mapping[str, Any]) -> str:
    """The task's own document text (``<root>/<suite>/<variant>.task``), or ''."""
    root, task_id = _rss(task)
    suite, _, variant = task_id.partition("/")
    path = Path(root) / suite / f"{variant or suite}.task"
    return path.read_text() if path.is_file() else ""


def probe(task: Mapping[str, Any], seeds: list[int], profile: str) -> dict[str, Any]:
    t0 = time.time()
    episode = Episode(task, horizon=100_000, profile=profile)
    build_s = time.time() - t0
    try:
        env = episode.env
        info = episode.reset(seeds[0])
        removed = episode.removed
        registry = episode.connector.tool_registry
        tools = {name: (getattr(spec, "summary", "") or "") for name, spec in sorted(registry._tools.items())}
        facts: dict[str, Any] = {}
        for key, name, kwargs in (("robot.describe_arm", "robot.describe_arm", {}),
                                  ("robot.describe_arm(arm_id=1)", "robot.describe_arm", {"arm_id": 1}),
                                  ("robot.describe_gripper", "robot.describe_gripper", {}),
                                  ("robot.describe_workspace", "robot.describe_workspace", {}),
                                  ("motion.describe_planner", "motion.describe_planner", {})):
            if name not in registry._tools:
                continue
            try:
                facts[key] = _plain(registry.invoke(name, None, **kwargs))
            except Exception as exc:  # noqa: BLE001 - a probe records, it does not stop
                facts[key] = {"error": f"{type(exc).__name__}: {exc}"}
        t = time.time()
        for _ in range(30):
            env._step_once()
        idle = (time.time() - t) / 30
        env.get_observation()                          # warm-up: creates the renderer
        obs_times = []
        for _ in range(3):                             # fastest of three: shared GPUs make single reads noisy
            env._step_once()
            t = time.time()
            obs = env.get_observation()
            obs_times.append(time.time() - t)
        cams = {c: {"rgb": list(obs[c]["images"]["rgb"].shape), "depth": list(obs[c]["images"]["depth"].shape)}
                for c in env.cameras if c in obs}
        intrinsics = {c: np.asarray(obs[c]["intrinsics"]).tolist() for c in env.cameras if c in obs}
        states = []
        for _ in range(2):
            episode.reset(seeds[0])
            for _ in range(30):
                env._step_once()
            states.append(episode.bus.call(lambda: env.env.state.body_q.numpy().copy()))
        layouts = [{"seed": s, "objects_start": episode.reset(s)["objects_start"]} for s in seeds]
        diff = float(np.max(np.abs(states[0] - states[1])))
        root, task_id = _rss(task)
        rss_env = env.env
        objects = [o.name for o in rss_env.task.objects]
        return {
            "task": task["id"], "rss_task": task_id, "rss_root": root, "document": _document(task),
            "instruction": info.get("instruction", ""), "control_hz": float(rss_env.pipeline.control_hz),
            "physics": f"{rss_env.platform.device}: RoboSimStudio, MuJoCo C library, {type(env.renderer()).__name__}",
            "arms": list(env.arm_names), "objects": objects,
            "fixtures": [e.name for e in rss_env.task.entities if e.name not in objects],
            "build_seconds": round(build_s, 2), "seconds_per_idle_step": round(idle, 4),
            "seconds_per_observation": round(min(obs_times), 3), "cameras": cams, "intrinsics": intrinsics,
            "tools": tools, "removed_tools": removed, "facts": facts,
            "determinism": {"seed": seeds[0], "idle_steps": 30, "max_state_difference": diff,
                            "deterministic": diff < 1e-9},
            "reset_distribution": {"seeds_measured": len(seeds), "layouts": layouts[:4]},
        }
    finally:
        episode.close()


# --- preflight -------------------------------------------------------------------

def preflight(graph: Path, profile: str, skills: list[str]) -> dict[str, Any]:
    from gap.runtime.validate import validate_workflow
    from gap.runtime.workflow import load_workflow

    graph = graph.resolve()
    root = graph if graph.is_dir() else graph.parent
    rows: list[dict[str, Any]] = []
    registry = None
    try:
        workflow = load_workflow(root / "workflow.json")
        try:
            from gap.skills import load_registry_set, resolve_registries
            registry = load_registry_set(resolve_registries([Path(p) for p in skills] or None))
        except Exception:
            registry = None
        rows += [{"severity": i.severity, "location": i.node_id, "message": i.message}
                 for i in validate_workflow(workflow, skill_registry=registry)]
    except Exception as error:  # noqa: BLE001
        return {"errors": [{"severity": "error", "location": "workflow",
                            "message": f"{type(error).__name__}: {error}"}], "warnings": []}
    if profile == "vision":
        rows += [{"severity": "error", "location": "vision_surface", "message": m}
                 for m in surface_violations(root, tool_allowed, profile, registry)]
    unique = list({json.dumps(r, sort_keys=True): r for r in rows}.values())
    return {"errors": [r for r in unique if r["severity"] == "error"],
            "warnings": [r for r in unique if r["severity"] != "error"]}


def show(graph: Path) -> str:
    from gap.viz import to_text
    return to_text(str(graph))


# --- episodes -------------------------------------------------------------------

def privileged_state(env: Any) -> dict[str, Any]:
    """What privileged code reads: every task object's world pose (wxyz), plus proprioception."""
    from robosimstudio.core.math import quat_xyzw_to_wxyz

    objects = {}
    for name, pose in (env.last_obs.get("objects") or {}).items():
        pose = np.asarray(pose, float)
        objects[name] = np.concatenate([pose[:3], quat_xyzw_to_wxyz(pose[3:7])]).tolist()
    return {"bodies": objects, "proprio": {k: np.asarray(v).tolist() for k, v in env.get_proprioception().items()},
            "time_step": env._sim_step_count}


#: Free video views (world frame), beside the task's own cameras: eye, look-at, vertical field of view.
VIDEO_VIEWS = {"overview": ((1.35, -0.95, 1.35), (0.30, 0.05, 0.80), 50.0)}


class Recorder:
    """One episode's step evidence and, optionally, its video: a step observer on the owner thread."""

    def __init__(self, env: Any, evidence: Path, video: Video | None):
        self.env, self.video = env, video
        self.log = StepLog(evidence / STEPS_FILE)
        env.add_step_observer(self)

    def __call__(self, env: Any) -> None:
        try:
            q = env.env.state.joint_q.numpy()
            positions = {name: float(q[coord]) for name, coord in env.joint_coords.items()}
            action: list[float] = []
            for arm_id in range(len(env.arm_names)):
                action += [float(v) for v in env.held_target(arm_id)]
                action.append(float(env._gripper_fraction.get(arm_id, 1.0)))
            summary: dict[str, Any] = {name: list(np.asarray(pose, float))
                                       for name, pose in (env.last_obs.get("objects") or {}).items()}
            summary["native_success"] = bool(env.last_info.get("success", False))
            self.log.add(env._sim_step_count, action, joint_margins(positions, env.joint_limits), summary)
            if self.video is not None:
                self.video.frame(env)
        except Exception as error:  # evidence must never end an episode
            self.log.add(env._sim_step_count, [], {}, {"recorder_error": f"{type(error).__name__}: {error}"})

    def close(self) -> None:
        if self in self.env._step_observers:
            self.env._step_observers.remove(self)
        self.log.close()
        if self.video is not None:
            self.env.bus.call(self.video.save)


class Video:
    """Every `stride`-th control step of one view, written as an mp4 (GL renderer)."""

    def __init__(self, path: Path, camera: str, stride: int, width: int, height: int):
        self.path, self.camera, self.stride = path, camera, max(1, stride)
        self.size = (width, height)
        self.frames: list[Any] = []
        self.renderer = None
        self.fps = 10

    def frame(self, env: Any) -> None:
        from dataclasses import replace

        from robosimstudio.core.cameras import CameraSpec

        if env._sim_step_count % self.stride:
            return
        if self.renderer is None:
            width, height = self.size
            spec = next((c for c in env.camera_specs if c.name == self.camera), None)
            if spec is not None:
                spec = replace(spec, width=width, height=height, fx=None, fy=None, cx=None, cy=None,
                               fov_y=float(np.degrees(2 * np.arctan(spec.height / 2 / spec.intrinsics[1][1]))),
                               channels=("rgb",))
            else:
                eye, look, fov = VIDEO_VIEWS.get(self.camera, VIDEO_VIEWS["overview"])
                spec = CameraSpec(name="video", width=width, height=height, fov_y=fov, eye=eye, look_at=look,
                                  channels=("rgb",))
            self.name = spec.name
            self.renderer = env.env.make_renderer("gl", cameras=[spec], channels=("rgb",), **env.lighting)
            self.fps = max(1, int(round(env.env.pipeline.control_hz / self.stride)))
        self.frames.append(self.renderer.render(env.env.state)[self.name]["rgb"].copy())

    def save(self) -> None:
        import imageio.v2 as imageio

        if self.renderer is not None and hasattr(self.renderer, "close"):
            self.renderer.close()
        if self.frames:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            imageio.mimsave(self.path, self.frames, fps=self.fps, macro_block_size=1)


def _recorder(env: Any, out: Path, index: int, seed: int, video: Mapping[str, Any]) -> Recorder:
    clip = None
    if video.get("dir"):
        clip = Video(Path(video["dir"]) / f"seed_{seed}.mp4", video["camera"], int(video["stride"]),
                     int(video["width"]), int(video["height"]))
    recorder = Recorder(env, out / "evidence" / f"{index:04d}", clip)
    env.bus.call(recorder, env)  # the reset state, before the first step, on the owner thread
    return recorder


def _metrics(env: Any, info: Mapping[str, Any]) -> dict[str, Any]:
    return {"success_detail": env.success_detail(), "layout": info.get("objects_start", {}),
            "draws": info.get("draws", {})}


def _write_draws(errors: Any, draws: str | None, seed: int) -> None:
    if errors is not None and draws:
        with open(draws, "a") as fh:
            fh.write(json.dumps({"seed": seed, "time": time.time(), "draws": errors.summary()}, default=str) + "\n")


def run_code(task: Mapping[str, Any], policy_path: Path, seeds: list[int], indices: list[int], out: Path,
             horizon: int, profile: str, perception: str | None, draws: str | None,
             video: Mapping[str, Any]) -> None:
    """Code-policy episodes: Policy.act(observation, state) -> 14-D absolute joint/gripper action."""
    from sim_adapters.backends.rss.episode import HorizonExhausted
    from sim_adapters.code_policy import load_code_policy

    policy_type = load_code_policy(policy_path)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "episode_results.jsonl"
    vision = profile == "vision"
    episode = build_error = None
    try:
        episode = Episode(task, horizon, profile=profile, render=vision, perception=perception)
    except Exception as exc:  # noqa: BLE001 - every seed of this job reports it
        build_error = (f"{type(exc).__name__}: {exc}", traceback.format_exc()[-2000:])
    for seed, index in zip(seeds, indices):
        t0 = time.time()
        row: dict[str, Any] = {"episode_id": index, "seed": seed}
        recorder = None
        try:
            if episode is None:
                raise RuntimeError(f"the RSS task did not build: {build_error[0]}")
            env = episode.env
            info = episode.reset(seed)
            recorder = _recorder(env, out, index, seed, video)
            _write_draws(episode.errors, draws, seed)
            policy = policy_type()
            policy.reset()
            close, policy_error = "horizon", None
            for _ in range(horizon):
                observation = env.get_observation() if vision else env.get_proprioception()
                try:
                    action = policy.act(observation, None if vision else privileged_state(env))
                    env.apply_policy_action(np.asarray(action, dtype=np.float64))
                except HorizonExhausted:
                    break
                except Exception as exc:  # noqa: BLE001 - a policy error ends its own episode
                    policy_error, close = f"{type(exc).__name__}: {exc}", "policy_error"
                    break
                if env.task_completed():
                    close = "success"
                    break
                if getattr(policy, "done", False):
                    close = str(getattr(policy, "terminal_reason", None) or "done")
                    break
            row.update(success=env.task_completed(), episode_length=env._sim_step_count,
                       reward=env.compute_reward(), policy_error=policy_error, termination_reason=close,
                       close_kind=close, terminal_reason=getattr(policy, "terminal_reason", None),
                       events=list(getattr(policy, "events", []) or [])[-20:], metrics=_metrics(env, info))
        except Exception as exc:  # noqa: BLE001 - one bad seed must not stop the job
            row.update(success=False, episode_length=0, reward=0.0, termination_reason="runner_error",
                       close_kind="runner_error", policy_error=f"{type(exc).__name__}: {exc}",
                       traceback=(build_error[1] if episode is None else traceback.format_exc()[-2000:]))
        finally:
            if recorder is not None:
                recorder.close()
        row["wall_s"] = round(time.time() - t0, 2)
        with rows_path.open("a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
    if episode is not None:
        episode.close()


def run(task: Mapping[str, Any], graph: Path, seeds: list[int], indices: list[int], out: Path, horizon: int,
        profile: str, perception: str | None, draws: str | None, skills: list[str],
        video: Mapping[str, Any]) -> None:
    import gap

    from sim_adapters.backends.rss.episode import HorizonExhausted

    install_guard(profile)
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "episode_results.jsonl"
    episode = build_error = None
    try:
        episode = Episode(task, horizon, profile=profile, perception=perception, skills=skills)
    except Exception as exc:  # noqa: BLE001 - every seed of this job reports it
        build_error = (f"{type(exc).__name__}: {exc}", traceback.format_exc()[-2000:])
    for seed, index in zip(seeds, indices):
        t0 = time.time()
        row: dict[str, Any] = {"episode_id": index, "seed": seed}
        recorder = None
        try:
            if episode is None:
                raise RuntimeError(f"the RSS task did not build: {build_error[0]}")
            env = episode.env
            env.clean_rgb = os.environ.get("RSS_CLEAN_RGB", "1") == "1"   # privileged code perceives clean frames
            info = episode.reset(seed)
            recorder = _recorder(env, out, index, seed, video)
            row["layout"] = info.get("objects_start", {})
            _write_draws(episode.errors, draws, seed)
            trace = out / "traces" / f"{index:04d}"
            graph_error = None
            close = "graph finished"
            logs = ScriptLogs([graph, trace], out / "evidence" / f"{index:04d}" / LOGS_FILE).install()
            try:
                result = gap.execute(str(graph), episode.connector, skills=skills or None, trace_dir=trace,
                                     checkpoints="warn")
                if getattr(result, "error", None) is not None:
                    graph_error = f"{type(result.error).__name__}: {result.error}"
                row["graph_exit_status"] = getattr(result, "exit_status", None)
            except Exception as exc:  # noqa: BLE001
                graph_error = f"{type(exc).__name__}: {exc}"
            finally:
                logs.remove()
            if graph_error and "horizon exhausted" in graph_error:
                close = "horizon"
            # the scene runs on with the arms holding, then it is scored
            for _ in range(POST_GRAPH_STEPS):
                if env.task_completed():
                    break
                try:
                    env._step_once()
                except HorizonExhausted:
                    close = "horizon"
                    break
            row.update(success=env.task_completed(), episode_length=env._sim_step_count,
                       reward=env.compute_reward(), graph_error=graph_error, termination_reason=close,
                       close_kind=close, removed_tools=episode.removed, metrics=_metrics(env, info))
        except Exception as exc:  # noqa: BLE001 - one bad seed must not stop the job
            row.update(success=False, episode_length=0, reward=0.0, termination_reason="runner_error",
                       close_kind="runner_error", graph_error=f"{type(exc).__name__}: {exc}",
                       traceback=(build_error[1] if episode is None else traceback.format_exc()[-2000:]))
        finally:
            if recorder is not None:
                recorder.close()
        row["wall_s"] = round(time.time() - t0, 2)
        with rows_path.open("a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
    if episode is not None:
        episode.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--task", required=True)
    pr.add_argument("--seeds", required=True)
    pr.add_argument("--profile", default="vision")
    pf = sub.add_parser("preflight")
    pf.add_argument("--graph", required=True, type=Path)
    pf.add_argument("--profile", default="vision")
    pf.add_argument("--skills", default="")
    sh = sub.add_parser("show")
    sh.add_argument("--graph", required=True, type=Path)
    rn = sub.add_parser("run")
    rn.add_argument("--task", required=True)
    rn.add_argument("--graph", type=Path)
    rn.add_argument("--policy", type=Path, help="run a code policy instead of a graph")
    rn.add_argument("--seeds", required=True, help="comma-separated seeds")
    rn.add_argument("--indices", required=True, help="comma-separated episode indices (trace folder names)")
    rn.add_argument("--out", required=True, type=Path)
    rn.add_argument("--horizon", type=int, required=True)
    rn.add_argument("--profile", default="vision")
    rn.add_argument("--perception", default="")
    rn.add_argument("--draws", default="")
    rn.add_argument("--skills", default="")
    rn.add_argument("--video-dir", default="", help="write seed_<seed>.mp4 here")
    rn.add_argument("--video-camera", default="overview")
    rn.add_argument("--video-stride", type=int, default=4)
    rn.add_argument("--video-size", default="256x256", help="WIDTHxHEIGHT")
    a = p.parse_args()
    ints = lambda s: [int(v) for v in s.split(",") if v.strip()]  # noqa: E731
    paths = lambda s: [v for v in s.split(",") if v.strip()]  # noqa: E731
    if a.command == "show":
        print(show(a.graph))
    elif a.command == "run":
        video: dict[str, Any] = {}
        if a.video_dir:
            width, height = (int(v) for v in a.video_size.split("x"))
            video = {"dir": a.video_dir, "camera": a.video_camera, "stride": a.video_stride,
                     "width": width, "height": height}
        common = (ints(a.seeds), ints(a.indices), a.out, a.horizon, a.profile, a.perception or None, a.draws or None)
        if a.policy is not None:
            run_code(_load_task(a.task), a.policy, *common, video)
        else:
            run(_load_task(a.task), a.graph, *common, paths(a.skills), video)
    else:
        result = (probe(_load_task(a.task), ints(a.seeds), a.profile) if a.command == "probe"
                  else preflight(a.graph, a.profile, paths(a.skills)))
        print("\n" + json.dumps(result, default=str))


if __name__ == "__main__":
    main()
