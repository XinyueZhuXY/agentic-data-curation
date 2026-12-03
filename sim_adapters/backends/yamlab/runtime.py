"""The SimScale backend's child process, run by the SimScale GaP interpreter (yam_lab Isaac Sim 5.1 env + GaP overlay venv).

``backend.py`` never imports Isaac Sim; it runs this module under ``backends.yamlab.python`` and reads back JSON:

    probe      build the environment once, load one development scene, measure what the briefing needs
    preflight  validate a workflow with this runtime's GaP and hold its tool names to the profile
    show       render a workflow as text
    run        run graph episodes; one row per seed in <out>/episode_results.jsonl, GaP traces in
               <out>/traces/NNNN, step and script-log evidence in <out>/evidence/NNNN

A seed is a scene seed (episode.Episode.reset -> yam_env.scene_draws). One process builds the environment once
and runs its episodes one after another (one Isaac Lab env, num_envs 1).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[3]   # the repository root
sys.path.insert(0, str(REPO_ROOT))

from sim_adapters.evidence import LOGS_FILE, STEPS_FILE, ScriptLogs, StepLog  # noqa: E402
from sim_adapters.profiles import surface_violations  # noqa: E402


def tool_allowed(name: str) -> bool:
    """Vision profile: robot.*, motion.* and skill-bundle tools; no sim.* tool at all."""
    return not name.startswith("sim.")


def _load_task(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _cameras(task: Mapping[str, Any]) -> tuple[str, ...]:
    from sim_adapters.backends.yamlab.episode import CAMERAS
    profile = task.get("graph_profile") or {}
    values = (profile.get("cameras") if isinstance(profile, Mapping) else None) or \
        (task.get("environment") or {}).get("cameras")
    return tuple(values or CAMERAS)


def _episode(task: Mapping[str, Any]):
    from sim_adapters.backends.yamlab.episode import Episode
    return Episode(device=0)


def _profile_rule(profile: str):
    """vision: this backend's camera rule; privileged and hybrid: the read-only simulator tools."""
    from sim_adapters.profiles import readonly_tool_allowed
    return tool_allowed if profile == "vision" else readonly_tool_allowed


def _filter_tools(connector: Any, profile: str) -> list[str]:
    from sim_adapters.profiles import filter_connector_tools
    return filter_connector_tools(connector, _profile_rule(profile))


def install_guard(profile: str) -> None:
    """Refuse every tool the profile forbids at call time (skill bundles register tools late)."""
    allowed = _profile_rule(profile)
    from gap_core.tools import _registry
    original = _registry.ToolRegistry.invoke
    if getattr(original, "_rd_guard", False):
        return

    def invoke(self: Any, name: str, ctx: Any | None = None, **kwargs: Any) -> Any:
        if not allowed(name):
            raise PermissionError(f"tool {name!r} is forbidden by the {profile} profile of this harness run")
        return original(self, name, ctx, **kwargs)
    invoke._rd_guard = True  # type: ignore[attr-defined]
    _registry.ToolRegistry.invoke = invoke


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items() if k not in {"rgb", "depth"}}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "tolist"):
        listed = value.tolist()
        return listed if not isinstance(listed, list) or len(listed) <= 64 else f"array{list(value.shape)}"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


# --- probe -------------------------------------------------------------------

def probe(task: Mapping[str, Any], seed: int, profile: str) -> dict[str, Any]:
    import numpy as np
    from sim_adapters.backends.yamlab.connector import build
    ep = _episode(task)
    t0 = time.time()
    ep.reset(seed)
    load_s = time.time() - t0
    planner_build_s = 0.0
    conn = build(ep, cameras=_cameras(task))
    removed = _filter_tools(conn, profile)
    reg = conn.tool_registry
    tools = {name: (getattr(spec, "summary", "") or "") for name, spec in sorted(reg._tools.items())}
    facts: dict[str, Any] = {}
    for key, name, kwargs in (("robot.describe_arm(0)", "robot.describe_arm", {"arm_id": 0}),
                              ("robot.describe_arm(1)", "robot.describe_arm", {"arm_id": 1}),
                              ("robot.describe_gripper", "robot.describe_gripper", {}),
                              ("robot.describe_workspace", "robot.describe_workspace", {}),
                              ("robot.get_gripper_state(0)", "robot.get_gripper_state", {"arm_id": 0})):
        try:
            facts[key] = _plain(reg.invoke(name, None, **kwargs))
        except Exception as exc:  # noqa: BLE001
            facts[key] = {"error": f"{type(exc).__name__}: {exc}"}
    reg.invoke("robot.get_observation", None)
    t = time.time()
    obs = reg.invoke("robot.get_observation", None)
    obs_s = time.time() - t
    cams = {c["name"]: {"rgb": list(c["rgb"].shape), "depth": list(c["depth"].shape),
                        "intrinsics": np.asarray(c["intrinsics"]).round(3).tolist(), "pose": _plain(c["pose"])}
            for c in obs["cameras"]}
    t = time.time()
    reg.invoke("robot.wait_steps", None, frames=20)
    frame_s = (time.time() - t) / 20
    t = time.time()
    ee = reg.invoke("robot.get_ee_pose", None, arm_id=0)["pose"]
    plan = reg.invoke("robot.plan_to_pose", None, arm_id=0, pose=ee)
    plan_s = time.time() - t
    states = []
    for _ in range(2):          # determinism: the same scene twice, the same 20-frame hold
        ep.reset(seed)
        build(ep).tool_registry.invoke("robot.wait_steps", None, frames=20)
        states.append(np.r_[ep.joints("left"), ep.joints("right"), ep.object_pose("pot")[0], ep.object_pose("cooktop")[0]])
    det = float(np.max(np.abs(states[0] - states[1])))
    return {"task": task["id"], "build_seconds": round(ep.build_seconds, 1), "scene_load_seconds": round(load_s, 2),
            "seconds_per_observation": round(obs_s, 3), "seconds_per_frame": round(frame_s, 4),
            "seconds_per_plan": round(plan_s, 3), "planner_build_seconds": round(planner_build_s, 1), "plan_probe": _plain(plan), "cameras": cams, "tools": tools,
            "removed_tools": removed, "facts": facts, "frame_limit": ep.horizon,
            "determinism": {"seed": seed, "frames": 20, "max_state_difference": det, "deterministic": bool(det < 1e-6)}}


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
        except Exception:  # noqa: BLE001
            registry = None
        rows += [{"severity": i.severity, "location": i.node_id, "message": i.message}
                 for i in validate_workflow(workflow, skill_registry=registry)]
    except Exception as error:  # noqa: BLE001
        return {"errors": [{"severity": "error", "location": "workflow",
                            "message": f"{type(error).__name__}: {error}"}], "warnings": []}
    rows += [{"severity": "error", "location": f"{profile}_surface", "message": m}
             for m in surface_violations(root, _profile_rule(profile), profile, registry)]
    unique = list({json.dumps(r, sort_keys=True): r for r in rows}.values())
    return {"errors": [r for r in unique if r["severity"] == "error"],
            "warnings": [r for r in unique if r["severity"] != "error"]}


def show(graph: Path) -> str:
    from gap.viz import to_text
    return to_text(str(graph))


# --- episodes -------------------------------------------------------------------

class Recorder:
    """Per-frame evidence (steps.jsonl: the 14-D action + an evaluator-only summary) and, optionally, a head-camera
    video (every `stride` frames)."""

    def __init__(self, ep: Any, evidence: Path, video: Path | None, stride: int = 2, summary_every: int = 1):
        self.ep, self.log = ep, StepLog(evidence / STEPS_FILE)
        self.video, self.stride, self.ff, self.every = video, max(1, stride), None, max(1, summary_every)
        ep.frame_observers.append(self)
        self(ep, None)

    def __call__(self, ep: Any, action: Any) -> None:
        try:
            if ep.frames % self.every == 0 or ep.done or action is None:
                act = [] if action is None else [float(v) for v in action.tolist()]
                self.log.add(ep.frames, act, {}, ep.privileged())
            if self.video is not None and ep.frames % self.stride == 0:
                import numpy as np
                obs = ep.observe()
                img = np.concatenate([np.asarray(obs[c]["rgb"]) for c in ("left_wrist", "top", "right_wrist")], 1)
                if self.ff is None:
                    h, w = img.shape[:2]
                    self.video.parent.mkdir(parents=True, exist_ok=True)
                    self.ff = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                         "-video_size", f"{w}x{h}", "-framerate", str(30 // self.stride), "-i", "-",
                         "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "26", str(self.video)],
                        stdin=subprocess.PIPE)
                self.ff.stdin.write(np.ascontiguousarray(img, dtype=np.uint8).tobytes())
        except Exception as error:  # noqa: BLE001 - evidence must never end an episode
            self.log.add(ep.frames, [], {}, {"recorder_error": f"{type(error).__name__}: {error}"})

    def close(self) -> None:
        if self in self.ep.frame_observers:
            self.ep.frame_observers.remove(self)
        self.log.close()
        if self.ff is not None:
            self.ff.stdin.close()
            self.ff.wait()


def run(task: Mapping[str, Any], graph: Path, seeds: list[int], indices: list[int], out: Path, horizon: int,
        profile: str, skills: list[str], video_dir: str | None, actions_dir: str | None = None,
        raw_dir: str | None = None) -> None:
    import numpy as np
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "episode_results.jsonl"
    import gap
    from sim_adapters.backends.yamlab.connector import build
    from sim_adapters.backends.yamlab.episode import DemoRecorder
    install_guard(profile)
    ep = _episode(task)
    if horizon:
        ep.max_steps = int(horizon)
    print(f"environment built in {ep.build_seconds:.0f} s", flush=True)
    # Watchdog: a worker that has not stepped a frame (or started an episode) for WATCHDOG_S exits, and the harness reruns its unreported seeds.
    progress = {"t": time.time()}
    ep.frame_observers.append(lambda e, a: progress.__setitem__("t", time.time()))
    limit = float(os.environ.get("YAM_WATCHDOG_S", "300"))

    def watchdog() -> None:
        while True:
            time.sleep(30)
            if time.time() - progress["t"] > limit:
                print(f"watchdog: no frame for {limit:.0f} s; exiting so the harness reruns the remaining seeds",
                      flush=True)
                import faulthandler
                faulthandler.dump_traceback(file=sys.stdout, all_threads=True)   # where it hung (diagnosis)
                sys.stdout.flush()
                os._exit(4)
    threading.Thread(target=watchdog, name="yam-watchdog", daemon=True).start()
    keep = list(ep.frame_observers)
    per_process = int(os.environ.get("YAM_EPISODES_PER_PROCESS", "40"))
    for k, (seed, index) in enumerate(zip(seeds, indices)):
        if k >= per_process:
            # cap episodes per process image (YAM_EPISODES_PER_PROCESS): continue the
            # remaining seeds in a fresh process image (same pid and results file, so the harness sees one job)
            argv = list(sys.argv)
            argv[0] = str(Path(__file__).resolve())
            argv[argv.index("--seeds") + 1] = ",".join(map(str, seeds[k:]))
            argv[argv.index("--indices") + 1] = ",".join(map(str, indices[k:]))
            print(f"re-exec after {k} episodes: {len(seeds) - k} seeds left", flush=True)
            sys.stdout.flush()
            sys.stderr.flush()
            os.execv(sys.executable, [sys.executable] + argv)
        t0 = time.time()
        row: dict[str, Any] = {"episode_id": index, "seed": seed}
        recorder = raw = None
        progress["t"] = time.time()
        try:
            ep.reset(seed)
            conn = build(ep, cameras=_cameras(task))
            removed = _filter_tools(conn, profile)
            video = Path(video_dir) / f"seed_{seed}.mp4" if video_dir else None
            recorder = Recorder(ep, out / "evidence" / f"{index:04d}", video)
            if raw_dir:          # official pairing, successes only
                raw = DemoRecorder(ep, Path(raw_dir) / f"episode_{seed}.npz")
            actions: list[list[float]] = []
            if actions_dir:
                ep.frame_observers.append(lambda e, a: actions.append([float(v) for v in a.tolist()]) if a is not None else None)
            trace = out / "traces" / f"{index:04d}"
            graph_error, close = None, "graph finished"
            logs = ScriptLogs([graph, trace], out / "evidence" / f"{index:04d}" / LOGS_FILE).install()
            box: dict[str, Any] = {}

            def execute() -> None:
                try:
                    box["result"] = gap.execute(str(graph), conn, skills=skills or None, trace_dir=trace,
                                                checkpoints="warn")
                except BaseException as exc:  # noqa: BLE001
                    box["error"] = exc

            worker = threading.Thread(target=execute, name="gap-graph", daemon=True)
            try:
                worker.start()
                conn.serve(worker)          # every tool call runs here, on the main thread
                worker.join()
                if "error" in box:
                    graph_error = f"{type(box['error']).__name__}: {box['error']}"
                else:
                    result = box.get("result")
                    if getattr(result, "error", None) is not None:
                        graph_error = f"{type(result.error).__name__}: {result.error}"
                    row["graph_exit_status"] = getattr(result, "exit_status", None)
            finally:
                logs.remove()
            native = ep.success()
            if native:
                close = "task success"
            elif ep.frames >= ep.horizon:
                close = "horizon"
            elif ep.terminated:
                close = "terminated (object off the table)"
            final = ep.privileged()
            row.update(success=bool(native), episode_length=int(ep.success_frame or ep.frames), reward=float(native),
                       graph_error=None if native else graph_error, termination_reason=close, close_kind=close,
                       removed_tools=removed,
                       metrics={"layout_seed": ep.layout_seed, "frames": int(ep.frames), "frame_limit": int(ep.horizon),
                                "success_frame": ep.success_frame, "planner_failures": int(conn.plan_failures),
                                "graph_error_after_success": graph_error if native else None,
                                "final_privileged": final})
            if raw is not None:
                row["raw_demo"] = raw.close(keep=bool(native))
            if actions_dir:
                Path(actions_dir).mkdir(parents=True, exist_ok=True)
                np.save(Path(actions_dir) / f"seed_{seed}.npy", np.asarray(actions, np.float32))
        except Exception as exc:  # noqa: BLE001 - one bad seed must not stop the job
            row.update(success=False, episode_length=0, reward=0.0, termination_reason="runner_error",
                       close_kind="runner_error", graph_error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc()[-2000:])
            fatal = any(m in str(exc) for m in ("CUDA error", "out of memory", "DeviceLost", "device-side assert",
                                                "PhysX Internal CUDA error"))
        else:
            fatal = False
        finally:
            if recorder is not None:
                recorder.close()
            if raw is not None and raw in ep.frame_observers:
                ep.frame_observers.remove(raw)
            ep.frame_observers[:] = keep
        row["wall_s"] = round(time.time() - t0, 2)
        with rows_path.open("a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        if fatal:           # a dead GPU context: stop; the harness reruns the unreported seeds
            os._exit(3)
    os._exit(0)             # Isaac Sim's shutdown can hang; every row is on disk


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--task", required=True)
    pr.add_argument("--seed", type=int, required=True)
    pr.add_argument("--profile", default="hybrid")
    pf = sub.add_parser("preflight")
    pf.add_argument("--graph", required=True, type=Path)
    pf.add_argument("--profile", default="hybrid")
    pf.add_argument("--skills", default="")
    sh = sub.add_parser("show")
    sh.add_argument("--graph", required=True, type=Path)
    rn = sub.add_parser("run")
    rn.add_argument("--task", required=True)
    rn.add_argument("--graph", type=Path, required=True)
    rn.add_argument("--seeds", required=True)
    rn.add_argument("--indices", required=True)
    rn.add_argument("--out", required=True, type=Path)
    rn.add_argument("--horizon", type=int, default=0)
    rn.add_argument("--profile", default="hybrid")
    rn.add_argument("--skills", default="")
    rn.add_argument("--video-dir", default="")
    rn.add_argument("--actions-dir", default="")
    rn.add_argument("--raw-dir", default="")
    a = p.parse_args()
    ints = lambda s: [int(v) for v in s.split(",") if v.strip()]  # noqa: E731
    paths = lambda s: [v for v in s.split(",") if v.strip()]  # noqa: E731
    if a.command == "show":
        print(show(a.graph))
    elif a.command == "run":
        run(_load_task(a.task), a.graph, ints(a.seeds), ints(a.indices), a.out, a.horizon, a.profile,
            paths(a.skills), a.video_dir or None, a.actions_dir or None, a.raw_dir or None)
    elif a.command == "probe":
        try:
            result = probe(_load_task(a.task), a.seed, a.profile)
        except BaseException:  # noqa: BLE001
            traceback.print_exc()
            os._exit(1)
        print("\n" + json.dumps(result, default=str), flush=True)
        os._exit(0)
    else:
        print("\n" + json.dumps(preflight(a.graph, a.profile, paths(a.skills)), default=str))


if __name__ == "__main__":
    main()
