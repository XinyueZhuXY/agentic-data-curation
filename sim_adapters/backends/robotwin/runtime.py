"""The RoboTwin 2.0 backend's child process, executed by the RoboTwin interpreter (SAPIEN + CuRobo + GaP).

``sim_adapters/backends/robotwin/backend.py`` never imports SAPIEN; it runs this module under
``backends.robotwin.python`` and reads back JSON:

    probe      build one development scene, measure what the briefing needs
    preflight  validate a workflow with this runtime's GaP and hold its tool names to the profile
    show       render a workflow as text
    run        run graph episodes; one row per seed in <out>/episode_results.jsonl, GaP traces in
               <out>/traces/NNNN, step and script-log evidence in <out>/evidence/NNNN

Scenes. A harness seed is a scene index: seed `seed_start + i` of a split is the i-th seed of that split's
scene list (`--scene-seeds`, the RoboTwin seeds the official privileged code solves, built by the benchmark's
`code_check.py --make-named-split` -- the same filter RoboTwin's eval and the benchmark's held-out split apply).

At most `--render-cap` SAPIEN processes per GPU, counting every process on the host.
A child waits under a per-GPU file lock until its GPU has room before it imports SAPIEN.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Mapping

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from sim_adapters.evidence import LOGS_FILE, STEPS_FILE, ScriptLogs, StepLog  # noqa: E402
from sim_adapters.profiles import surface_violations  # noqa: E402


def tool_allowed(name: str) -> bool:
    """RoboTwin vision profile: robot.*, motion.* and skill-bundle tools; no sim.* tool at all (not even
    sim.apply_policy_action, as for every vision program)."""
    return not name.startswith("sim.")


# --- GPU gate ------------------------------------------------------------------

def _gpu_ids() -> dict[str, str]:
    """index -> UUID and UUID -> UUID for this host's GPUs (CUDA_VISIBLE_DEVICES may name either)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                             text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    ids: dict[str, str] = {}
    for line in out.splitlines():
        if "," in line:
            index, uuid = (v.strip() for v in line.split(",", 1))
            ids[index] = ids[uuid] = uuid
    return ids


def sapien_processes(gpu: str) -> int:
    """Processes on this host that have SAPIEN loaded and whose first CUDA_VISIBLE_DEVICES entry is `gpu`
    (index or UUID, either spelling counts)."""
    n = 0
    me = os.getpid()
    ids = _gpu_ids()
    gpu = ids.get(gpu, gpu)
    # only processes that hold a CUDA context on that GPU count (a process that imported sapien and is itself
    # still waiting for a slot holds none; counting it would deadlock collect.py workers)
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"],
                             capture_output=True, text=True, timeout=30).stdout
        on_gpu = {int(a.strip()) for a, b in (line.split(",", 1) for line in out.splitlines() if "," in line)
                  if b.strip() == gpu}
    except (OSError, subprocess.SubprocessError, ValueError):
        on_gpu = None
    for p in Path("/proc").iterdir():
        if not p.name.isdigit() or int(p.name) == me:
            continue
        if on_gpu is not None and int(p.name) not in on_gpu:
            continue
        try:
            if b"sapien" not in (p / "maps").read_bytes():
                continue
            env = (p / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        cvd = next((e.split(b"=", 1)[1].decode() for e in env if e.startswith(b"CUDA_VISIBLE_DEVICES=")), "")
        first = cvd.split(",")[0].strip()
        if first and ids.get(first, first) == gpu:
            n += 1
    return n


def gpu_free_mib(gpu: str) -> int | None:
    """Free memory of one GPU (index or UUID) in MiB, from nvidia-smi; None if unknown."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits", "-i", gpu],
                             capture_output=True, text=True, timeout=30).stdout.strip().splitlines()
        return int(out[0]) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def wait_for_gpu(cap: int, log=print) -> None:
    """Wait for a SAPIEN slot: fewer than `cap` SAPIEN processes on this GPU and, if RT_MIN_FREE_MIB is set (site
    backends.robotwin.env), at least that much free GPU memory (a GaP rollout worker grows to ~6 GB)."""
    gpu = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    min_free = int(os.environ.get("RT_MIN_FREE_MIB", "0") or 0)
    if cap <= 0 or not gpu:
        import sapien  # noqa: F401
        return
    lock = Path(os.environ.get("TMPDIR", "/tmp")) / f"robotwin_render_{gpu}.lock"
    # FIFO: every waiter holds a ticket; only the oldest live ticket may take a free slot (a plain lock lets an
    # unlucky waiter starve for hours)
    tickets = Path(os.environ.get("TMPDIR", "/tmp")) / f"robotwin_tickets_{gpu.split(',')[0].strip()}"
    tickets.mkdir(parents=True, exist_ok=True)
    mine = tickets / f"{time.time_ns()}_{os.getpid()}"
    mine.touch()

    def oldest_live() -> bool:
        live = []
        for t in sorted(tickets.iterdir()):
            try:
                pid = int(t.name.split("_")[1])
                os.kill(pid, 0)
                live.append(t)
            except (ValueError, IndexError, ProcessLookupError):
                t.unlink(missing_ok=True)
            except PermissionError:
                live.append(t)
        return bool(live) and live[0] == mine
    waited = 0
    while True:
        with open(lock, "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            try:
                first = gpu.split(",")[0].strip()
                free = gpu_free_mib(first) if min_free > 0 else None
                if oldest_live() and sapien_processes(gpu) < cap and (free is None or free >= min_free):
                    mine.unlink(missing_ok=True)
                    import sapien  # noqa: F401  (this process now counts)
                    if min_free > 0:
                        time.sleep(45)     # let it allocate before the next waiter reads free memory
                    return
            finally:
                fcntl.flock(fh, fcntl.LOCK_UN)
        if waited % 300 == 0:
            log(f"waiting for a SAPIEN slot on {gpu} ({sapien_processes(gpu)} running, cap {cap})")
        time.sleep(15)
        waited += 15


# --- building one episode ---------------------------------------------------------

def _load_task(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


def _cameras(task: Mapping[str, Any]) -> tuple[str, ...]:
    from sim_adapters.backends.robotwin.connector import CAMERAS
    profile = task.get("graph_profile") or {}
    values = (profile.get("cameras") if isinstance(profile, Mapping) else None) or \
        (task.get("environment") or {}).get("cameras")
    return tuple(values or CAMERAS)


def _episode(task: Mapping[str, Any], bench_root: str, horizon: int | None = None):
    from sim_adapters.backends.robotwin.episode import Episode
    env = task["environment"]
    return Episode(env["env_name"], bench_root, env.get("task_config", "demo_clean"), horizon=horizon,
                   check_every_frame=bool(env.get("check_success_every_frame")))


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
    if getattr(original, "_rt_guard", False):
        return

    def invoke(self: Any, name: str, ctx: Any | None = None, **kwargs: Any) -> Any:
        if not allowed(name):
            raise PermissionError(f"tool {name!r} is forbidden by the {profile} profile of this harness run")
        return original(self, name, ctx, **kwargs)
    invoke._rt_guard = True  # type: ignore[attr-defined]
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

def probe(task: Mapping[str, Any], seeds: list[int], profile: str, bench_root: str, cap: int) -> dict[str, Any]:
    import numpy as np
    wait_for_gpu(cap)
    from sim_adapters.backends.robotwin.connector import build
    t0 = time.time()
    ep = _episode(task, bench_root)
    ep.reset(seeds[0])
    build_s = time.time() - t0
    conn = build(ep, cameras=_cameras(task), privileged=(profile != "vision"))
    removed = _filter_tools(conn, profile)
    reg = conn.tool_registry
    tools = {name: (getattr(spec, "summary", "") or "") for name, spec in sorted(reg._tools.items())}
    facts: dict[str, Any] = {}
    for key, name, kwargs in (("robot.describe_arm", "robot.describe_arm", {}),
                              ("robot.describe_arm(arm_id=1)", "robot.describe_arm", {"arm_id": 1}),
                              ("robot.describe_gripper", "robot.describe_gripper", {}),
                              ("robot.describe_workspace", "robot.describe_workspace", {})):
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
    reg.invoke("robot.wait_steps", None, frames=10)
    frame_s = (time.time() - t) / 10
    # determinism: same seed twice, the same 10-frame hold
    states = []
    for _ in range(2):
        ep.reset(seeds[0])
        build(ep).tool_registry.invoke("robot.wait_steps", None, frames=10)
        states.append(ep.flat_state())
    det = float(np.max(np.abs(states[0] - states[1])))
    ep.close()
    return {"task": task["id"], "build_seconds": round(build_s, 2), "seconds_per_observation": round(obs_s, 3),
            "seconds_per_held_frame": round(frame_s, 4), "cameras": cams, "tools": tools, "removed_tools": removed,
            "facts": facts, "frame_limit": ep.horizon,
            "determinism": {"seed": seeds[0], "frames": 10, "max_state_difference": det,
                            "deterministic": bool(det < 1e-9)}}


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
    """Per-frame evidence (steps.jsonl) and, optionally, a head-camera video; a frame observer of the episode."""

    def __init__(self, ep: Any, evidence: Path, video: Path | None, camera: str = "head_camera", stride: int = 1):
        self.ep, self.log = ep, StepLog(evidence / STEPS_FILE)
        self.video, self.camera, self.stride, self.ff = video, camera, max(1, stride), None
        ep.frame_observers.append(self)
        self(ep.env, initial=True)

    def __call__(self, env: Any, initial: bool = False) -> None:
        try:
            r = env.robot
            action = list(r.get_left_arm_jointState()) + list(r.get_right_arm_jointState())
            summary = {k: v for k, v in self.ep.privileged().items() if k != "wall"}
            summary["native_success"] = bool(env.check_success())
            self.log.add(self.ep.frames, [float(v) for v in action], {}, summary)
            if self.video is not None and self.ep.frames % self.stride == 0:
                env._update_render()
                env.cameras.update_picture()
                img = env.cameras.get_rgb()[self.camera]["rgb"]
                if self.ff is None:
                    h, w = img.shape[:2]
                    self.video.parent.mkdir(parents=True, exist_ok=True)
                    self.ff = subprocess.Popen(
                        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                         "-video_size", f"{w}x{h}", "-framerate", "16", "-i", "-", "-pix_fmt", "yuv420p",
                         "-vcodec", "libx264", "-crf", "23", str(self.video)], stdin=subprocess.PIPE)
                self.ff.stdin.write(img.tobytes())
        except Exception as error:  # noqa: BLE001 - evidence must never end an episode
            self.log.add(self.ep.frames, [], {}, {"recorder_error": f"{type(error).__name__}: {error}"})

    def close(self) -> None:
        self.log.close()
        if self.ff is not None:
            self.ff.stdin.close()
            self.ff.wait()


def run(task: Mapping[str, Any], graph: Path, seeds: list[int], indices: list[int], scene_seeds: list[int],
        out: Path, horizon: int, profile: str, skills: list[str], bench_root: str, cap: int,
        video_dir: str | None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    rows_path = out / "episode_results.jsonl"
    wait_for_gpu(cap, log=lambda m: print(m, flush=True))
    import gap
    from sim_adapters.backends.robotwin.connector import build
    install_guard(profile)
    ep = _episode(task, bench_root, horizon)
    for seed, index, scene in zip(seeds, indices, scene_seeds):
        t0 = time.time()
        row: dict[str, Any] = {"episode_id": index, "seed": seed, "scene_seed": scene}
        recorder = None
        try:
            ep.reset(scene)
            conn = build(ep, cameras=_cameras(task), privileged=(profile != "vision"))
            removed = _filter_tools(conn, profile)
            video = Path(video_dir) / f"seed_{seed}.mp4" if video_dir else None
            recorder = Recorder(ep, out / "evidence" / f"{index:04d}", video)
            trace = out / "traces" / f"{index:04d}"
            graph_error, close = None, "graph finished"
            logs = ScriptLogs([graph, trace], out / "evidence" / f"{index:04d}" / LOGS_FILE).install()
            try:
                result = gap.execute(str(graph), conn, skills=skills or None, trace_dir=trace, checkpoints="warn")
                if getattr(result, "error", None) is not None:
                    graph_error = f"{type(result.error).__name__}: {result.error}"
                row["graph_exit_status"] = getattr(result, "exit_status", None)
            except Exception as exc:  # noqa: BLE001
                graph_error = f"{type(exc).__name__}: {exc}"
            finally:
                logs.remove()
            over = ep.frames > ep.horizon
            if over or (graph_error and "frame limit reached" in graph_error):
                close = "horizon"
            native = ep.success()
            row.update(success=bool(native and not over), episode_length=int(ep.frames), reward=float(native),
                       graph_error=graph_error, termination_reason=close, close_kind=close, removed_tools=removed,
                       metrics={"scene_seed": scene, "frames": int(ep.frames), "frame_limit": int(ep.horizon),
                                "native_success_at_end": bool(native), "over_frame_limit": bool(over),
                                "planner_failures": int(ep.plan_failures)})
        except Exception as exc:  # noqa: BLE001 - one bad seed must not stop the job
            row.update(success=False, episode_length=0, reward=0.0, termination_reason="runner_error",
                       close_kind="runner_error", graph_error=f"{type(exc).__name__}: {exc}",
                       traceback=traceback.format_exc()[-2000:])
            fatal = any(m in str(exc) for m in ("CUDA error", "out of memory", "DeviceLost", "device-side assert"))
        else:
            fatal = False
        finally:
            if recorder is not None:
                recorder.close()
        row["wall_s"] = round(time.time() - t0, 2)
        with rows_path.open("a") as fh:
            fh.write(json.dumps(row, default=float) + "\n")
        if fatal:           # a dead GPU context: stop; the harness reruns the unreported seeds
            sys.exit(3)
    ep.close()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--task", required=True)
    pr.add_argument("--seeds", required=True)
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
    rn.add_argument("--scene-seeds", required=True)
    rn.add_argument("--out", required=True, type=Path)
    rn.add_argument("--horizon", type=int, required=True)
    rn.add_argument("--profile", default="hybrid")
    rn.add_argument("--skills", default="")
    rn.add_argument("--video-dir", default="")
    for q in (pr, rn):
        q.add_argument("--bench-root", required=True)
        q.add_argument("--render-cap", type=int, default=2)
    a = p.parse_args()
    ints = lambda s: [int(v) for v in s.split(",") if v.strip()]  # noqa: E731
    paths = lambda s: [v for v in s.split(",") if v.strip()]  # noqa: E731
    if a.command == "show":
        print(show(a.graph))
    elif a.command == "run":
        run(_load_task(a.task), a.graph, ints(a.seeds), ints(a.indices), ints(a.scene_seeds), a.out, a.horizon,
            a.profile, paths(a.skills), a.bench_root, a.render_cap, a.video_dir or None)
    elif a.command == "probe":
        print("\n" + json.dumps(probe(_load_task(a.task), ints(a.seeds), a.profile, a.bench_root, a.render_cap),
                                default=str))
    else:
        print("\n" + json.dumps(preflight(a.graph, a.profile, paths(a.skills)), default=str))


if __name__ == "__main__":
    main()
