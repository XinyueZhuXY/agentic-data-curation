"""RoboTwin 2.0 (SAPIEN, aloha-agilex dual arm), run out of process under RoboTwin's own interpreter.

The environment is this repository's RoboTwin benchmark unchanged: `benchmarks/robotwin/rt_common.py` loads the task
class and its args (task_config demo_clean, aloha-agilex, four D435 cameras, CuRobo planner) and every scene is
set up the way the benchmark's collect.py sets up a demo. The GaP tools are RoboTwin's own privileged code API
(`connector.py`). Success is the task's own `check_success()`, read when the graph finishes (RoboTwin's privileged code
check reads it after `play_once`). The horizon is the task's evaluation step limit, counted in recorded frames.

sim_adapters.toml (all optional):

    [backends.robotwin]
    python = ".../bin/python"                  # RoboTwin's interpreter with GaP (default $ROBOTWIN_PYTHON, else GAP_PYTHON)
    bench_root = "<repo>/benchmarks/robotwin"  # the default
    devices = ["GPU-uuid", ...]                # one episode process per entry (repeat an entry for two)
    render_cap = 2                             # SAPIEN processes per GPU, counting every process on the host
    [backends.robotwin.env]                    # exported for every child (RoboTwin's env script)
    LD_LIBRARY_PATH = "..."  ...
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

from sim_adapters import profiles, site
from sim_adapters.backends.base import Record, SubprocessBackend
from sim_adapters.episodes import Job, audit_trace, run_jobs, runtime_trial

RUNTIME_FACTS = (
    "World frame: z up, the table top at z = 0.74 m; x runs from the left arm (x < 0) to the right arm "
    "(x > 0), y points away from the robot (both arm bases near y = -0.65). arm_id 0 = left arm, 1 = right arm; "
    "every robot.* tool that concerns one arm takes `arm_id`.",
    "Poses are world-frame `{position: {x,y,z}, rotation: {w,x,y,z}}` (a list [x,y,z,qw,qx,qy,qz] is accepted "
    "too). The pose motion tools take and `robot.get_ee_pose` returns is RoboTwin's end pose -- the frame its "
    "planner targets; its +x axis points out through the fingers. `robot.get_tcp_pose` is the gripper centre, "
    "0.12 m along that +x.",
    "Motion is RoboTwin's own: a pose target is planned by RoboTwin's CuRobo MotionGen (robot model only; it does "
    "not know the objects) and executed by the joint drives at 250 Hz, the same calls RoboTwin's scripted privileged code "
    "make. A failed plan raises an error and nothing moves. `robot.move_arms` moves both arms in one motion "
    "(each arm: an end pose, a gripper fraction, or nothing). Gripper fraction 1 = open, 0 = closed.",
    "A frame is one of RoboTwin's recording points: the start and end of every motion and every 15 physics steps "
    "(60 ms) inside it -- the frames a RoboTwin demonstration stores. Every motion tool returns the frames it "
    "used; the episode may record at most the task's frame limit (`robot.get_frame_count`).",
    "Cameras: head_camera, front_camera (fixed) and left_camera, right_camera (on the wrists), 320x240. Each "
    "frame of `robot.get_observation()` carries `rgb` (uint8 HxWx3), `depth` (float32 metres, 0 = no return), "
    "`intrinsics` (3x3 OpenCV), `pose` / `pose_mat` (camera-to-world, OpenCV axes: x right, y down, z forward).",
)


class RoboTwinBackend(SubprocessBackend):
    def __init__(self, task: Mapping[str, Any]):
        super().__init__(task)
        self.python = site.path("backends.robotwin.python", str(site.python()))
        self.bench_root = site.path("backends.robotwin.bench_root")
        self.devices = [str(d) for d in site.get("backends.robotwin.devices", site.gpus())]
        self.render_cap = int(site.get("backends.robotwin.render_cap", 2))
        self.cli = Path(__file__).resolve().parent / "runtime.py"
        self.cache = site.runs_root().parent / "probe_cache" / "robotwin"
        self._probe: dict[str, Any] | None = None

    def tool_allowed(self):
        """Vision: no sim.* tool at all (robot.*, motion.*, skill-bundle tools only). Privileged and hybrid: the
        read-only simulator tools."""
        if self.profile != "vision":
            return profiles.readonly_tool_allowed
        return lambda name: not name.startswith("sim.")

    def policy_surface(self) -> dict[str, Any]:
        surface = super().policy_surface()
        if self.profile == "vision":
            surface.update(
                allowed_sim_tools=[],
                forbidden_runtime_rule="every sim.* tool (none is registered); dynamic ctx.tool calls are rejected",
                observations=["RGB", "metric depth", "camera intrinsics", "camera-to-world extrinsics",
                              "proprioception (joint targets, gripper command, end pose of each arm)"],
                not_observable=["SAPIEN segmentation / actor masks", "object poses", "any simulator state"])
        return surface

    # --- subprocesses ----------------------------------------------------------------

    def environ(self, device: Any) -> dict[str, str]:
        env = dict(os.environ)
        for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        env.update({k: str(v) for k, v in (site.get("backends.robotwin.env", {}) or {}).items()})
        env.update(CUDA_VISIBLE_DEVICES=str(device), PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore")
        perception = site.get("backends.robotwin.perception_gpu", "")
        if perception and str(device) != str(perception):
            # the episode renders and plans on `device` (CUDA index 0); open-robot-skills perception servers
            # (Grounding DINO, SAM3) go to `perception` (CUDA index 1) -- e.g. a GPU unreliable for PyTorch models
            env.update(CUDA_VISIBLE_DEVICES=f"{device},{perception}", GAP_DINO_DEVICE="cuda:1",
                       GAP_SAM3_DEVICE="cuda:1")
        return env

    def _runtime(self, *arguments: str, timeout: float = 10800) -> Any:   # probe may wait for a GPU slot
        done = subprocess.run([str(self.python), str(self.cli), *arguments], cwd=str(self.cli.parent),
                              env=self.environ(self.devices[0]), capture_output=True, text=True, timeout=timeout)
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        if done.returncode != 0 or not lines:
            tail = "\n".join((done.stderr or done.stdout).splitlines()[-25:])
            raise RuntimeError(f"robotwin runtime {arguments[0]} failed ({done.returncode}):\n{tail}")
        return json.loads(lines[-1])

    def _task_file(self) -> Path:
        path = self.cache / f"{self.task['id']}__{self.profile}__task.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.task, default=str))
        return path

    def _skills(self) -> str:
        return ",".join(str(path) for path in profiles.skill_paths(self.task))

    # --- scenes ------------------------------------------------------------------------

    def scene_seeds(self, seeds: list[int]) -> list[int]:
        """Harness seed seed_start + i of a split -> the i-th RoboTwin seed of that split's scene list."""
        splits = self.task["evaluation"]["splits"]
        lists = self.task["environment"]["scene_seeds"]
        out = []
        for seed in seeds:
            for name, split in splits.items():
                start, n = int(split["seed_start"]), int(split["num_trials"])
                if start <= seed < start + n:
                    path = Path(str(lists[name]).replace("{bench_root}", str(self.bench_root)))
                    scene = json.loads(path.read_text())["seeds"]
                    if seed - start >= len(scene):
                        raise RuntimeError(f"{path} lists {len(scene)} scenes; seed {seed} needs {seed - start + 1}")
                    out.append(int(scene[seed - start]))
                    break
            else:
                raise RuntimeError(f"seed {seed} is in no split of {self.task['id']}")
        return out

    # --- what the agent is told --------------------------------------------------------

    def probe(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._probe is not None and not refresh:
            return self._probe
        path = self.cache / f"{self.task['id']}__{self.profile}.json"
        if path.is_file() and not refresh:
            self._probe = json.loads(path.read_text())
            return self._probe
        dev = self.task["evaluation"]["splits"]["development"]
        scene = self.scene_seeds([int(dev["seed_start"])])
        self._probe = self._runtime("probe", "--task", str(self._task_file()), "--seeds", str(scene[0]),
                                    "--profile", self.profile, "--bench-root", str(self.bench_root),
                                    "--render-cap", str(self.render_cap))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._probe, indent=2) + "\n")
        return self._probe

    def inspect(self, *, briefing_seeds: int, determinism_seeds: int
                ) -> tuple[Mapping[str, Any], dict[str, Any] | None]:
        self.probe(refresh=True)
        return self.state_schema(), (self.briefing() if briefing_seeds > 0 else None)

    def allowed_tools(self) -> dict[str, str]:
        tools = self.probe()["tools"]
        allowed = self.tool_allowed()
        return {name: text for name, text in tools.items() if allowed is None or allowed(name)}

    def state_schema(self) -> dict[str, Any]:
        env = self.task["environment"]
        return {"read_only": True, "benchmark": "RoboTwin 2.0", "task": env["env_name"],
                "frame": "world: z up, table top z = 0.74 m",
                "arms": {"0": "left (aloha-agilex, 6 joints + parallel gripper)", "1": "right"},
                "objects": list(env.get("objects") or []),
                "cameras": list(self.probe().get("cameras") or {}),
                "observation_tool": "robot.get_observation",
                "evaluator_state": "object poses (Actor attributes of the task) and both TCP poses, in each "
                                   "trial's evidence; never a policy input under the vision profile"}

    def vision_state_schema(self) -> dict[str, Any]:
        probe = self.probe()
        return {
            "read_only": True, "profile": "vision", "frame": "world: z up, table top z = 0.74 m",
            "observation_tool": "robot.get_observation",
            "cameras": {name: {"images.rgb": f"uint8 {shape['rgb']}", "images.depth": f"float32 metres {shape['depth']}",
                               "intrinsics": "float64 [3,3] OpenCV pinhole matrix",
                               "pose": "camera-to-world Se3Pose, OpenCV axes", "pose_mat": "float64 [4,4] T_world_cam"}
                        for name, shape in (probe.get("cameras") or {}).items()},
            "robot": {"arms[i].joint_state.positions": "6 joint targets (rad)",
                      "arms[i].gripper_fraction": "gripper command, 1 open .. 0 closed",
                      "arms[i].ee_pose": "end pose (the frame motion tools take), world frame"},
            "runtime_rule": ("Every task-relevant object pose must come from camera data. No sim.* tool is "
                             "registered."),
        }

    def briefing(self) -> dict[str, Any]:
        probe = self.probe()
        env = self.task["environment"]
        facts = probe.get("facts") or {}
        return {
            "task": self.task["id"], "environment": env["env_name"],
            "control": {
                "controller": "RoboTwin 2.0 joint drives (stiffness 1000, damping 200) at 250 Hz; arm motions are "
                              "planned by RoboTwin's CuRobo MotionGen and time-parameterized, gripper commands ramp "
                              "over 200 physics steps (+100 hold)",
                "law": (f"An episode may record at most {probe.get('frame_limit')} frames (RoboTwin's evaluation step "
                        f"limit for this task). A frame is 15 physics steps (60 ms of simulated time). An observation "
                        f"took {probe.get('seconds_per_observation')} s and a held frame "
                        f"{probe.get('seconds_per_held_frame')} s of wall clock."),
                "gripper": "Gripper (`robot.describe_gripper`): "
                           + json.dumps(facts.get("robot.describe_gripper") or {}, sort_keys=True, default=str),
            },
            "success": {"source": f"RoboTwin envs/{env['env_name']}.py: check_success()",
                        "predicate": env.get("success_text", ""),
                        "note": "Read once, when the graph has finished. An episode that records more frames than "
                                "the frame limit fails."},
            "graph_runtime": {
                "pose_contract": list(RUNTIME_FACTS) + ([
                    "Forbidden in the vision profile: every sim.* tool and dynamic ctx.tool calls; none is "
                    "registered, and the preflight rejects a graph that names one."] if self.profile == "vision" else [
                    f"{self.profile.capitalize()} profile: the cameras above plus the read-only sim.* tools "
                    "(sim_adapters/privileged_spec.py, and sim.get_object_joints) over the task's objects; they "
                    "never move anything."]),
                "tools": self.allowed_tools(),
                "checkpoints": ["Skill bundles register their own tools when the graph starts; the same profile "
                                "rule applies to them."],
            },
            "embodiment": {"note": "aloha-agilex: two 6-joint arms with parallel grippers, bases near y = -0.65.",
                           "arms": {k: v for k, v in facts.items() if k.startswith("robot.describe_arm")},
                           "workspace": facts.get("robot.describe_workspace")},
            "reset_distribution": {
                "num_seeds": "the task's own sampler (envs/<task>.py load_actors), every",
                "randomized": {name: {"kind": "withheld"} for name in env.get("randomized", [])},
                "note": env.get("reset_text", "")},
            "determinism": {**(probe.get("determinism") or {}),
                            "seeds": [(probe.get("determinism") or {}).get("seed")],
                            "implication": "Physics is deterministic; RoboTwin's CuRobo planner is not exactly "
                                           "(the same request can give slightly different paths run to run)."},
        }

    def runtime_notes(self, mode: str) -> str:
        return ("This task runs RoboTwin 2.0 (SAPIEN) out of process under RoboTwin's own interpreter -- its `gap` "
                "(graph-as-policy) is the runtime that executes your workflow. The robot.* tools are RoboTwin's own "
                "motion API (CuRobo planner, joint drives); every arm tool takes `arm_id` (0 = left, 1 = right). The "
                "rollout command starts the episodes for you, spreads them over the GPUs, and refuses every tool "
                "your profile withholds. Each trial's `final.metrics` gives the frames used and whether the task's "
                "check held at the end.")

    def action_spec(self) -> Mapping[str, Any]:
        return {"type": "joint_position", "shape": [14],
                "components": ["q_left(6)", "grip_left", "q_right(6)", "grip_right"],
                "note": "Graph mode only on this backend."}

    def default_workers(self) -> int:
        return len(self.devices)

    def default_dev_workers(self) -> int:
        return len(self.devices)

    def workers_note(self) -> str:
        return (f"- `--workers N` runs N episode processes in parallel (at most {len(self.devices)} here: the host "
                f"allows {self.render_cap} SAPIEN processes per GPU, counting everyone's; a process waits for a "
                f"free slot). One episode takes roughly 30-120 s of wall clock.\n")

    def rollout_env(self) -> str:
        # RoboTwin's variables (ROBOTWIN_ROOT, the CUDA and Vulkan paths), as setup/robotwin.sh wrote them
        env_file = Path(self.python).parent.parent.with_suffix(".env")
        return f'source "{env_file}"\n' if env_file.is_file() else ""

    def helper_scripts(self, workspace: Path) -> dict[str, str]:
        envs = " ".join(f"{k}={json.dumps(str(v))}" for k, v in (site.get("backends.robotwin.env", {}) or {}).items())
        return {
            "show_graph.sh": f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
exec env -u PYTHONPATH {envs} {self.python} {self.cli} show --graph "$ROOT/workflow"
""",
            "check_tools.sh": f"""#!/usr/bin/env bash
set -euo pipefail
exec env -u PYTHONPATH {envs} {self.python.parent / "gap"} check
""",
        }

    def graph_preflight(self, graph: Path) -> dict[str, Any]:
        return self._runtime("preflight", "--graph", str(Path(graph).resolve()), "--profile", self.profile,
                             "--skills", self._skills(), timeout=600)

    # --- episodes ------------------------------------------------------------------------

    def run_episodes(self, kind: str, artifact: Path, seeds: list[int], config: Mapping[str, Any],
                     record: Record) -> list[dict[str, Any]]:
        if kind != "graph":
            raise RuntimeError("the RoboTwin backend runs graphs only")
        artifact = Path(artifact).resolve()
        graph = artifact if artifact.is_dir() else artifact.parent
        root = Path(config["trace_dir"]).resolve() / "_robotwin"
        task_file = self._task_file()
        scene_of = dict(zip(seeds, self.scene_seeds(list(seeds))))
        index_of = {seed: index for index, seed in enumerate(seeds)}
        stamp = f"{str(config.get('run_key', ''))[:10]}_{time.strftime('%Y%m%d-%H%M%S')}"
        workers = max(1, min(int(config.get("workers") or 1), len(seeds), len(self.devices)))
        video = ["--video-dir", str(config["video_dir"])] if config.get("video_dir") else []

        def make_jobs(pending: list[int], attempt: int) -> list[Job]:
            jobs = []
            for index in range(workers):
                group = pending[index::workers]
                if not group:
                    continue
                name = f"{stamp}_a{attempt}_j{index}"
                command = [str(self.python), str(self.cli), "run", "--task", str(task_file), "--graph", str(graph),
                           "--seeds", ",".join(map(str, group)),
                           "--indices", ",".join(str(index_of[s]) for s in group),
                           "--scene-seeds", ",".join(str(scene_of[s]) for s in group),
                           "--out", str(root / name), "--horizon", str(int(config["horizon"])),
                           "--profile", self.profile, "--skills", self._skills(),
                           "--bench-root", str(self.bench_root), "--render-cap", str(self.render_cap), *video]

                def seed_of(row: Mapping[str, Any], last: bool = attempt > 0) -> int | None:
                    if row.get("close_kind") == "runner_error" and not last:
                        return None
                    return int(row.get("seed", -1))

                jobs.append(Job(seeds=group, command=command, cwd=self.cli.parent,
                                results=root / name / "episode_results.jsonl", log=root / f"{name}.log",
                                seed_of=seed_of))
            return jobs

        allowed = self.tool_allowed()

        def to_trial(seed: int, row: Mapping[str, Any], job: Job) -> dict[str, Any]:
            episode = f"{int(row['episode_id']):04d}"
            trace = job.results.parent / "traces" / episode
            video_path = Path(config["video_dir"]) / f"seed_{seed}.mp4" if config.get("video_dir") else None
            return runtime_trial(seed, row, kind=kind, trace=trace, evidence=job.results.parent / "evidence" / episode,
                                 config=config, violations=audit_trace(trace, allowed),
                                 final_extra={"metrics": row.get("metrics") or {}}, runner_row=job.results,
                                 video=video_path)

        return run_jobs(make_jobs, list(seeds), devices=self.devices[:workers], environ=self.environ,
                        to_trial=to_trial, record=record, kind=kind)
