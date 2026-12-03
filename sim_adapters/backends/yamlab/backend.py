"""SimScale PutPotOnCooktop (Isaac Sim 5.1 / Isaac Lab, bimanual YAM), run out of process under the SimScale GaP interpreter.

The environment is the benchmark's evaluation env (benchmarks/yamlab/yam_env.make_env, num_envs 1; `episode.py`):
SimScale's own evaluation mode (success check, 30 Hz joint-position control, cameras), one fixed pot + cooktop asset, no
domain randomization. A seed draws one scene from the task's own pose distribution. The GaP tools
(`connector.py`) move the arms with YAM kinematics from SimScale's robot USD and emit the policy's own 14-D joint actions;
success = the env's success flag on the frame the episode ends (both stages latched).

sim_adapters.toml (all optional):

    [backends.yamlab]
    python = ".../bin/python"                      # SimScale's Isaac Sim interpreter with GaP (default: GAP_PYTHON)
    devices = [0]                                  # GPU of each episode process (default: the visible GPUs)
    [backends.yamlab.env]                          # exported for every child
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
    "World frame: z up, table top at z = 0.7517 m. Both YAM arms stand at x = 0.2525 m, z = 0.76 m facing +x: the left "
    "arm (arm_id 0) at y = +0.305, the right arm (arm_id 1) at y = -0.305. The pot starts on the left half of the table "
    "(y > 0), the cooktop on the right half (y < 0).",
    "Poses are `{position: {x,y,z}, rotation: {w,x,y,z}}` (a list [x,y,z,qw,qx,qy,qz] is accepted too). The pose the "
    "motion tools take and `robot.get_ee_pose` reports is the arm's tool frame: link_6's orientation with its origin at "
    "the midpoint between the two open finger tips; the fingers point along the tool frame's +z axis.",
    "A frame is one 30 Hz control step of the evaluation: one absolute 14-D target (left arm 6 joints, left finger, "
    "right arm 6 joints, right finger), exactly the policy's action. Grippers are commanded as a fraction 1 = open .. "
    "0 = closed and ramp by 0.05 per frame; once the env detects a grasp it clamps further closing so the fingers do "
    "not crush the object. Every motion tool returns the frames it used; an episode may use at most the frame limit "
    "(`robot.get_frame_count`). The episode ends the moment the env terminates (success, or the pot or cooktop "
    "falls off the table); tools called after that raise and nothing moves.",
    "Arm motion: YAM kinematics (IK) from SimScale's own robot model; there is NO collision checker. `robot.go_to_pose` "
    "/ `robot.move_arms` interpolate in joint space from the current joints to an IK solution (smooth time law, peak "
    "`max_joint_step` rad per frame, default 0.03); `robot.move_linear` / `robot.move_linear_both` move the tool "
    "frame(s) along straight lines (IK per frame). A failed IK raises an error and nothing moves.",
    "Cameras: top (fixed above the table, looking down), left_wrist and right_wrist (on the wrists), 320x240 -- the "
    "policy's own images. Each camera of `robot.get_observation()` carries `rgb` (uint8 HxWx3), `depth` (float32 "
    "metres, distance to the image plane), `intrinsics` (3x3 OpenCV), `pose` / `pose_mat` (camera-to-world, OpenCV "
    "axes: x right, y down, z forward). The observation is the one the last frame produced.",
)


class YamlabBackend(SubprocessBackend):
    def __init__(self, task: Mapping[str, Any]):
        super().__init__(task)
        self.python = site.path("backends.yamlab.python", str(site.python()))
        self.devices = [str(d) for d in site.get("backends.yamlab.devices", site.gpus())]
        self.cli = Path(__file__).resolve().parent / "runtime.py"
        self.cache = site.runs_root().parent / "probe_cache" / "yamlab"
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
                              "proprioception (both arms' joints, gripper commands, ee poses, finger link positions)"],
                not_observable=["segmentation", "object poses", "object models / sizes", "contacts",
                                "any simulator state"])
        return surface

    # --- subprocesses ----------------------------------------------------------------
    def environ(self, device: Any) -> dict[str, str]:
        env = dict(os.environ)
        for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH", "CUDA_VISIBLE_DEVICES"):
            env.pop(key, None)
        env.update({k: str(v) for k, v in (site.get("backends.yamlab.env", {}) or {}).items()})
        ld = env.get("LD_LIBRARY_PATH_PREPEND", "")
        if ld:
            env["LD_LIBRARY_PATH"] = ld + ":" + env.get("LD_LIBRARY_PATH", "")
        env.update(CUDA_VISIBLE_DEVICES=str(device), PYTHONDONTWRITEBYTECODE="1", PYTHONWARNINGS="ignore",
                   OMNI_KIT_ACCEPT_EULA="YES", ACCEPT_EULA="Y", PYTHONNOUSERSITE="1")
        return env

    def _runtime(self, *arguments: str, timeout: float = 2400) -> Any:
        done = subprocess.run([str(self.python), str(self.cli), *arguments], cwd=str(self.cli.parent),
                              env=self.environ(self.devices[0]), capture_output=True, text=True, timeout=timeout)
        lines = [line for line in done.stdout.splitlines() if line.strip().startswith("{")]
        if done.returncode != 0 or not lines:
            tail = "\n".join((done.stderr or done.stdout).splitlines()[-25:])
            raise RuntimeError(f"yamlab runtime {arguments[0]} failed ({done.returncode}):\n{tail}")
        return json.loads(lines[-1])

    def _task_file(self) -> Path:
        path = self.cache / f"{self.task['id']}__{self.profile}__task.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.task, default=str))
        return path

    def _skills(self) -> str:
        return ",".join(str(path) for path in profiles.skill_paths(self.task))

    # --- what the agent is told --------------------------------------------------------
    def probe(self, *, refresh: bool = False) -> dict[str, Any]:
        if self._probe is not None and not refresh:
            return self._probe
        path = self.cache / f"{self.task['id']}__{self.profile}.json"
        if path.is_file() and not refresh:
            self._probe = json.loads(path.read_text())
            return self._probe
        dev = self.task["evaluation"]["splits"]["development"]
        self._probe = self._runtime("probe", "--task", str(self._task_file()), "--seed", str(int(dev["seed_start"])),
                                    "--profile", self.profile)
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
        return {"read_only": True, "benchmark": "SimScale (Isaac Sim 5.1 / Isaac Lab 2.3.2), bimanual YAM",
                "task": env.get("task_name", "PutPotOnCooktop-v0"), "frame": "world: z up, table top z = 0.7517 m",
                "robot": "two I2RT YAM arms (6 joints + parallel gripper each)",
                "objects": list(env.get("objects") or []),
                "cameras": list(self.probe().get("cameras") or {}),
                "observation_tool": "robot.get_observation",
                "evaluator_state": "pot and cooktop poses, pot lift, pot-cooktop xy offset, stage flags and hold counters, "
                                   "per-arm grasp detection, finger joints, the success flag, in each trial's evidence "
                                   "(steps.jsonl summaries); never a graph input under the vision profile"}

    def vision_state_schema(self) -> dict[str, Any]:
        probe = self.probe()
        return {
            "read_only": True, "profile": "vision", "frame": "world: z up, table top z = 0.7517 m",
            "observation_tool": "robot.get_observation",
            "cameras": {name: {"images.rgb": f"uint8 {shape['rgb']}", "images.depth": f"float32 metres {shape['depth']}",
                               "intrinsics": "float64 [3,3] OpenCV pinhole matrix",
                               "pose": "camera-to-world Se3Pose, OpenCV axes", "pose_mat": "float64 [4,4] T_world_cam"}
                        for name, shape in (probe.get("cameras") or {}).items()},
            "robot": {"arms[i].joint_state.positions": "6 arm joint angles (rad)",
                      "arms[i].gripper_fraction": "commanded gripper opening, 1 open .. 0 closed",
                      "arms[i].finger_opening": "measured finger opening, 1 open .. 0 closed",
                      "arms[i].ee_pose": "tool frame pose (the frame motion tools take), world"},
            "runtime_rule": ("Every task-relevant object pose must come from camera data. No sim.* tool is "
                             "registered."),
        }

    def briefing(self) -> dict[str, Any]:
        probe = self.probe()
        env = self.task["environment"]
        facts = probe.get("facts") or {}
        return {
            "task": self.task["id"], "environment": env.get("task_name", "PutPotOnCooktop-v0"),
            "control": {
                "controller": "SimScale's evaluation controller: absolute joint-position targets for both arms and the "
                              "finger joints (PD), 30 Hz frames (4 physics steps of 1/120 s each)",
                "law": (f"An episode may use at most {probe.get('frame_limit')} frames (180 s, the task's timeout). A frame "
                        f"took {probe.get('seconds_per_frame')} s of wall clock, an observation "
                        f"{probe.get('seconds_per_observation')} s, an IK check {probe.get('seconds_per_plan')} s; building "
                        f"the environment takes {probe.get('build_seconds')} s once per rollout job, loading a scene "
                        f"{probe.get('scene_load_seconds')} s."),
                "gripper": ("Grippers: " + json.dumps(facts.get("robot.describe_gripper")) + ". Workspace: "
                            + json.dumps(facts.get("robot.describe_workspace"))),
            },
            "embodiment": {
                "note": ("Two I2RT YAM arms. Limits below are the robot model's. " + " ".join(
                             f"{a['arm']} arm (arm_id {a['arm_id']}): base {json.dumps(a['base_pose'])}; {a['tool_frame']}."
                             for a in (facts.get("robot.describe_arm(0)"), facts.get("robot.describe_arm(1)"))
                             if isinstance(a, dict) and "arm" in a)),
                "robots": {a["arm"] + "_arm": {"model": a["model"],
                                               "joints": [{"name": n, "range_rad": lim}
                                                          for n, lim in zip(a["joint_names"], a["joint_limits"])],
                                               "rest_qpos": a["start_joints"]}
                           for a in (facts.get("robot.describe_arm(0)"), facts.get("robot.describe_arm(1)"))
                           if isinstance(a, dict) and "arm" in a},
            },
            "success": {"source": "SimScale PutPotOnCooktop evaluation-mode success check (put_pot_on_cooktop_manager.py), "
                                  "checked after every frame",
                        "predicate": env.get("success_text", ""),
                        "note": "Stage 1 (pick) must hold 8 consecutive frames, then stage 2 (place) 30 consecutive "
                                "frames; the episode ends (success) once both have latched. Reaching the frame limit "
                                "first, or the pot / cooktop falling below the table top, is a failure."},
            "graph_runtime": {
                "pose_contract": list(RUNTIME_FACTS) + ([
                    "Forbidden in the vision profile: every sim.* tool and dynamic ctx.tool calls; none is "
                    "registered, and the preflight rejects a graph that names one."] if self.profile == "vision" else [
                    f"{self.profile.capitalize()} profile: the cameras above plus the read-only sim.* tools "
                    "(sim_adapters/privileged_spec.py) over the task's objects; they never move anything."]),
                "tools": self.allowed_tools(),
                "checkpoints": ["Skill bundles register their own tools when the graph starts; the same profile "
                                "rule applies to them."],
            },
            "reset_distribution": {
                "num_seeds": "one scene per seed, drawn from the task's own pose distribution (task YAML)",
                "randomized": {name: {"kind": "withheld"} for name in env.get("randomized", [])},
                "note": env.get("reset_text", "")},
            "determinism": {**(probe.get("determinism") or {}),
                            "implication": "IK is deterministic; physics on the GPU is not guaranteed bit-exact."},
        }

    def runtime_notes(self, mode: str) -> str:
        return ("This task runs SimScale (Isaac Sim 5.1 / Isaac Lab) out of process under its own interpreter -- its `gap` "
                "(graph-as-policy) is the runtime that executes your workflow. Each rollout job builds the evaluation "
                "environment once (about a minute) and then runs its episodes one after another. The robot.* tools "
                "move the arms with YAM IK and emit the evaluation's own 30 Hz joint actions; every arm tool takes `arm_id` "
                "(0 = left, 1 = right). The rollout command spreads the episodes over the job slots and refuses every "
                "tool your profile withholds. Each trial's `final.metrics` gives the frames used, the success frame "
                "and an evaluator-only summary.")

    def action_spec(self) -> Mapping[str, Any]:
        return {"type": "yamlab_bimanual_yam_joint", "shape": [14],
                "components": ["left_arm(6)", "left_finger", "right_arm(6)", "right_finger"],
                "note": "Graph mode only on this backend."}

    def default_workers(self) -> int:
        return len(self.devices)

    def default_dev_workers(self) -> int:
        return len(self.devices)

    def workers_note(self) -> str:
        return (f"- `--workers N` runs N episode processes in parallel (at most {len(self.devices)} here). Each "
                f"process first builds the environment (~1 min), then runs its share of the episodes (one episode "
                f"takes well under a minute). Prefer several seeds per process over many processes with one seed.\n")

    def helper_scripts(self, workspace: Path) -> dict[str, str]:
        envs = " ".join(f"{k}={json.dumps(str(v))}" for k, v in (site.get("backends.yamlab.env", {}) or {}).items())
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
            raise RuntimeError("the SimScale backend runs graphs only")
        artifact = Path(artifact).resolve()
        graph = artifact if artifact.is_dir() else artifact.parent
        root = Path(config["trace_dir"]).resolve() / "_yamlab"
        task_file = self._task_file()
        index_of = {seed: index for index, seed in enumerate(seeds)}
        stamp = f"{str(config.get('run_key', ''))[:10]}_{time.strftime('%Y%m%d-%H%M%S')}"
        workers = max(1, min(int(config.get("workers") or 1), len(seeds), len(self.devices)))
        if len(seeds) >= 50 and not config.get("video_dir"):
            # sweeps use every episode slot; episodes are independent of the worker count
            workers = min(len(seeds), len(self.devices))
        video = ["--video-dir", str(config["video_dir"])] if config.get("video_dir") else []
        actions = ["--actions-dir", str(config["actions_dir"])] if config.get("actions_dir") else []
        if os.environ.get("YAM_RAW_DEMO_DIR"):      # demo collection: npz per success
            actions += ["--raw-dir", os.environ["YAM_RAW_DEMO_DIR"]]

        per_job = int(os.environ.get("YAM_EPISODES_PER_JOB", "40"))

        def make_jobs(pending: list[int], attempt: int) -> list[Job]:
            # At most YAM_EPISODES_PER_JOB episodes per Isaac Sim process (shorter jobs queue onto free devices; an
            # environment build costs ~1 min per job).
            n_jobs = max(workers, -(-len(pending) // max(1, per_job)))
            jobs = []
            for index in range(n_jobs):
                group = pending[index::n_jobs]
                if not group:
                    continue
                name = f"{stamp}_a{attempt}_j{index}"
                command = [str(self.python), str(self.cli), "run", "--task", str(task_file), "--graph", str(graph),
                           "--seeds", ",".join(map(str, group)),
                           "--indices", ",".join(str(index_of[s]) for s in group),
                           "--out", str(root / name), "--horizon", str(int(config.get("horizon") or 0)),
                           "--profile", self.profile, "--skills", self._skills(), *video, *actions]

                def seed_of(row: Mapping[str, Any], last: bool = attempt >= 3) -> int | None:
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

        # retries 3: an Isaac Sim worker that dies (Kit assertion) or is stopped by the runtime's watchdog leaves its
        # unreported seeds to the next attempt; a seed counts as a crash row only after every attempt failed
        return run_jobs(make_jobs, list(seeds), devices=self.devices[:workers], environ=self.environ,
                        to_trial=to_trial, record=record, kind=kind, retries=3)
