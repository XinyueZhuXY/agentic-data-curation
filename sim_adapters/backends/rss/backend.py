"""RoboSimStudio-native tasks, run out of process on RSS's CPU MuJoCo with its GL renderer.

The task is RSS's own: a task directory (``.task`` documents plus the Python that registers their robot,
assets, cameras and samplers) under a task root, e.g. ``benchmarks/robosimstudio/twin_tasks/tape_v3_real``. Nothing here knows any
one task: the scene, the arms, the cameras, the tools and the success predicate (the document's ``:goal``)
are all read from the task by the child process (``runtime.py probe``) and cached. Episodes run under
``backends.rss.python`` ($ROBOSIMSTUDIO_PYTHON: RoboSimStudio with GaP installed), one subprocess per worker, through the
shared ``episodes.run_jobs``; each episode is ``robosimstudio_bench.Env`` on the CPU, RSS's ``GapEnvFacade``
and ``make_connector``, extended in ``episode.py`` to the env contract every backend gives GaP.

Task fields this backend reads beyond the base schema:
  environment.rss = {root, task}     root: an RSS task root (absolute, or relative to this repository);
                                     task: the RSS task id, "<suite>/<variant>"
  environment.cameras = [names]      the cameras a vision policy gets (default: every camera of the task)
  environment.reference = path       optional; copied into the workspace as randomization.md
  environment.devices = [gpu ids]    (default: sim_adapters.toml [gpus] devices); the GL renderer's GPU
  environment.slots_per_gpu = N      episode processes per GPU (physics is CPU-bound)
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Mapping

from sim_adapters import profiles, site
from sim_adapters.backends.base import Record, SubprocessBackend
from sim_adapters.episodes import Job, audit_trace, run_jobs, runtime_trial


class RssBackend(SubprocessBackend):
    # Everything but a TCP offset; see perception.py.
    perception_support = frozenset({"segmentation", "joint_encoders", "base_pose"})

    def __init__(self, task: Mapping[str, Any]):
        super().__init__(task)
        self.python = site.path("backends.rss.python", os.environ.get("ROBOSIMSTUDIO_PYTHON") or str(site.python()))
        self.package_root = site.REPO_ROOT
        self.cli = Path(__file__).resolve().parent / "runtime.py"
        env = task.get("environment") or {}
        spec = env.get("rss") or {}
        if not spec.get("root") or not spec.get("task"):
            raise ValueError("environment.rss needs {root, task}: an RSS task root and a task id '<suite>/<variant>'")
        devices = [int(d) for d in env.get("devices") or site.gpus()]
        self.devices = devices * max(1, int(env.get("slots_per_gpu", 1)))
        self.cache = site.runs_root().parent / "probe_cache" / "rss"
        self.reference = env.get("reference") or ""
        self._probe: dict[str, Any] | None = None

    # --- subprocesses ------------------------------------------------------------

    def environ(self, device: int) -> dict[str, str]:
        env = dict(os.environ)
        for key in ("VIRTUAL_ENV", "PYTHONHOME", "PYTHONPATH"):
            env.pop(key, None)
        env.update(CUDA_VISIBLE_DEVICES=str(device), MUJOCO_GL="egl", PYTHONDONTWRITEBYTECODE="1",
                   JAX_PLATFORMS="cpu", PYTHONPATH=str(site.REPO_ROOT), OMP_NUM_THREADS="1")
        cache = site.get("backends.rss.cache", "")
        if cache:
            env.setdefault("TMPDIR", str(Path(cache) / "tmp"))
            env.setdefault("WARP_CACHE_PATH", str(Path(cache) / "warp"))
        return env

    def _runtime(self, *arguments: str, timeout: float = 1800) -> Any:
        if not self.python.is_file():
            raise RuntimeError(f"RoboSimStudio interpreter not found: {self.python}")
        done = subprocess.run([str(self.python), str(self.cli), *arguments], cwd=self.package_root,
                              env=self.environ(self.devices[0]), capture_output=True, text=True, timeout=timeout)
        lines = [line for line in done.stdout.splitlines() if line.strip()]
        if done.returncode != 0 or not lines:
            tail = "\n".join((done.stderr or done.stdout).splitlines()[-25:])
            raise RuntimeError(f"rss runtime {arguments[0]} failed ({done.returncode}):\n{tail}")
        return json.loads(lines[-1])

    def _task_file(self) -> Path:
        path = self.cache / f"{self.task['id']}__{self.profile}__task.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.task, default=str))
        return path

    def _skills(self) -> str:
        return ",".join(str(path) for path in profiles.skill_paths(self.task))

    # --- what the agent is told ------------------------------------------------------

    def probe(self, *, refresh: bool = False, count: int = 8) -> dict[str, Any]:
        if self._probe is not None and not refresh:
            return self._probe
        path = self.cache / f"{self.task['id']}__{self.profile}.json"
        if path.is_file() and not refresh:
            self._probe = json.loads(path.read_text())
            return self._probe
        development = self.task["evaluation"]["splits"]["development"]
        seeds = range(development["seed_start"],
                      development["seed_start"] + max(1, min(count, development["num_trials"])))
        self._probe = self._runtime("probe", "--task", str(self._task_file()),
                                    "--seeds", ",".join(map(str, seeds)), "--profile", self.profile)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self._probe, indent=2) + "\n")
        return self._probe

    def inspect(self, *, briefing_seeds: int, determinism_seeds: int
                ) -> tuple[Mapping[str, Any], dict[str, Any] | None]:
        self.probe(refresh=True, count=max(1, min(int(briefing_seeds) or 1, 8)))
        return self.state_schema(), (self.briefing() if briefing_seeds > 0 else None)

    def allowed_tools(self) -> dict[str, str]:
        tools = self.probe()["tools"]
        allowed = self.tool_allowed()
        return {name: text for name, text in tools.items() if allowed is None or allowed(name)}

    def _arms(self) -> dict[str, str]:
        return {str(i): f"{name} arm" for i, name in enumerate(self.probe().get("arms") or [])}

    def _robot_keys(self) -> dict[str, str]:
        out = {}
        for i, name in enumerate(self.probe().get("arms") or []):
            out[f"robot_joint_pos_{i}"] = f"{name} arm joints (6) plus gripper opening (1 open)"
            out[f"robot_cartesian_pos_{i}"] = f"{name} TCP [x,y,z,qw,qx,qy,qz] plus gripper opening"
        return out

    def state_schema(self) -> dict[str, Any]:
        probe = self.probe()
        return {
            "read_only": True, "benchmark": f"RoboSimStudio {probe.get('rss_task')}", "frame": "world (RSS task frame)",
            "arms": self._arms(), "objects": probe.get("objects"), "fixtures": probe.get("fixtures"),
            "cameras": list(probe.get("cameras") or {}),
            "observation_tool": "robot.get_observation",
            "code_policy": {
                "observation": "proprioception: " + ", ".join(self._robot_keys()),
                "state": "bodies: every task object -> [x,y,z,qw,qx,qy,qz] in the world frame; proprio: as the "
                         "observation; time_step",
            },
        }

    def vision_state_schema(self) -> dict[str, Any]:
        probe = self.probe()
        return {
            "read_only": True, "profile": "vision", "frame": "world (RSS task frame)",
            "observation_tool": "robot.get_observation",
            "cameras": {name: {"images.rgb": f"uint8 {shape['rgb']}",
                               "images.depth": f"float32 metres {shape['depth']} (0 = no return)",
                               "intrinsics": "float64 [3,3] pinhole matrix",
                               "pose": "[x,y,z,qw,qx,qy,qz] camera pose, OpenCV axes",
                               "pose_mat": "float64 [4,4] T_world_cam, OpenCV axes"}
                        for name, shape in (probe.get("cameras") or {}).items()
                        if name in (profiles.cameras(self.task) or list(probe.get("cameras") or {}))},
            "robot": self._robot_keys(),
            "runtime_rule": ("Every task-relevant object and fixture pose must come from camera data. "
                             "No privileged sim.* tool is registered; only sim.apply_policy_action."),
        }

    def briefing(self) -> dict[str, Any]:
        probe = self.probe()
        facts = probe.get("facts") or {}
        horizon = self.task["evaluation"]["splits"]["development"]["horizon"]
        hz = float(probe.get("control_hz") or 50.0)
        reset: dict[str, Any] = {"num_seeds": (probe.get("reset_distribution") or {}).get("seeds_measured"),
                                 "note": "Each seed is one episode of the task's own sampler."}
        if self.reference:
            reset["note"] += " What varies and by how much is in randomization.md in this workspace."
        if self.profile == "vision":
            reset["note"] += (" The values of a given episode are withheld: under the vision profile every pose is "
                              "measured from the cameras on each episode.")
        else:
            reset["layouts"] = (probe.get("reset_distribution") or {}).get("layouts")
        return {
            "task": self.task["id"], "environment": self.task["environment"]["env_name"],
            "control": {
                "controller": f"absolute joint-position targets per arm at {hz:g} Hz; graph tools produce the motion",
                "law": (f"An episode is at most {horizon} control steps ({horizon / hz:.0f} s); after the graph "
                        f"finishes the scene runs on (arms holding) for up to 100 steps and is then scored. Time "
                        f"moves only when the policy moves the robot. An idle step took "
                        f"{probe.get('seconds_per_idle_step')} s and an observation "
                        f"{probe.get('seconds_per_observation')} s of wall clock."),
                "gripper": "Gripper (`robot.describe_gripper`): "
                           + json.dumps(facts.get("robot.describe_gripper") or {}, sort_keys=True, default=str),
            },
            "success": {
                "source": f"RoboSimStudio task {probe.get('rss_task')} (its document's :goal)",
                "predicate": probe.get("instruction") or "",
                "document": probe.get("document") or "",
                "note": "Only the document's :goal scores. `success_detail` lists every measured term of it.",
            },
            "graph_runtime": {
                "pose_contract": [
                    "Poses from GaP tools are world-frame `{position: {x,y,z}, rotation: {w,x,y,z}}`. Camera `pose` "
                    "is [x,y,z,qw,qx,qy,qz] and `pose_mat` is T_world_cam with OpenCV axes (x right, y down, z "
                    "forward); `intrinsics` is the 3x3 pinhole matrix of that camera's image.",
                    "Arms by `arm_id`: " + ", ".join(f"{k} = {v}" for k, v in self._arms().items()) + ".",
                    "Gripper fraction: 1.0 open, 0.0 closed.",
                    "Planner: " + json.dumps(facts.get("motion.describe_planner") or {}, sort_keys=True, default=str),
                    "Forbidden in the vision profile: every sim.* tool except sim.apply_policy_action, and "
                    "dynamic ctx.tool calls. Calls are refused at runtime and rejected by the preflight.",
                ],
                "tools": self.allowed_tools(),
                "checkpoints": ["Skill bundles register their own tools when the graph starts; the same "
                                "profile rule applies to them."],
            },
            "embodiment": {"arms": {key: value for key, value in facts.items() if key.startswith("robot.describe_arm")},
                           "physics": probe.get("physics")},
            "reset_distribution": reset,
            "determinism": {**(probe.get("determinism") or {}),
                            "seeds": [(probe.get("determinism") or {}).get("seed")],
                            "implication": "Same seed and same commands give the same episode."},
        }

    def runtime_notes(self, mode: str) -> str:
        probe = self.probe()
        return (
            f"This task is a RoboSimStudio task ({probe.get('rss_task')}), simulated by RoboSimStudio on the CPU "
            "(MuJoCo's C library) and drawn by its OpenGL renderer, out of process under its own interpreter -- "
            "its `gap` (graph-as-policy) is the runtime that executes your workflow, and RoboSimStudio's IK and "
            "motion tools move the arms (every motion tool takes `arm_id`). The rollout command below starts the "
            "episodes for you, runs them in parallel, and refuses every tool your profile withholds. Each trial's "
            "`final.metrics.success_detail` gives every measured term of the task's goal, and "
            "`final.metrics.layout` the objects' start poses that seed drew (evaluator view, for splitting your "
            "results; never graph input)."
            + (" What the episodes randomize is in `randomization.md`." if self.reference else "")
        )

    def write_extra(self, workspace: Path) -> list[str]:
        """Files beside the prompt: the randomization reference."""
        if not self.reference:
            return []
        path = Path(self.reference) if Path(self.reference).is_absolute() else site.REPO_ROOT / self.reference
        shutil.copy2(path, workspace / "randomization.md")
        return ["randomization.md"]

    def action_spec(self) -> Mapping[str, Any]:
        hz = float(self.probe().get("control_hz") or 50.0)
        return {"type": "joint_position", "control_mode": f"absolute joint-position targets, {hz:g} Hz",
                "shape": [14], "components": ["q_arm0(6)", "grip_arm0", "q_arm1(6)", "grip_arm1"],
                "arms": self._arms(), "note": "Gripper fraction 1.0 = open, 0.0 = closed."}

    def default_workers(self) -> int:
        return len(self.devices)

    def default_dev_workers(self) -> int:
        return len(self.devices)

    def workers_note(self) -> str:
        return ("- `--workers N` runs N episode processes in parallel, spread over the GPUs; physics is CPU MuJoCo "
                "and only observations render. Choose N from what the machine has free right now (`nproc`, `uptime`, "
                "`nvidia-smi`); `./rollout_dev.sh` passes extra flags through, e.g. "
                "`./rollout_dev.sh 20 --workers 10`.\n")

    def helper_scripts(self, workspace: Path) -> dict[str, str]:
        return {
            "show_graph.sh": f"""#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd {self.package_root}
exec {self.python} {self.cli} show --graph "$ROOT/workflow"
""",
            "check_tools.sh": f"""#!/usr/bin/env bash
set -euo pipefail
exec {self.python.parent / "gap"} check
""",
        }

    def graph_preflight(self, graph: Path) -> dict[str, Any]:
        return self._runtime("preflight", "--graph", str(Path(graph).resolve()), "--profile", self.profile,
                             "--skills", self._skills(), timeout=600)

    # --- episodes ----------------------------------------------------------------

    def run_episodes(self, kind: str, artifact: Path, seeds: list[int], config: Mapping[str, Any],
                     record: Record) -> list[dict[str, Any]]:
        artifact = Path(artifact).resolve()
        if kind == "graph":
            source = ["--graph", str(artifact if artifact.is_dir() else artifact.parent)]
        else:
            source = ["--policy", str(artifact)]
        root = Path(config["trace_dir"]).resolve() / "_rss"
        task_file = self._task_file()
        preset = config.get("perception_perturbation") or {}
        perception = json.dumps(preset) if preset else ""
        draws = ""
        if perception and config.get("perception_hidden"):
            from sim_adapters.perturb import draws_path
            draws = str(draws_path(self.task))
            Path(draws).parent.mkdir(parents=True, exist_ok=True)
        video: list[str] = []
        if config.get("video_dir"):
            # a task camera or one of runtime.VIDEO_VIEWS; anything else falls back to the overview
            video = ["--video-dir", str(config["video_dir"]), "--video-camera", config["camera"],
                     "--video-stride", str(config["video_stride"]),
                     "--video-size", f"{config['width']}x{config['height']}"]
        index_of = {seed: index for index, seed in enumerate(seeds)}
        stamp = f"{str(config.get('run_key', ''))[:10]}_{time.strftime('%Y%m%d-%H%M%S')}"
        workers = max(1, min(int(config.get("workers") or 1), len(seeds)))

        def make_jobs(pending: list[int], attempt: int) -> list[Job]:
            jobs = []
            for index in range(workers):
                group = pending[index::workers]
                if not group:
                    continue
                name = f"{stamp}_a{attempt}_j{index}"
                command = [str(self.python), str(self.cli), "run", "--task", str(task_file),
                           *source, "--seeds", ",".join(map(str, group)),
                           "--indices", ",".join(str(index_of[seed]) for seed in group),
                           "--out", str(root / name), "--horizon", str(int(config["horizon"])),
                           "--profile", self.profile, "--perception", perception, "--draws", draws,
                           "--skills", self._skills(), *video]

                def seed_of(row: Mapping[str, Any], last: bool = attempt > 0) -> int | None:
                    # A runner error on the first attempt is retried rather than recorded.
                    if row.get("close_kind") == "runner_error" and not last:
                        return None
                    return int(row.get("seed", -1))

                jobs.append(Job(seeds=group, command=command, cwd=self.package_root,
                                results=root / name / "episode_results.jsonl", log=root / f"{name}.log",
                                seed_of=seed_of))
            return jobs

        allowed = self.tool_allowed()

        def to_trial(seed: int, row: Mapping[str, Any], job: Job) -> dict[str, Any]:
            episode = f"{int(row['episode_id']):04d}"
            trace = job.results.parent / "traces" / episode if kind == "graph" else None
            video_path = Path(config["video_dir"]) / f"seed_{seed}.mp4" if config.get("video_dir") else None
            return runtime_trial(seed, row, kind=kind, trace=trace, evidence=job.results.parent / "evidence" / episode,
                                 config=config, violations=audit_trace(trace, allowed),
                                 final_extra={"metrics": row.get("metrics") or {}}, runner_row=job.results,
                                 video=video_path)

        return run_jobs(make_jobs, list(seeds), devices=self.devices[:workers] or self.devices,
                        environ=self.environ, to_trial=to_trial, record=record, kind=kind)
