#!/usr/bin/env python3
"""Run the improvement agent on a setting, end to end (steps 2-4 of the paper).

    python scripts/improve.py --setting ID --gpus 0,1 [--work DIR] [--run-id ID]
        [--sim-python PY] [--policy-python PY] [--analysis-python PY]
        [--initial-program DIR]
        [--initial-data DIR --initial-run DIR | --make-initial [--initial-n N] [--initial-steps S]]
        [--demos N] [--train-steps S] [--submissions K] [--agent-hours H] [--model MODEL]
        [--agent claude|stub] [--host SSH_NAME] [--slots-per-gpu 1] [--cpus N] [--dry-run]

What it sets up (agent/README.md describes each piece):

  WORK/runs/RUN/            the run folder the job controller owns: code/ (a frozen copy of this repository), run.json
                            (agent/controller/runs/<setting>.json with this machine's interpreters and GPUs),
                            ledger.json (the budget), data/initial/ and runs/initial_s101/ (initial code data and initial policy)
  WORK/workspaces/RUN/      the agent's workspace: prompt.md (agent/prompt/fill.py), privileged_code/base/ (the initial privileged
                            code, privileged_code/<setting>/initial/), reference/, tools/fx + tools/fx.json,
                            tools/failure_analysis/ (failure analysis), results/
  WORK/control/RUN/         the driver's control folder (drive.env, transcripts, driver.log)

Job mode. By default every job runs on this machine: tools/fx calls the controller directly (fx.json `ssh` empty) and
a local scheduler (agent/controller/sched.py) starts queued jobs on --gpus. With --host, jobs run on that machine
over ssh instead: the run folder is copied there and the scheduler is started there (the agent still runs here).

Initial code data and initial policy. --initial-data / --initial-run take existing ones (e.g. the released ones from
scripts/download.py, columns initial_code); --make-initial collects --initial-n demonstrations from the initial
program and trains the policy for --initial-steps steps with scripts/collect.py and scripts/train.py (default: the
official demonstration count and training length, which takes as long as an official training).

Agent. --agent claude (default) launches agent/driver/drive.sh (Claude Code, resumed whenever a job ends) and returns;
follow it in WORK/control/RUN/driver.log. --agent stub runs one fixed cycle instead, to check the machinery without a
model: code check (2 scenes), collect 2 demonstrations, a short probe training, evaluation on 2 development scenes,
failure analysis, then STATE=DONE.

--dry-run prints every step and writes nothing.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.settings import SETTINGS  # noqa: E402

AGENT = ROOT / "agent"
CODE_EXCLUDE = (".git", "work", "__pycache__", "*.pyc", "downloads", "outputs",
                "/envs", "/third_party", "/data", "/runs", "/repro")   # environments and data stay where they are
GAP_ELSEWHERE = ("vabar", "robosimstudio")   # benchmarks whose programs run in RoboSimStudio's own GaP integration


def say(msg: str) -> None:
    print(msg, flush=True)


def run(cmd, dry: bool, cwd: Path = ROOT, env: dict | None = None) -> None:
    say("+ " + (cmd if isinstance(cmd, str) else shlex.join(map(str, cmd))))
    if not dry:
        subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd, check=True, env=env)


def setting_target(setting: str, heldout_n: int) -> int:
    """The held-out successes that end the run: TARGET of agent/prompt/tasks/<setting>.md, else all but one scene."""
    values = AGENT / "prompt" / "tasks" / f"{setting}.md"
    if values.exists():
        m = re.search(r"^## TARGET\s*\n+\s*(\d+)", values.read_text(), flags=re.M)
        if m:
            return int(m.group(1))
    return heldout_n - 1


def write_json(path: Path, value, dry: bool) -> None:
    say(f"+ write {path}")
    if not dry:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=1) + "\n")


def run_config(a, s: dict, run_root: Path) -> tuple[dict, dict]:
    tpl = json.loads((AGENT / "controller" / "runs" / f"{a.setting}.json").read_text())
    budget = tpl.pop("budget")
    sub = {"$SIM_PYTHON": a.sim_python, "$POLICY_PYTHON": a.policy_python, "$ANALYSIS_PYTHON": a.analysis_python}
    for k in ("python", "policy_python", "eval_python", "failure_analysis_python"):
        if tpl.get(k) in sub:
            tpl[k] = sub[tpl[k]]
    vis = tpl["task_meta"].get("visibility", {})
    if vis.get("python") in sub:
        vis["python"] = sub[vis["python"]]
    tpl.update(run_id=a.run_id, code=str(run_root / "code"), gpus=a.gpu_list)
    if s["bench"] not in GAP_ELSEWHERE:   # privileged code runs under the hybrid profile (sim_adapters/profiles.py)
        tpl.setdefault("graph_profile", "hybrid")
    if a.env_extra:
        tpl["env_extra"] = (tpl.get("env_extra", "") + " " + a.env_extra).strip()
    ledger = {"demos_used": 0, "demos_total": a.demos or budget["demos_total"],
              "steps_used": 0, "steps_total": a.train_steps or budget["steps_total"],
              "submissions_used": 0, "submissions_total": a.submissions or budget["submissions_total"],
              "collect_blocks": 0, "steps_per_training": budget["steps_per_training"]}
    return tpl, ledger


def fx_config(a, s: dict, run_cfg: dict, run_root: Path, ctrl: Path) -> dict:
    caps = run_cfg.get("caps", {})
    seeds = run_cfg.get("seeds", {})
    heldout = int(seeds.get("heldout", 2_000_000))
    return {"ssh": a.host or "", "root": str(run_root), "run_id": a.run_id, "control": str(ctrl),
            "bench": s["bench"], "task": s["task"], "arch": s["policy"],
            "code_markers": ["workflow/workflow.json", "program.py"],
            "collect_flags": caps.get("collect_flags", []), "eval_flags": caps.get("eval_flags", []),
            "check_seed0": int(seeds.get("check", 4_000_000)), "heldout_seeds": [heldout, heldout + 500],
            "failure_analysis_remote": bool(a.host), "analysis_python": a.analysis_python,
            "graph_profile": run_cfg.get("graph_profile", ""),
            "local_python": "" if a.host else a.sim_python,
            "local_collect": "" if a.host else str(run_root / "code" / "benchmarks" / s["bench"] / "collect.py")}


def write_stats(data: Path, python: str) -> None:
    """demo_stats.json of a demonstration folder, from which the tools read its size."""
    demos, stats = data / "demo.hdf5", data / "demo_stats.json"
    if not demos.exists() or stats.exists():
        return
    count = "import h5py, sys; d = h5py.File(sys.argv[1], 'r')['data']; print(*(len(d[k]['actions']) for k in d))"
    frames = [int(n) for n in subprocess.check_output([python, "-c", count, str(demos)], text=True).split()]
    write_json(stats, {"num_demos": len(frames), "num_frames": sum(frames)}, False)


def write_report(initial: Path, out: Path) -> None:
    """The report of initial code of the reader's own: its README.md, or a note that it has none."""
    readme = initial / "README.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(readme.read_text() if readme.exists() else
                   "# Initial privileged code\n\nThis code came without a report. `fx code-check base` measures its success.\n")


def build(a) -> dict:
    s = SETTINGS[a.setting]
    work = Path(a.work).resolve()
    run_root, ws, ctrl = work / "runs" / a.run_id, work / "workspaces" / a.run_id, work / "control" / a.run_id
    for p in (run_root, ws, ctrl):
        if p.exists() and not a.dry_run:
            raise SystemExit(f"{p} exists: choose another --run-id")
    initial = Path(a.initial_program).resolve() if a.initial_program else ROOT / "privileged_code" / a.setting / "initial"
    if not initial.is_dir():
        raise SystemExit(f"{initial}: no such privileged code folder; write the code with scripts/write_initial_code.py "
                         "(docs/new_tasks.md) or name a folder with --initial-program")
    run_cfg, ledger = run_config(a, s, run_root)
    say(f"== run folder {run_root}")
    excl = " ".join(f"--exclude {shlex.quote(e)}" for e in CODE_EXCLUDE)
    sub = ("jobs", "privileged_code", "data", "runs", "evals", "checks", "videos", "failure_analysis", "heldout", "tmp")
    run(["mkdir", "-p"] + [str(run_root / d) for d in sub], a.dry_run)
    run(f"rsync -a {excl} {shlex.quote(str(ROOT))}/ {shlex.quote(str(run_root / 'code'))}/", a.dry_run)
    write_json(run_root / "run.json", run_cfg, a.dry_run)
    write_json(run_root / "ledger.json", ledger, a.dry_run)
    run(["cp", "-r", str(initial), str(run_root / "privileged_code" / "base")], a.dry_run)
    # initial code data and initial policy
    data0, run0 = run_root / "data" / "initial", run_root / "runs" / "initial_s101"
    if a.make_initial:
        n = a.initial_n or run_cfg["task_meta"].get("train_episodes", 200)
        collect = [a.sim_python, "scripts/collect.py", "--setting", a.setting, "--out", str(data0),
                   "--program", str(initial), "--n", str(n),
                   "--noise", "0", "--workers", str(a.workers)]
        run(collect, a.dry_run, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu_list[0])))
        train = [a.policy_python, "scripts/train.py", "--setting", a.setting, "--data", str(data0), "--out", str(run0),
                 "--seed", "101"] + (["--steps", str(a.initial_steps)] if a.initial_steps else [])
        run(train, a.dry_run, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(a.gpu_list[0])))
    elif a.initial_data and a.initial_run:
        run(["cp", "-r", str(Path(a.initial_data).resolve()), str(data0)], a.dry_run)
        run(["cp", "-r", str(Path(a.initial_run).resolve()), str(run0)], a.dry_run)
    else:
        raise SystemExit("give --initial-data and --initial-run, or --make-initial")
    if not a.dry_run:
        write_stats(data0, a.sim_python)
    # workspace
    say(f"== workspace {ws}")
    run(["mkdir", "-p", str(ws / "privileged_code"), str(ws / "tools"), str(ws / "results"), str(ctrl)], a.dry_run)
    heldout_n = int(run_cfg.get("heldout_n", 200))
    target = a.target or setting_target(a.setting, heldout_n)
    released = ROOT / "privileged_code" / a.setting
    own_code = initial != released / "initial" or not (released / "final").is_dir()   # not the released initial code
    if own_code and not a.dry_run:
        write_report(initial, ws / "reference" / "privileged_code_README.md")
    run([sys.executable, str(AGENT / "prompt" / "fill.py"), a.setting, "--out", str(ws / "prompt.md"),
         *(["--own-code"] if own_code else []),
         "--set", f"AGENT_HOURS={a.agent_hours}", "--set", f"TARGET={target}"], a.dry_run,
        env=dict(os.environ, ANALYSIS_PYTHON=a.analysis_python, LOCAL_PYTHON=a.sim_python))
    run(["cp", "-r", str(initial), str(ws / "privileged_code" / "base")], a.dry_run)
    run(["cp", str(AGENT / "tools" / "fx"), str(ws / "tools" / "fx")], a.dry_run)
    fb = ws / "tools" / "failure_analysis"
    run(f"rsync -a --exclude __pycache__ --exclude tasks {shlex.quote(str(AGENT / 'failure_analysis'))}/ "
        f"{shlex.quote(str(fb))}/ && cp -r {shlex.quote(str(AGENT / 'failure_analysis' / 'tasks' / a.setting))}/. "
        f"{shlex.quote(str(fb))}/", a.dry_run)
    write_json(ws / "tools" / "fx.json", fx_config(a, s, run_cfg, run_root, ctrl), a.dry_run)
    drive_env = (f"TARGET={target}\nHELDOUT_N={heldout_n}\nMODEL={a.model}\nAGENT_HOURS={a.agent_hours}\n"
                 f"SAFETY_HOURS={a.safety_hours}\nWAKE_EVERY=7200\nMAX_TURNS=300\n"
                 f"CLAUDE_BIN={os.environ.get('CLAUDE_BIN', 'claude')}\n")
    say(f"+ write {ctrl / 'drive.env'}")
    if not a.dry_run:
        (ctrl / "drive.env").write_text(drive_env)
    run([sys.executable, str(AGENT / "driver" / "isolation.py"), str(ws)], a.dry_run)
    # remote mode: the run folder lives on the GPU machine
    if a.host:
        run(f"ssh {a.host} mkdir -p {shlex.quote(str(run_root.parent))} && "
            f"rsync -a {shlex.quote(str(run_root))}/ {a.host}:{shlex.quote(str(run_root))}/", a.dry_run)
    return {"run_root": run_root, "ws": ws, "ctrl": ctrl}


def start_scheduler(a, run_root: Path):
    sched = [sys.executable, str(run_root / "code" / "agent" / "controller" / "sched.py"), "--runs",
             str(run_root.parent), "--gpus", a.gpus, "--slots-per-gpu", str(a.slots_per_gpu), "--cpus", str(a.cpus),
             "--max-running-per-run", str(a.max_running)]
    log = run_root.parent / f"sched_{a.run_id}.log"
    if a.host:
        run(f"ssh {a.host} " + shlex.quote(f"nohup python3 {shlex.join(sched[1:])} > {log} 2>&1 &"), a.dry_run)
        return None
    say(f"+ (background) {shlex.join(sched)} > {log}")
    if a.dry_run:
        return None
    with open(log, "a") as f:
        return subprocess.Popen(sched, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def fx(ws: Path, *args: str, dry: bool = False) -> str:
    say("+ fx " + shlex.join(args))
    if dry:
        return ""
    p = subprocess.run([sys.executable, str(ws / "tools" / "fx"), *args], cwd=ws, capture_output=True, text=True)
    out = (p.stdout + p.stderr).strip()
    say("  " + out.replace("\n", "\n  ")[-1500:])
    if p.returncode:
        raise SystemExit(f"fx {args[0]} failed")
    return out


def wait_jobs(ws: Path, timeout_s: int) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        st = json.loads(subprocess.run([sys.executable, str(ws / "tools" / "fx"), "status", "--json"], cwd=ws,
                                       capture_output=True, text=True).stdout or "{}")
        running = [j for j in st.get("jobs", []) if j.get("status") in ("queued", "running")]
        if not running:
            return
        time.sleep(15)
    raise SystemExit("stub agent: jobs did not finish in time")


def stub_agent(a, ws: Path, ctrl: Path) -> None:
    """One fixed improvement cycle through the agent's own tool, without a model."""
    d = a.dry_run
    fx(ws, "code-check", "base", "--n", "2", dry=d)
    fx(ws, "collect", "base", "2", "stub_data", dry=d)
    d or wait_jobs(ws, 7200)
    fx(ws, "train", "stub_run", "--data", "stub_data", "--probe", "--steps", str(a.stub_steps), "--eval-n", "0", dry=d)
    d or wait_jobs(ws, 7200)
    fx(ws, "eval", "stub_eval", "stub_run", "last", "--n", "2", dry=d)
    d or wait_jobs(ws, 7200)
    fx(ws, "failure-analysis", "stub_fa", "--data", "stub_data", "--eval", "stub_eval", dry=d)
    if not d:
        t0 = time.time()
        while not list((ws / "results").glob("failure_analysis/stub_fa/FAILURE_ANALYSIS.md")) and time.time() - t0 < 3600:
            time.sleep(15)
        fx(ws, "status")
        (ws / "STATE").write_text("DONE\n")
        ok = (ws / "results" / "failure_analysis" / "stub_fa" / "FAILURE_ANALYSIS.md").exists()
        say(f"stub cycle {'complete' if ok else 'incomplete'}: {ws / 'results'}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--setting", required=True,   # the settings with a run configuration (agent/controller/runs/)
                   choices=sorted(s for s in SETTINGS if (AGENT / "controller" / "runs" / f"{s}.json").exists()))
    p.add_argument("--gpus", required=True, help="GPU ids for jobs, e.g. 0,1")
    p.add_argument("--work", default=str(ROOT / "work"), help="folder for runs/, workspaces/, control/")
    p.add_argument("--run-id", help="default: <setting>_<date>")
    p.add_argument("--sim-python", default=sys.executable, help="interpreter with the benchmark simulator and GaP")
    p.add_argument("--policy-python", default=None, help="interpreter with the policy code (default: --sim-python)")
    p.add_argument("--analysis-python", default=None, help="interpreter for failure analysis (default: --sim-python)")
    p.add_argument("--initial-program", help="initial privileged code folder (default: privileged_code/<setting>/initial)")
    p.add_argument("--initial-data", help="initial code data folder (scripts/collect.py output or a download)")
    p.add_argument("--initial-run", help="initial policy run folder (scripts/train.py output or a download)")
    p.add_argument("--make-initial", action="store_true", help="collect and train the initial code data and initial policy")
    p.add_argument("--initial-n", type=int, help="with --make-initial: demonstrations (default: the official count)")
    p.add_argument("--initial-steps", type=int, help="with --make-initial: training steps (default: the official)")
    p.add_argument("--demos", type=int, help="demonstration budget (default: the paper's)")
    p.add_argument("--train-steps", type=int, help="training-step budget (default: the paper's)")
    p.add_argument("--submissions", type=int, help="evaluation submissions (default: 3; multi-task 5)")
    p.add_argument("--agent-hours", type=float, default=10)
    p.add_argument("--safety-hours", type=float, default=168)
    p.add_argument("--target", type=int, help="held-out successes that end the run early (default: the setting's "
                   "TARGET in agent/prompt/tasks/<setting>.md, e.g. 199 of 200)")
    p.add_argument("--model", default=os.environ.get("MODEL", "claude-opus-5-5"))
    p.add_argument("--agent", choices=("claude", "stub"), default="claude")
    p.add_argument("--stub-steps", type=int, default=200, help="--agent stub: probe training length")
    p.add_argument("--host", help="run jobs on this ssh host instead of locally")
    p.add_argument("--env-extra", default="", help="extra environment for every job, e.g. 'LIBERO_ROOT=/opt/LIBERO'")
    p.add_argument("--slots-per-gpu", type=int, default=1)
    p.add_argument("--cpus", type=int, default=max(1, (os.cpu_count() or 8) // 2))
    p.add_argument("--max-running", type=int, default=2, help="jobs of this run running at once")
    p.add_argument("--workers", type=int, default=4, help="--make-initial: collection workers")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    a.gpu_list = [int(g) for g in a.gpus.split(",") if g.strip()]
    a.policy_python = a.policy_python or a.sim_python
    a.analysis_python = a.analysis_python or a.sim_python
    a.run_id = a.run_id or f"{a.setting}_{datetime.datetime.now():%m%d_%H%M}"
    paths = build(a)
    sched = start_scheduler(a, paths["run_root"])
    if a.agent == "stub":
        try:
            stub_agent(a, paths["ws"], paths["ctrl"])
        finally:
            if sched is not None:   # the scheduler this stub cycle started
                sched.terminate()
        return 0
    drive = ["bash", str(AGENT / "driver" / "drive.sh"), str(paths["ws"]), str(paths["ctrl"])]
    log = paths["ctrl"] / "drive.out"
    say(f"+ (background) {shlex.join(drive)} > {log}")
    if a.dry_run:
        return 0
    if shutil.which(os.environ.get("CLAUDE_BIN", "claude")) is None:
        raise SystemExit("the Claude Code CLI (claude) is not installed; set CLAUDE_BIN or use --agent stub")
    # the initial policy's failure analysis, which the prompt tells the agent to read first
    subprocess.Popen([sys.executable, str(AGENT / "driver" / "initial_failure_analysis.py"), str(paths["ws"])],
                     cwd=paths["ws"], start_new_session=True,
                     stdout=open(paths["ctrl"] / "initial_fa.log", "w"), stderr=subprocess.STDOUT)
    subprocess.Popen(drive, cwd=paths["ws"], start_new_session=True, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    say(f"agent started; follow {paths['ctrl'] / 'driver.log'}; stop it by writing DONE to {paths['ws'] / 'STATE'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
