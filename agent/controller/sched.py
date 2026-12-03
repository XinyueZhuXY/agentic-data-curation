#!/usr/bin/env python3
"""One scheduler per GPU machine: starts the queued jobs of every agent run under RUNS when GPU slots and CPUs are free.

    sched.py --runs DIR --gpus 0,1 --slots-per-gpu 4 --cpus 40 [--max-running-per-run 4] [--render-cap N] [--once]

A run is a folder RUNS/<run>/ with run.json; a run with a STOPPED file gets no new jobs. Each job.json carries
`resources` {slots, cpus} (ctl.py): slots = GPU slots on one GPU (-1 = a whole GPU, -2 = half of one, 0 = none:
the job still gets a GPU index for EGL rendering, on the least loaded GPU). Small jobs pack several per GPU
(BC-RNN trainings take one slot each). Jobs start oldest first across runs; a job that does not fit is skipped
(later, smaller jobs may start), except that once the oldest waiting job has waited 30 min nothing may jump it on
its GPUs. A job held back only by CPUs for 10 min starts with the CPUs that are free. A run may hold at most
--max-running-per-run running jobs. When a job's process ends, the run's own ctl.py (`ctl.py --root RUN finish JOB`)
records the result and refunds what was not used. Never kills anything: kills go through ctl.py kill.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import time
from pathlib import Path

RESERVE_AFTER = 1800        # s after which the oldest waiting job reserves its GPUs
CPU_SQUEEZE_AFTER = 600     # s a job may wait for CPUs alone (GPU slot free) before it starts with what is free
CPU_SQUEEZE_MIN = 4         # fewest CPUs such a job is started with


def read(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[-1].split()[0] != "Z"
    except OSError:
        return False


def reap() -> None:
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if pid == 0:
            return


def slots_of(job: dict, per_gpu: int) -> int:
    s = int((job.get("resources") or {}).get("slots", 1))
    return per_gpu if s == -1 else max(1, per_gpu // 2) if s == -2 else min(s, per_gpu)


def ctl(run: Path, *args: str) -> str:
    p = subprocess.run(["python3", str(run / "code/agent/controller/ctl.py"), "--root", str(run), *args],
                       capture_output=True, text=True)
    return (p.stdout + p.stderr).strip()


class Lock:
    def __init__(self, run: Path):
        self.path = run / "lock"

    def __enter__(self):
        self.f = open(self.path, "w")
        fcntl.flock(self.f, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        self.f.close()


def renderers_per_gpu(a) -> dict[int, int]:
    """SAPIEN renderer processes per GPU on this machine, whoever started them: every process that has SAPIEN loaded
    (/proc/<pid>/maps), placed by its CUDA_VISIBLE_DEVICES (index or UUID)."""
    uuid_to_index = {str(v): k for k, v in a.gpu_env.items()}
    out: dict[int, int] = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if b"sapien" not in (p / "maps").read_bytes():
                continue
            env = (p / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        cvd = next((e.split(b"=", 1)[1].decode() for e in env if e.startswith(b"CUDA_VISIBLE_DEVICES=")), "")
        first = cvd.split(",")[0] if cvd else ""
        g = uuid_to_index.get(first, int(first) if first.isdigit() else None)
        if g is not None:
            out[g] = out.get(g, 0) + 1
    return out


def tick(a) -> None:
    reap()
    runs = [r for r in sorted(Path(a.runs).iterdir()) if (r / "run.json").exists()]
    used = {g: 0 for g in a.gpus}
    cpus = 0
    running_per_run: dict[Path, int] = {}
    queued: list[tuple[float, Path, dict]] = []
    for run in runs:
        for jf in sorted((run / "jobs").glob("*/job.json")):
            job = read(jf)
            if not job:
                continue
            if job["status"] == "running":
                if (jf.parent / "exitcode").exists() or not alive(int(job.get("pid", 0) or 0)):
                    print(f"{time.strftime('%F %T')} {run.name} {job['id']} ended: {ctl(run, 'finish', job['id'])}", flush=True)
                    continue
                if job.get("gpu") in used:
                    used[job["gpu"]] += slots_of(job, a.slots_per_gpu)
                cpus += int((job.get("resources") or {}).get("cpus", 1))
                running_per_run[run] = running_per_run.get(run, 0) + 1
            elif job["status"] == "queued" and not (run / "STOPPED").exists():
                queued.append((job["created"], run, job))
    queued.sort(key=lambda x: x[0])
    blocked_gpus: set[int] = set()
    rcount = None
    for created, run, job in queued:
        res = job.get("resources") or {}
        need = slots_of(job, a.slots_per_gpu) if int(res.get("slots", 1)) != 0 else 0
        want_cpu = min(int(res.get("cpus", 1)), a.cpus)
        allowed = [g for g in (res.get("gpus") or a.gpus) if g in used and g not in blocked_gpus]
        if not allowed:
            continue
        rend = int(res.get("renderers", 0))
        if rend and a.render_cap:   # at most render_cap SAPIEN renderers per GPU, counting every process
            if rcount is None:
                rcount = renderers_per_gpu(a)
            allowed = [g for g in allowed if rcount.get(g, 0) + rend <= a.render_cap]
        gpu = next((g for g in sorted(allowed, key=lambda g: used[g]) if used[g] + need <= a.slots_per_gpu), None)
        room = running_per_run.get(run, 0) < a.max_running_per_run
        fits = gpu is not None and cpus + want_cpu <= a.cpus and room
        if (not fits and gpu is not None and room and time.time() - created > CPU_SQUEEZE_AFTER
                and a.cpus - cpus >= CPU_SQUEEZE_MIN):
            want_cpu = a.cpus - cpus
            fits = True
        if not fits:
            if time.time() - created > RESERVE_AFTER and room:
                blocked_gpus |= set(allowed)   # the oldest waiter has waited long enough: nothing may jump it
            continue
        J = run / "jobs" / job["id"]
        with Lock(run):
            cur = read(J / "job.json")
            if not cur or cur["status"] != "queued":
                continue
            env = dict(os.environ, GPU=str(a.gpu_env.get(gpu, gpu)))
            p = subprocess.Popen(["bash", "-c", f"bash {J}/run.sh > {J}/log 2>&1; echo $? > {J}/exitcode"], env=env,
                                 start_new_session=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                 stderr=subprocess.DEVNULL)
            if want_cpu < int((cur.get("resources") or {}).get("cpus", want_cpu)):
                cur.setdefault("resources", {})["cpus_requested"] = cur["resources"]["cpus"]
                cur["resources"]["cpus"] = want_cpu
            cur.update(status="running", gpu=gpu, pid=p.pid, started=time.time(), host_slots=need)
            tmp = J / "job.json.tmp"
            tmp.write_text(json.dumps(cur, indent=1) + "\n")
            tmp.replace(J / "job.json")
        used[gpu] += need
        if rcount is not None and rend:
            rcount[gpu] = rcount.get(gpu, 0) + rend
        cpus += want_cpu
        running_per_run[run] = running_per_run.get(run, 0) + 1
        print(f"{time.strftime('%F %T')} {run.name} {job['id']} started on gpu {gpu} ({need} slots, {want_cpu} cpus)", flush=True)
    state = {"time": time.time(), "gpu_slots_used": used, "cpus_used": cpus, "queued": len(queued),
             "running": sum(running_per_run.values())}
    tmp = Path(a.runs) / "sched_state.json.tmp"
    tmp.write_text(json.dumps(state) + "\n")
    tmp.replace(Path(a.runs) / "sched_state.json")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", required=True)
    p.add_argument("--gpus", required=True, type=lambda s: [int(x) for x in s.split(",") if x != ""])
    p.add_argument("--slots-per-gpu", type=int, default=4)
    p.add_argument("--cpus", type=int, default=32)
    p.add_argument("--max-running-per-run", type=int, default=4)
    p.add_argument("--once", action="store_true")
    p.add_argument("--render-cap", type=int, default=0,
                   help="at most this many SAPIEN renderer processes per GPU, counting every process (0 = off)")
    p.add_argument("--gpu-env", default="", help="i=VALUE,...: what a job on GPU i gets in $GPU (e.g. the GPU's UUID)")
    a = p.parse_args()
    a.gpu_env = {int(k): v for k, v in (x.split("=", 1) for x in a.gpu_env.split(",") if x)}
    while True:
        try:
            tick(a)
        except Exception as e:  # noqa: BLE001  keep scheduling; the error lands in the log
            print(f"{time.strftime('%F %T')} tick error: {type(e).__name__}: {e}", flush=True)
        if a.once:
            break
        time.sleep(15)


if __name__ == "__main__":
    main()
