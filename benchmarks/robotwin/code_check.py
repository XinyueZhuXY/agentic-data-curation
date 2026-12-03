"""Code check and split building: run the privileged code's planning pass over a seed range, in parallel shards.

  python -m benchmarks.robotwin.code_check TASK --n 50 [--seed-start 4000000] [--workers 4] [--gpus 0,1,2,3]
                                              [--code-dir DIR] [--out DIR] [--action-noise SIGMA]
                                              [--perturb SPEC ...] [--perturb-share P]
  python -m benchmarks.robotwin.code_check TASK --make-split heldout|dev --count 200 [--workers 8]
  python -m benchmarks.robotwin.code_check multitask --n N --seed-start S --code-dir DIR --out OUT
                                              [--action-noise SIGMA] [--perturb SPEC ...] [--perturb-share P]

Success = plan_success and check_success after play_once, the filter RoboTwin's collect_data.py and eval_policy.py
use. Seeds default to the code-check block (4,000,000+). A GaP graph program (DIR/workflow/workflow.json) is checked
through collect.py --check instead.
--action-noise / --perturb / --perturb-share: exactly collect.py's (code_hooks.Hooks: Gaussian joint noise in rad
on the executed arm targets, pushes STEP:hand|hand_left|hand_right|object:MM[:DIR[:STEPS]], a seed-drawn share of
perturbed episodes). With any of them (and always for a GaP graph program) the check runs `collect.py ... --check`:
the program's one-pass collect episodes, nothing kept; prints "K/N succeeded; perturbed episodes completed P/Q" and
the noised / pushed frame counts. Without them a code check is the plan pass (same success filter).
--seeds A,B,..: exactly those scene seeds (in that order; N = their count). --record K --record-out FILE: every failed
episode (the first 50 in seed order) and the first K episodes into FILE as data/ep_<seed> (collect.py --check
--record; the check then runs through collect.py like a noisy one).
--make-split writes splits/<task>_<split>.json with the first COUNT seeds from the split base that RoboTwin's own
privileged code (envs/<task>.py) solves (heldout: 2,000,000; dev: 1,000,000; official: 100000 = where RoboTwin's eval_policy.py
starts for eval seed 0). Like eval_policy.py, seeds the privileged code cannot solve are skipped, so a 200-seed split can run
past 2,000,199; the split file records the last seed tried.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SPLIT_BASE = {"heldout": 2000000, "dev": 1000000, "official": 100000}


def run_shards(task, start, stop, workers, gpus, out, code_dir, log_prefix):
    def launch(k):
        env = dict(os.environ)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = gpus[k % len(gpus)]
        cmd = [sys.executable, os.path.join(HERE, "gen_native.py"), task, out, "--plan-only",
               "--seeds", f"{start + k}:{stop}:{workers}"]
        if code_dir:
            cmd += ["--code-dir", code_dir]
        log = open(f"{log_prefix}_{k}.log", "a")
        return subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

    # a shard whose GPU context dies exits non-zero without logging that seed; relaunch it (it resumes)
    for k, p in enumerate([launch(k) for k in range(workers)]):
        tries = 0
        while p.wait() != 0 and tries < 5:
            tries += 1
            p = launch(k)
    recs = {}
    for lp in glob.glob(os.path.join(out, "attempts_*.jsonl")):
        for line in open(lp):
            r = json.loads(line)
            recs[r["seed"]] = r
    return [recs[s] for s in range(start, stop) if s in recs]


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "multitask":   # per-task checks of a multi-task program folder
        sys.path.insert(0, HERE)
        import multitask
        return multitask.check_main(sys.argv[2:])
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed-start", type=int, default=4000000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--code-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--make-split", choices=["heldout", "dev", "official"], default=None)
    ap.add_argument("--count", type=int, default=500)
    ap.add_argument("--split-base", type=int, default=None,
                    help="with --make-named-split NAME: a split of the same kind (first COUNT privileged-code-solvable seeds) "
                         "from this base; written as splits/<task>_<NAME>.json")
    ap.add_argument("--make-named-split", default=None, help="name of a split made from --split-base")
    ap.add_argument("--action-noise", type=float, default=0.0)
    ap.add_argument("--perturb", action="append", default=[])
    ap.add_argument("--perturb-share", type=float, default=1.0)
    ap.add_argument("--seeds", default="", help="exactly these scene seeds A,B,.. (in order) instead of the range")
    ap.add_argument("--record", type=int, default=0, help="record failed episodes (first 50) and the first K")
    ap.add_argument("--record-out", default="", help="--record: the file (default OUT/check.hdf5)")
    a = ap.parse_args()
    if a.seeds:
        a.n = len([x for x in a.seeds.split(",") if x.strip()])
    if not 0 <= a.record <= 50:
        raise SystemExit("--record must be 0..50")
    sys.path.insert(0, HERE)
    import code_hooks as th
    for x in a.perturb:
        th.Spec.parse(x)                         # fail fast on a bad spec, as collect.py
    if a.action_noise < 0 or not 0.0 < a.perturb_share <= 1.0:
        raise SystemExit("--action-noise must be >= 0 and --perturb-share in (0, 1]")
    noisy = bool(a.perturb) or a.action_noise > 0
    if a.make_named_split:
        if a.split_base is None:
            raise SystemExit("--make-named-split needs --split-base")
        SPLIT_BASE[a.make_named_split] = a.split_base
        a.make_split = a.make_named_split
    gpus = a.gpus.split(",") if a.gpus else None
    data = os.path.abspath(os.path.expanduser(os.environ.get("DATA_ROOT", "data")))
    if a.make_split:
        if noisy:
            raise SystemExit("--make-split runs the privileged code unperturbed (no --action-noise / --perturb)")
        base = SPLIT_BASE[a.make_split]
        out = a.out or os.path.join(data, "robotwin", "splits_work", f"{a.task}_{a.make_split}")
        os.makedirs(out, exist_ok=True)
        stop = base + int(math.ceil(a.count / 0.6))      # generous; extended below if needed
        while True:
            recs = run_shards(a.task, base, stop, a.workers, gpus, out, a.code_dir, os.path.join(out, "shard"))
            ok = [r["seed"] for r in recs if r["success"]]
            if len(ok) >= a.count:
                break
            stop += int(math.ceil((a.count - len(ok)) * 2))
        seeds = ok[:a.count]
        os.makedirs(os.path.join(HERE, "splits"), exist_ok=True)
        with open(os.path.join(HERE, "splits", f"{a.task}_{a.make_split}.json"), "w") as f:
            json.dump({"task": a.task, "split": a.make_split, "base": base, "count": len(seeds),
                       "tried": seeds[-1] - base + 1, "code_rate_in_prefix":
                       round(len(seeds) / (seeds[-1] - base + 1), 4), "seeds": seeds}, f)
        print(f"{a.task} {a.make_split}: {len(seeds)} seeds, {seeds[0]}..{seeds[-1]}")
        return
    out = a.out or os.path.join(data, "robotwin", "code_check", f"{a.task}_{a.seed_start}_{a.n}")
    os.makedirs(out, exist_ok=True)
    graph = bool(a.code_dir) and os.path.isfile(os.path.join(a.code_dir, "workflow", "workflow.json"))
    if graph or noisy or a.seeds or a.record:
        # a GaP graph program, or any program with action noise / pushes, or a check with --seeds / --record: its
        # episodes run through collect.py --check (one-pass collect episodes with the same hooks, nothing kept);
        # collect.py prints "K/N succeeded; perturbed episodes completed P/Q" and the same JSON summary line
        td = a.code_dir
        if not td:                                # the official privileged code: a program folder without <task>.py
            td = os.path.join(out, "official_code")
            os.makedirs(td, exist_ok=True)
        env = dict(os.environ)
        if gpus:
            env["CUDA_VISIBLE_DEVICES"] = ",".join(gpus)
        cmd = [sys.executable, os.path.join(HERE, "collect.py"), a.task, td, str(a.n),
               os.path.join(out, "check.hdf5"), "--seed-start", str(a.seed_start), "--workers", str(a.workers),
               "--check", "--action-noise", str(a.action_noise), "--perturb-share", str(a.perturb_share)] \
            + [f"--perturb={x}" for x in a.perturb] + (["--gpus", ",".join(gpus)] if gpus else []) \
            + (["--seeds", a.seeds] if a.seeds else []) \
            + (["--record", str(a.record), "--record-out", a.record_out or os.path.join(out, "check.hdf5")] if a.record else [])
        sys.exit(subprocess.call(cmd, env=env))
    recs = run_shards(a.task, a.seed_start, a.seed_start + a.n, a.workers, gpus, out, a.code_dir,
                      os.path.join(out, "shard"))
    succ = sum(r["success"] for r in recs)
    errs = {}
    for r in recs:
        if not r["success"]:
            key = (r.get("error") or "check_success false").split(":")[0]
            errs[key] = errs.get(key, 0) + 1
    summary = {"task": a.task, "seed_start": a.seed_start, "n": len(recs), "successes": succ,
               "success": round(succ / max(1, len(recs)), 4), "failures": errs,
               "mean_plan_s": round(sum(r.get("plan_s", 0) for r in recs) / max(1, len(recs)), 2)}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(f"privileged code check {a.task}: {succ}/{len(recs)} succeeded; perturbed episodes completed 0/0")   # no perturbation in this path
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
