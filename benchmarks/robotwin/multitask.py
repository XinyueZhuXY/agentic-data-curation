"""Multi-task collection and code checks: one program folder for several RoboTwin tasks (one multi-task policy).

PROGRAM_DIR/<task>/ = that task's privileged code (a GaP graph program: workflow/workflow.json + gap_program.json, or an
edited copy <task>.py of RoboTwin's privileged code), for any subset of TASKS; only the tasks present are collected / checked.
Optional PROGRAM_DIR/counts.json {"<task>": weight, ...}: N is split over the present tasks in proportion to these
weights (largest remainder; default equal). A task with weight 0 is skipped. --tasks A,B,.. restricts a collect to
these of the present tasks (N split over them), as a folder holding only them would.

  python -m benchmarks.robotwin.collect multitask PROGRAM_DIR N OUT.hdf5 --seed-start S [--tasks A,B,..]
                                        [collect.py flags]
      task k (TASKS order, present tasks only) runs collect.py <task> PROGRAM_DIR/<task> n_k OUT.tasks/<task>/demo.hdf5
      --seed-start S (same seed block for every task: the scenes of different tasks are different) with the same
      flags; then OUT.hdf5 = all kept demos (data/demo_<i>, attrs task + task_id + seed; low-dimensional, no images)
      and OUT_native/<task>/episodes/ -> the RoboTwin-layout episodes with images (what pi0.5 trains on, via
      prepare_pi05.py). --check: N episodes split the same way, nothing kept; prints the summed check line.
  python -m benchmarks.robotwin.code_check multitask --n N --seed-start S --code-dir PROGRAM_DIR --out OUT
                    [--action-noise SIGMA] [--perturb SPEC ...] [--perturb-share P]
      code_check.py <task> per present task (n split as above, same noise / push flags) into OUT/<task>/;
      summed line (incl. "perturbed episodes completed P/Q") + per-task JSON.

Task ids (attr task_id, eval episode ids) are positions in TASKS; DEFAULT_TASKS is the released five-task setting.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = ["click_bell", "place_mouse_pad", "turn_switch", "stamp_seal", "move_can_pot", "move_pillbottle_pad",
         "pick_dual_bottles", "handover_block", "place_bread_basket", "blocks_ranking_size"]
DEFAULT_TASKS = ["click_bell", "turn_switch", "move_can_pot", "pick_dual_bottles", "blocks_ranking_size"]


def present_tasks(td: str, only: list[str] | None = None) -> list[str]:
    if only:
        bad = [t for t in only if t not in TASKS or not os.path.isdir(os.path.join(td, t))]
        if bad:
            raise SystemExit(f"{td}: no task folders {bad}")
    return [t for t in TASKS if os.path.isdir(os.path.join(td, t)) and (not only or t in only)]


def split_n(n: int, td: str, only: list[str] | None = None) -> dict[str, int]:
    tasks = present_tasks(td, only)
    if not tasks:
        raise SystemExit(f"{td}: no task folders (expected some of {TASKS})")
    w = {t: 1.0 for t in tasks}
    cp = os.path.join(td, "counts.json")
    if os.path.exists(cp):
        given = json.load(open(cp))
        bad = [k for k in given if k not in TASKS]
        if bad:
            raise SystemExit(f"counts.json: unknown tasks {bad}")
        w = {t: float(given.get(t, 0.0)) for t in tasks}
    w = {t: v for t, v in w.items() if v > 0}
    if not w:
        raise SystemExit("counts.json gives every present task weight 0")
    tot = sum(w.values())
    raw = {t: n * v / tot for t, v in w.items()}
    out = {t: int(raw[t]) for t in w}
    for t in sorted(w, key=lambda t: -(raw[t] - out[t]))[: n - sum(out.values())]:
        out[t] += 1
    return {t: k for t, k in out.items() if k > 0}


def _strip_positional(argv: list[str], k: int) -> tuple[list[str], list[str]]:
    """First k positionals and the rest (flags with their values) of a collect.py argv."""
    pos, rest, i = [], [], 0
    while i < len(argv):
        x = argv[i]
        if x.startswith("--"):
            rest.append(x)
            if x != "--check" and "=" not in x and i + 1 < len(argv):
                rest.append(argv[i + 1]); i += 1
        elif len(pos) < k:
            pos.append(x)
        else:
            rest.append(x)
        i += 1
    return pos, rest


def collect_main(argv: list[str]) -> None:
    (td, n, out), flags = _strip_positional(argv, 3)
    td, out, n = os.path.abspath(td), os.path.abspath(out), int(n)
    only = None
    for i, x in enumerate(flags):
        if x == "--tasks" or x.startswith("--tasks="):
            only = [t for t in (x.split("=", 1)[1] if "=" in x else flags[i + 1]).split(",") if t]
            del flags[i:i + (1 if "=" in x else 2)]
            break
    check = "--check" in flags
    counts = split_n(n, td, only)
    parts = os.path.splitext(out)[0] + ".tasks"
    native = os.path.splitext(out)[0] + "_native"
    os.makedirs(parts, exist_ok=True)
    os.makedirs(native, exist_ok=True)
    print(f"multitask {'check' if check else 'collect'}: {counts}", flush=True)
    att = kept = pok = pn = 0
    per = {}
    for t, k in counts.items():
        d = os.path.join(parts, t); os.makedirs(d, exist_ok=True)
        cmd = [sys.executable, os.path.join(HERE, "collect.py"), t, os.path.join(td, t), str(k),
               os.path.join(d, "demo.hdf5")] + flags
        log = os.path.join(d, "collect.log")
        with open(log, "w") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                 env=dict(os.environ, RT_LOWDIM="1"))
        text = open(log, errors="ignore").read()
        m = re.findall(r"(\d+)/(\d+) succeeded", text) if check else re.findall(r"attempts (\d+) kept (\d+)", text)
        if rc or not m:
            print(f"{t}: collect.py failed (rc {rc}); see {log}", flush=True)
            per[t] = {"requested": k, "error": f"rc {rc}"}
            continue
        if check:
            ok, a_ = map(int, m[-1])
        else:
            a_, ok = map(int, m[-1])
        p = re.findall(r"perturbed episodes completed (\d+)/(\d+)", text)
        if p:
            pok += int(p[-1][0]); pn += int(p[-1][1])
        att += a_; kept += ok
        per[t] = {"requested": k, "attempts": a_, "successes": ok}
        if not check:
            # the native episodes of exactly the demos written to demo.hdf5 (collect.py keeps a few extra successes
            # when workers overshoot their quota; those are not part of the data set)
            import h5py
            ep = os.path.join(native, t, "episodes")
            os.makedirs(ep, exist_ok=True)
            with h5py.File(os.path.join(d, "demo.hdf5"), "r") as f:
                seeds = [int(f["data"][k].attrs["seed"]) for k in f["data"]]
            for sd in seeds:
                src = os.path.join(d, "demo_native", "episodes", f"seed{sd}.hdf5")
                os.symlink(src, os.path.join(ep, f"seed{sd}.hdf5"))
            per[t]["written"] = len(seeds)
        print(f"{t}: {ok}/{a_}" + (" succeeded" if check else " kept"), flush=True)
    if check:
        print(f"privileged code check multitask: {kept}/{att} succeeded; perturbed episodes completed {pok}/{pn}")
        print(json.dumps({"task": "multitask", "n": att, "successes": kept,
                          "success": round(kept / max(1, att), 4), "per_task": per}))
    else:
        written = merge(out, parts, list(counts))
        json.dump(per, open(os.path.splitext(out)[0] + "_per_task.json", "w"), indent=1)
        # the privileged code's success counts every successful attempt, also those beyond a task's share that were not kept
        import h5py
        with h5py.File(out, "r") as f:
            frames = int(f["data"].attrs.get("total", 0))
        json.dump({"attempts": att, "successes": kept, "success_rate": round(kept / max(1, att), 4),
                   "num_demos": written, "surplus_successes_not_kept": kept - written, "num_frames": frames,
                   **({"perturbed_completed": pok, "perturbed_attempted": pn} if pn else {}),
                   "per_task": per}, open(os.path.splitext(out)[0] + "_stats.json", "w"), indent=1)
        print(f"successful episodes {kept} (beyond the requested shares: {kept - written}, not kept)")
        print(f"attempts {att} kept {written} written {written} -> {out}; perturbed episodes completed {pok}/{pn}")
    if any("error" in v for v in per.values()):
        sys.exit(1)


def merge(out: str, parts: str, tasks: list[str]) -> int:
    import h5py
    i = total = 0
    with h5py.File(out, "w") as fo:
        g = fo.create_group("data")
        for t in tasks:
            p = os.path.join(parts, t, "demo.hdf5")
            if not os.path.exists(p):
                continue
            with h5py.File(p, "r") as fi:
                src = fi["data"]
                for k in sorted(src, key=lambda s: int(s.split("_")[1])):
                    fi.copy(src[k], g, f"demo_{i}")
                    g[f"demo_{i}"].attrs["task"] = t
                    g[f"demo_{i}"].attrs["task_id"] = TASKS.index(t)
                    total += int(src[k].attrs["num_samples"])
                    i += 1
                env_args = json.loads(src.attrs["env_args"])
        g.attrs["total"] = total
        if i:
            env_args["env_name"] = "multitask"
            env_args["env_kwargs"]["teacher_dir"] = os.path.dirname(env_args["env_kwargs"]["teacher_dir"])
            g.attrs["env_args"] = json.dumps(env_args)
    return i


def check_main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed-start", type=int, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--code-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--action-noise", type=float, default=0.0)
    ap.add_argument("--perturb", action="append", default=[])
    ap.add_argument("--perturb-share", type=float, default=1.0)
    a = ap.parse_args(argv)
    sys.path.insert(0, HERE)
    import code_hooks as th
    for x in a.perturb:
        th.Spec.parse(x)
    noise_flags = ["--action-noise", str(a.action_noise), "--perturb-share", str(a.perturb_share)] \
        + [f"--perturb={x}" for x in a.perturb]
    td, out = os.path.abspath(a.code_dir), os.path.abspath(a.out)
    counts = split_n(a.n, td)
    print(f"multitask privileged code check: {counts}", flush=True)
    per, ok = {}, 0
    att = pok = pn = 0
    acted = {}
    for t, k in counts.items():
        d = os.path.join(out, t); os.makedirs(d, exist_ok=True)
        cmd = [sys.executable, os.path.join(HERE, "code_check.py"), t, "--n", str(k), "--seed-start",
               str(a.seed_start), "--workers", str(min(a.workers, k)), "--code-dir", os.path.join(td, t), "--out", d] \
            + noise_flags
        if a.gpus:
            cmd += ["--gpus", a.gpus]
        with open(os.path.join(d, "check.log"), "w") as lf:
            rc = subprocess.call(cmd, stdout=lf, stderr=subprocess.STDOUT)
        js = [ln for ln in open(os.path.join(d, "check.log"), errors="ignore") if ln.startswith("{")]
        if rc or not js:
            per[t] = {"requested": k, "error": f"rc {rc}"}
            print(f"{t}: check failed (rc {rc}); see {d}/check.log", flush=True)
            continue
        r = json.loads(js[-1])
        per[t] = {"n": r["n"], "successes": r["successes"], "success": r["success"], "failures": r.get("failures")}
        p = re.findall(r"perturbed episodes completed (\d+)/(\d+)", open(os.path.join(d, "check.log"), errors="ignore").read())
        if p:
            pok += int(p[-1][0]); pn += int(p[-1][1])
            per[t].update(perturbed_successes=int(p[-1][0]), perturbed_attempts=int(p[-1][1]))
        for key in ("frames_seen", "noised_frames", "perturbed_frames", "pushes_fired"):
            if key in r:
                acted[key] = acted.get(key, 0) + int(r[key])
                per[t][key] = r[key]
        ok += r["successes"]; att += r["n"]
        print(f"{t}: {r['successes']}/{r['n']}", flush=True)
    print(f"privileged code check multitask: {ok}/{att} succeeded; perturbed episodes completed {pok}/{pn}")
    summary = {"task": "multitask", "seed_start": a.seed_start, "n": att, "successes": ok,
               "success": round(ok / max(1, att), 4), "perturbed_attempts": pn, "perturbed_successes": pok, **acted,
               "per_task": per}
    json.dump(summary, open(os.path.join(out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary))
    if any("error" in v for v in per.values()):
        sys.exit(1)
