"""Data preparation for pi0.5: lay out a collected multi-task data folder like RoboTwin's own data, with instructions.

  python -m benchmarks.robotwin.prepare_pi05 DATA_DIR [--workers W]     (RoboTwin env, a GPU)

DATA_DIR/demo_native/<task>/episodes/seed<S>.hdf5 (collect.py multitask DATA_DIR/demo.hdf5)  ->
DATA_DIR/rt_raw/<task>/demo_clean/{data}/episode<i>.hdf5        (symlink to the episode, seed order)
DATA_DIR/rt_raw/<task>/demo_clean/instructions/episode<i>.json  ({"seen": [100], "unseen": [100]})
DATA_DIR/rt_raw/<task>/demo_clean/scene_info.json, seeds.json
DATA_DIR/rt_raw/index.json (demo k = [task, seed, i], tasks in task-id order: = demo.hdf5's data/demo_k), episodes.json
which is what policies/openpi/train.py trains on (the input of policy/pi05's process_data.py).

Instructions as RoboTwin makes them: the task's episode info from play_once() on the episode's seed, then
description/utils/generate_episode_instructions.generate_episode_descriptions(task, [info], 100). play_once runs first
with the motion execution stubbed (env.move -> True: the scene and the task code's object / arm choices are the seed's,
no planning; checked equal to the full privileged code pass), and if that raises, the full privileged code pass on the same seed. The
info per (task, seed) is cached in $RT_INFO_CACHE/<task>.json (default $DATA_ROOT/robotwin/info_cache).
"""
import argparse
import glob
import json
import multiprocessing as mp
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# place_bread_basket: its privileged code picks the arm after moving (a stubbed pass can get the other arm), so its info comes
# from the full privileged code pass
CODE_FIRST = {"place_bread_basket"}
CACHE = os.path.expanduser(os.environ.get("RT_INFO_CACHE", os.path.join(
    os.environ.get("DATA_ROOT", "data"), "robotwin", "info_cache")))


def info_worker(job):
    task, seeds, q = job
    sys.path.insert(0, HERE)
    import rt_common
    rt_common.enter_robotwin()
    TaskCls = rt_common.load_task_class(task, None)
    args = rt_common.task_args(task, "demo_clean")
    env = TaskCls()
    out = {}
    for i, seed in enumerate(seeds):
        info = None
        # stubbed pass first, then the full privileged code pass; tasks whose stubbed info can differ: privileged code first
        for stub in ((False, True) if task in CODE_FIRST else (True, False)):
            env.__dict__.pop("info", None)
            try:
                env.setup_demo(now_ep_num=i, seed=seed, **dict(args, need_plan=True, save_data=False))
                if stub:
                    env.move = lambda *a, **k: True
                info = (env.play_once() or {}).get("info")
            except Exception as e:  # noqa: BLE001
                print(f"{task} seed {seed}: {'stubbed' if stub else 'full'} pass {type(e).__name__}: {e}"[:200], flush=True)
                # the privileged code may fail to plan the scene; play_once may still have set this episode's info
                info = None if stub else (getattr(env, "info", None) or {}).get("info")
            finally:
                env.__dict__.pop("move", None)
                try:
                    env.close_env()
                except Exception:  # noqa: BLE001
                    pass
            if info is not None:
                break
        out[str(seed)] = info
        q.put(1)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    d = os.path.abspath(a.data_dir)
    tasks = sorted(os.listdir(os.path.join(d, "demo_native"))) if os.path.isdir(os.path.join(d, "demo_native")) else []
    os.makedirs(CACHE, exist_ok=True)
    plan = {}
    for t in tasks:
        eps = sorted(glob.glob(os.path.join(d, "demo_native", t, "episodes", "seed*.hdf5")),
                     key=lambda p: int(re.search(r"seed(\d+)", p)[1]))
        if eps:
            plan[t] = eps
    if not plan:
        raise SystemExit(f"{d}: no episodes under demo_native/<task>/episodes/")
    cache = {t: (json.load(open(os.path.join(CACHE, f"{t}.json"))) if os.path.exists(os.path.join(CACHE, f"{t}.json")) else {})
             for t in plan}
    jobs = []
    for t, eps in plan.items():
        need = [int(re.search(r"seed(\d+)", p)[1]) for p in eps]
        need = [s for s in need if str(s) not in cache[t] or cache[t][str(s)] is None]
        W = max(1, min(a.workers, len(need)))
        jobs += [(t, need[k::W]) for k in range(W) if need[k::W]]
    if jobs:
        with mp.get_context("spawn").Manager() as m:
            q = m.Queue()
            with mp.get_context("spawn").Pool(max(1, min(a.workers, len(jobs)))) as pool:
                res = pool.map(info_worker, [(t, s, q) for t, s in jobs])
        for (t, _), r in zip(jobs, res):
            cache[t].update(r)
        for t in plan:
            tmp = os.path.join(CACHE, f".{t}.json.{os.getpid()}")
            json.dump(cache[t], open(tmp, "w")); os.replace(tmp, os.path.join(CACHE, f"{t}.json"))
    sys.path.insert(0, HERE)
    import rt_common
    rt_common.enter_robotwin()
    sys.path.insert(0, os.path.join(rt_common.ROBOTWIN_ROOT, "description", "utils"))
    from generate_episode_instructions import generate_episode_descriptions
    summary, index = {}, []
    from multitask import TASKS
    plan = {t: plan[t] for t in sorted(plan, key=lambda t: TASKS.index(t) if t in TASKS else 99)}
    for t, eps in plan.items():
        dst = os.path.join(d, "rt_raw", t, "demo_clean")
        os.makedirs(os.path.join(dst, "data"), exist_ok=True)
        os.makedirs(os.path.join(dst, "instructions"), exist_ok=True)
        scene, seeds = {}, []
        for i, p in enumerate(eps):
            seed = int(re.search(r"seed(\d+)", p)[1])
            info = cache[t].get(str(seed))
            if info is None:
                raise SystemExit(f"{t} seed {seed}: no episode info for its instructions")
            desc = generate_episode_descriptions(t, [info], 100)[0]
            json.dump({"seen": desc["seen"], "unseen": desc["unseen"]},
                      open(os.path.join(dst, "instructions", f"episode{i}.json"), "w"), indent=1)
            link = os.path.join(dst, "data", f"episode{i}.hdf5")
            if os.path.lexists(link):
                os.unlink(link)
            os.symlink(os.path.realpath(p), link)
            scene[f"episode_{i}"] = {"seed": seed, "info": info}
            seeds.append(seed)
            index.append([t, seed, i])
        json.dump(scene, open(os.path.join(dst, "scene_info.json"), "w"), indent=1)
        json.dump(seeds, open(os.path.join(dst, "seeds.json"), "w"))
        summary[t] = len(eps)
    # index.json: demo k of the data set (demo.hdf5 data/demo_k) = [task, seed, episode in task]
    json.dump(index, open(os.path.join(d, "rt_raw", "index.json"), "w"))
    json.dump(summary, open(os.path.join(d, "rt_raw", "episodes.json"), "w"), indent=1)
    print(f"rt_raw: {sum(summary.values())} episodes {summary} -> {d}/rt_raw")


if __name__ == "__main__":
    main()
