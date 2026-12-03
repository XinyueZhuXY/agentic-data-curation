"""Shard worker: RoboTwin data generation by privileged code (or code check) over an explicit seed list.

Per seed it does what script/collect_data.py does in its two passes (plan without saving; if plan_success and
check_success, replay the saved joint paths with rendering and write the episode), for a seed range we choose instead
of 0,1,2,..., so several shards can run in parallel. code_check.py uses it with --plan-only to build splits.

  python gen_native.py TASK OUT_DIR --seeds START:STOP[:STEP] [--task-config demo_clean] [--max-success N]
                       [--code-dir DIR] [--plan-only]

Writes OUT_DIR/episodes/seed<SEED>.hdf5 (+ .mp4) and appends one JSON line per attempt to
OUT_DIR/attempts_<start>_<step>.jsonl ({"seed", "success", "error", "plan_s", "replay_s"}). Skips seeds already in
that file (resumable).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rt_common  # noqa: E402

FATAL = ("CUDA error", "CUDA out of memory", "DeviceLost", "cuda runtime error", "CUBLAS_STATUS", "device-side assert",
         "CUDA driver error", "illegal memory access", "OutOfMemoryError")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task")
    ap.add_argument("out_dir")
    ap.add_argument("--seeds", required=True, help="START:STOP[:STEP]")
    ap.add_argument("--task-config", default="demo_clean")
    ap.add_argument("--max-success", type=int, default=10 ** 9)
    ap.add_argument("--code-dir", default=None)
    ap.add_argument("--plan-only", action="store_true", help="code check: plan pass only, no rendering/saving")
    a = ap.parse_args()
    out = os.path.abspath(a.out_dir)
    os.makedirs(os.path.join(out, "episodes"), exist_ok=True)
    start, stop, *step = [int(x) for x in a.seeds.split(":")]
    seeds = range(start, stop, step[0] if step else 1)

    TaskCls = rt_common.load_task_class(a.task, a.code_dir)
    from envs.utils.create_actor import UnStableError  # noqa: F401
    from sapien.render import clear_cache  # noqa: F401
    args = rt_common.task_args(a.task, a.task_config)
    log_path = os.path.join(out, f"attempts_{start}_{step[0] if step else 1}.jsonl")
    done = {}
    if os.path.exists(log_path):
        for line in open(log_path):
            r = json.loads(line)
            done[r["seed"]] = r
    n_succ = sum(1 for r in done.values() if r["success"])
    env = TaskCls()
    cache_root = os.path.join(out, "cache", f"shard{start}")
    for seed in seeds:
        if n_succ >= a.max_success:
            break
        if seed in done:
            continue
        rec = {"seed": seed, "success": False, "error": None}
        t0 = time.time()
        try:
            pargs = dict(args, need_plan=True, save_data=False, render_freq=0, save_path=cache_root)
            env.setup_demo(now_ep_num=0, seed=seed, **pargs)
            info = env.play_once()
            ok = bool(env.plan_success and env.check_success())
            lp, rp = list(env.left_joint_path), list(env.right_joint_path)
            env.close_env()
            rec["plan_s"] = round(time.time() - t0, 2)
            if ok and not a.plan_only:
                t1 = time.time()
                rargs = dict(args, need_plan=False, save_data=True, render_freq=0, save_path=cache_root,
                             left_joint_path=lp, right_joint_path=rp)
                env.setup_demo(now_ep_num=seed, seed=seed, **rargs)
                env.set_path_lst(rargs)
                info = env.play_once()
                ok = bool(env.check_success())
                env.close_env(clear_cache=True)
                if ok:
                    env.merge_pkl_to_hdf5_video()
                    shutil.move(os.path.join(cache_root, "data", f"episode{seed}.hdf5"),
                                os.path.join(out, "episodes", f"seed{seed}.hdf5"))
                    vid = os.path.join(cache_root, "video", f"episode{seed}.mp4")
                    if os.path.exists(vid):
                        shutil.move(vid, os.path.join(out, "episodes", f"seed{seed}.mp4"))
                    with open(os.path.join(out, "episodes", f"seed{seed}.json"), "w") as f:
                        json.dump(info, f)
                else:
                    rec["error"] = "replay check_success failed"
                env.remove_data_cache()
                rec["replay_s"] = round(time.time() - t1, 2)
            rec["success"] = ok
        except Exception as e:  # UnStableError and planner errors count as privileged code failures, like RoboTwin
            rec["error"] = f"{type(e).__name__}: {e}"[:300]
            if any(m in str(e) for m in FATAL):
                # a dead CUDA/Vulkan context is not privileged code failure: stop without logging this seed
                print(json.dumps(dict(rec, fatal=True)), flush=True)
                sys.exit(3)
            try:
                env.close_env()
            except Exception:
                pass
            if not isinstance(e, Exception):
                raise
            if os.environ.get("RT_DEBUG"):
                traceback.print_exc()
        rec["wall_s"] = round(time.time() - t0, 2)
        n_succ += int(rec["success"])
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
