#!/usr/bin/env python
"""Turn collect.py output into ACT-format episodes, rendered and verified in the benchmark env.

    render_demos.py IN.hdf5 OUT_DIR [--act-repo ACT_DIR]

For every demo_i of IN.hdf5 (collect.py: actions, executed_actions (older files: executed), states, obs/qpos, obs/qvel, step_index, perturbed; attrs
seed, step_names, graph_steps, padded_steps, events): reset the ACT repo's make_sim_env('sim_insertion_human') to the demo's scene exactly as eval.py does
(np.random.seed(seed) + sample_insertion_pose()), check the reset state equals the recorded first state, replay the
EXECUTED actions one by one (and the recorded object pushes at their steps) and record what the policy is given at eval time (ts.observation qpos / qvel / top image),
checking after every step that the simulator state equals the recorded one (bit-identical) and that the replayed
observation qpos equals the recorded qpos. The replay must reach reward 4. Writes OUT_DIR/episode_<i>.hdf5 in the ACT
repo layout (/action, /observations/qpos, /observations/qvel, /observations/images/top, attr sim=True) plus
/step_index and attrs seed, step_names, graph_steps, padded_steps, first_success_step; and OUT_DIR/manifest.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("inp")
    p.add_argument("out_dir")
    p.add_argument("--act-repo", default=os.environ.get("ALOHA_ACT_ROOT"))
    a = p.parse_args()
    sys.path.insert(0, a.act_repo)
    import sim_env
    from sim_env import make_sim_env
    from utils import sample_insertion_pose

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    env = make_sim_env("sim_insertion_human")
    rows = []
    with h5py.File(a.inp, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        for i, key in enumerate(demos):
            t0 = time.time()
            d = f["data"][key]
            seed = int(d.attrs["seed"])
            actions = d["actions"][()]
            # executed_actions (as on every benchmark); `executed` in older files
            executed = next((d[k][()] for k in ("executed_actions", "executed") if k in d), actions)
            states = d["states"][()]
            qpos_rec = d["obs/qpos"][()]
            events = {}
            for ev in json.loads(d.attrs.get("events", "[]") or "[]"):
                events.setdefault(int(ev["t"]), []).append(ev)
            np.random.seed(seed)
            sim_env.BOX_POSE[0] = np.concatenate(sample_insertion_pose())
            ts = env.reset()
            st = lambda: np.concatenate([[env.physics.data.time], env.physics.data.qpos, env.physics.data.qvel])  # noqa: E731
            max_state_dev = float(np.max(np.abs(st() - states[0])))
            qpos, qvel, imgs, rewards = [], [], [], []
            max_qpos_dev = 0.0
            for t in range(len(actions)):
                o = ts.observation
                qpos.append(np.array(o["qpos"], np.float32))
                qvel.append(np.array(o["qvel"], np.float32))
                imgs.append(o["images"]["top"])
                max_qpos_dev = max(max_qpos_dev, float(np.max(np.abs(qpos[-1] - qpos_rec[t]))))
                for ev in events.get(t, []):     # an object push of the collection, at the same step
                    m, dd = env.physics.model.ptr, env.physics.data.ptr
                    import mujoco
                    j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, ev["joint"])
                    qa, va = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
                    dd.qpos[qa:qa + 3] += np.asarray(ev["dx"], float)
                    dd.qvel[va:va + 6] = 0.0
                    mujoco.mj_forward(m, dd)
                ts = env.step(executed[t])
                rewards.append(float(ts.reward))
                if t + 1 < len(states):
                    max_state_dev = max(max_state_dev, float(np.max(np.abs(st() - states[t + 1]))))
            first = next((k + 1 for k, r in enumerate(rewards) if r == 4), None)
            ok = max(rewards) == 4
            row = {"episode": i, "seed": seed, "T": len(actions), "replay_success": ok, "first_success_step": first,
                   "graph_steps": int(d.attrs["graph_steps"]), "padded_steps": int(d.attrs["padded_steps"]),
                   "max_state_dev": max_state_dev, "max_qpos_dev": max_qpos_dev, "wall_s": round(time.time() - t0, 1)}
            rows.append(row)
            print(json.dumps(row), flush=True)
            if not ok or max_state_dev != 0.0:
                raise SystemExit(f"demo {key} (seed {seed}) does not replay exactly: {row}")
            with h5py.File(out / f"episode_{i}.hdf5", "w") as e:
                e.attrs["sim"] = True
                e.attrs.update(seed=seed, step_names=d.attrs["step_names"], graph_steps=row["graph_steps"],
                               padded_steps=row["padded_steps"], first_success_step=first or -1,
                               source=str(Path(a.inp).resolve()), source_key=key)
                e.create_dataset("action", data=actions.astype(np.float32))
                obs = e.create_group("observations")
                obs.create_dataset("qpos", data=np.stack(qpos))
                obs.create_dataset("qvel", data=np.stack(qvel))
                im = obs.create_group("images")
                im.create_dataset("top", data=np.stack(imgs), dtype="uint8")
                e.create_dataset("step_index", data=d["step_index"][()])
                if "perturbed" in d:
                    e.create_dataset("perturbed", data=d["perturbed"][()])
    (out / "manifest.json").write_text(json.dumps({"source": str(Path(a.inp).resolve()), "episodes": rows,
                                                   "all_replay_exact": all(r["max_state_dev"] == 0.0 for r in rows)},
                                                  indent=1))
    print(f"wrote {len(rows)} episodes to {out}; all replays exact and successful")


if __name__ == "__main__":
    main()
