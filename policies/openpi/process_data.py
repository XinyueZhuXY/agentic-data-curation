"""RoboTwin policy/pi05 scripts/process_data.py, as a library + CLI, with one difference.

  python -m policies.openpi.process_data RAW_TASK_DIR OUT_DIR [--first K]
    RAW_TASK_DIR = <...>/<task>/demo_clean with data/episode<i>.hdf5 + instructions/episode<i>.json (RoboTwin layout)
    OUT_DIR/episode_<i>/{episode_<i>.hdf5, instructions.json}   (what process_data.py writes)

Identical to process_data.py's data_transform for every episode without pushes or noise (state = [left_arm,
left_gripper, right_arm, right_gripper] of frame j; action of frame j = state of frame j+1; images head/right/left
decoded, resized to 640x480, re-encoded JPEG, padded; instructions.json = the 'seen' list). Difference: if frame j+1 of
a demo is a pushed step (dataset 'perturbed', collect.py --perturb) or a noised step ('noised', --action-noise), its
label is the privileged code's commanded target cmd_action[j+1] instead of the measured state.
"""
from __future__ import annotations

import argparse
import json
import os

import cv2
import h5py
import numpy as np


def images_encoding(imgs):
    encode_data, max_len = [], 0
    for im in imgs:
        _, enc = cv2.imencode(".jpg", im)
        b = enc.tobytes()
        encode_data.append(b)
        max_len = max(max_len, len(b))
    return encode_data, max_len


def transform_episode(src_hdf5: str, instr_json: str, out_dir: str, i: int) -> int:
    with h5py.File(src_hdf5, "r") as root:
        lg, la = root["/joint_action/left_gripper"][()], root["/joint_action/left_arm"][()]
        rg, ra = root["/joint_action/right_gripper"][()], root["/joint_action/right_arm"][()]
        imgs = {c: root[f"/observation/{c}/rgb"][()] for c in ("head_camera", "right_camera", "left_camera")}
        pushed = root["perturbed"][()].astype(bool) if "perturbed" in root else None
        if pushed is not None and "noised" in root:   # action-noise frames: the clean commanded target is the label too
            pushed = pushed | root["noised"][()].astype(bool)
        cmd = root["cmd_action"][()] if "cmd_action" in root else None
    instructions = json.load(open(instr_json))["seen"]
    ep = os.path.join(out_dir, f"episode_{i}")
    os.makedirs(ep, exist_ok=True)
    json.dump({"instructions": instructions}, open(os.path.join(ep, "instructions.json"), "w"), indent=2)
    qpos, actions, high, right, left, lad, rad = [], [], [], [], [], [], []
    T = lg.shape[0]
    for j in range(T):
        state = np.array(la[j].tolist() + [lg[j]] + ra[j].tolist() + [rg[j]]).astype(np.float32)
        if j != T - 1:
            qpos.append(state)
            high.append(cv2.resize(cv2.imdecode(np.frombuffer(imgs["head_camera"][j], np.uint8), cv2.IMREAD_COLOR), (640, 480)))
            right.append(cv2.resize(cv2.imdecode(np.frombuffer(imgs["right_camera"][j], np.uint8), cv2.IMREAD_COLOR), (640, 480)))
            left.append(cv2.resize(cv2.imdecode(np.frombuffer(imgs["left_camera"][j], np.uint8), cv2.IMREAD_COLOR), (640, 480)))
        if j != 0:
            action = state
            if pushed is not None and cmd is not None and bool(pushed[j]):
                action = np.asarray(cmd[j], dtype=np.float32).reshape(-1)[:14]
            actions.append(action)
            lad.append(la[j].shape[0])
            rad.append(ra[j].shape[0])
    with h5py.File(os.path.join(ep, f"episode_{i}.hdf5"), "w") as f:
        f.create_dataset("action", data=np.array(actions))
        obs = f.create_group("observations")
        obs.create_dataset("qpos", data=np.array(qpos))
        obs.create_dataset("left_arm_dim", data=np.array(lad))
        obs.create_dataset("right_arm_dim", data=np.array(rad))
        image = obs.create_group("images")
        for name, arr in (("cam_high", high), ("cam_right_wrist", right), ("cam_left_wrist", left)):
            enc, n = images_encoding(arr)
            image.create_dataset(name, data=enc, dtype=f"S{n}")
    return T


def transform_task(raw_task_dir: str, out_dir: str, first: int | None = None) -> int:
    n = len([f for f in os.listdir(os.path.join(raw_task_dir, "data")) if f.endswith(".hdf5")])
    n = n if first is None else min(n, first)
    for i in range(n):
        transform_episode(os.path.join(raw_task_dir, "data", f"episode{i}.hdf5"),
                          os.path.join(raw_task_dir, "instructions", f"episode{i}.json"), out_dir, i)
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw_task_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--first", type=int, default=None)
    a = ap.parse_args()
    print(f"{transform_task(a.raw_task_dir, a.out_dir, a.first)} episodes -> {a.out_dir}")
