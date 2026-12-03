#!/usr/bin/env python3
"""lerobot_select.py SRC_DIR OUT_DIR --keep i,j,... [--stats STATS.json]: a LeRobot v3 data set holding only the
chosen episodes of SRC (LeRobot's own dataset_tools.delete_episodes on the complement: same features, fps,
robot_type and video encoding, so it merges with the source's siblings). Run with the LeRobot interpreter."""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("src"); p.add_argument("out"); p.add_argument("--keep", required=True); p.add_argument("--stats")
a = p.parse_args()
from lerobot.datasets.dataset_tools import delete_episodes
from lerobot.datasets.lerobot_dataset import LeRobotDataset

src = Path(a.src).resolve()
info = json.loads((src / "meta" / "info.json").read_text())
keep = sorted({int(x) for x in a.keep.split(",") if x != ""})
drop = [i for i in range(int(info["total_episodes"])) if i not in keep]
ds = LeRobotDataset(repo_id=f"local/{src.name}", root=src)
if drop:
    new = delete_episodes(ds, drop, output_dir=a.out, repo_id=f"local/{Path(a.out).parent.name}")
    n, frames = new.meta.total_episodes, new.meta.total_frames
    # keep the source's feature descriptions verbatim (LeRobot's metadata writer drops per-feature fps), so the
    # selection merges with the source's siblings (aggregate compares features exactly)
    out_info = Path(a.out) / "meta" / "info.json"
    oi = json.loads(out_info.read_text())
    oi["features"] = info["features"]
    out_info.write_text(json.dumps(oi, indent=4))
else:
    import shutil
    shutil.copytree(src, a.out)
    n, frames = info["total_episodes"], info["total_frames"]

def _verify_and_repair(src_ds, out_dir, keep):
    """LeRobot's delete_episodes re-encodes every video file that mixes kept and dropped episodes and occasionally writes
    one undecodable keyframe group (SVT-AV1/PyAV; a different file each run). Decode every output video fully; re-encode a
    bad file from its source with the same function, ranges and codec (up to 3 tries), else fail loudly."""
    import os
    from lerobot.datasets.dataset_tools import _keep_episodes_from_video_with_av
    from lerobot.datasets.utils import load_episodes
    from torchcodec.decoders import VideoDecoder

    def decodes(path):
        try:
            d = VideoDecoder(str(path)); n = d.metadata.num_frames
            for s in range(0, n, 64):
                d.get_frames_in_range(s, min(n, s + 64))
            return n
        except Exception as e:  # noqa: BLE001
            print(f"verify: {path} does not decode ({type(e).__name__}: {str(e)[:120]})", flush=True)
            return None

    meta = src_ds.meta
    vkeys = [k for k, f in meta.features.items() if f.get("dtype") == "video"]
    if not vkeys:
        return
    eps = meta.episodes if meta.episodes is not None else load_episodes(meta.root)
    fps, keep_set, bad = meta.fps, set(keep), 0
    for vkey in vkeys:
        files = {}
        for i in range(meta.total_episodes):
            files.setdefault((eps[i][f"videos/{vkey}/chunk_index"], eps[i][f"videos/{vkey}/file_index"]), []).append(i)
        for (chunk, fidx), in_file in sorted(files.items()):
            kept = [i for i in in_file if i in keep_set]
            if not kept:
                continue
            dst = Path(out_dir) / meta.video_path.format(video_key=vkey, chunk_index=chunk, file_index=fidx)
            if not dst.exists():
                raise SystemExit(f"verify: expected output video missing: {dst}")
            if decodes(dst) is not None:
                continue
            bad += 1
            if set(kept) == set(in_file):
                raise SystemExit(f"verify: copied video {dst} does not decode (source file is bad?)")
            ranges = []
            for i in kept:
                lo = round(eps[i][f"videos/{vkey}/from_timestamp"] * fps); hi = round(eps[i][f"videos/{vkey}/to_timestamp"] * fps)
                ranges.append((lo, hi))
            total = sum(hi - lo for lo, hi in ranges)
            srcp = Path(meta.root) / meta.video_path.format(video_key=vkey, chunk_index=chunk, file_index=fidx)
            for attempt in range(3):
                tmp = dst.with_name(dst.stem + f".repair{attempt}.mp4")
                _keep_episodes_from_video_with_av(srcp, tmp, ranges, fps, "libsvtav1", "yuv420p")
                n = decodes(tmp)
                if n == total:
                    os.replace(tmp, dst)
                    print(f"verify: repaired {dst} ({n} frames, attempt {attempt})", flush=True)
                    break
                tmp.unlink(missing_ok=True)
            else:
                raise SystemExit(f"verify: could not repair {dst} after 3 re-encodes")
    print(f"verify: all output videos decode ({bad} repaired)", flush=True)


if drop:
    _verify_and_repair(ds, a.out, keep)
if a.stats:
    json.dump({"num_demos": int(n), "num_frames": int(frames), "source": str(src), "kept": keep}, open(a.stats, "w"), indent=1)
print(f"selected {n} episodes, {frames} frames -> {a.out}")
