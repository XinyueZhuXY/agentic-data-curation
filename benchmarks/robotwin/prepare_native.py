"""Data preparation for RoboTwin's Diffusion Policy: native episodes of exactly the demos kept in DATA_DIR/demo.hdf5.

  python -m benchmarks.robotwin.prepare_native DATA_DIR

DATA_DIR/demo.hdf5 and DATA_DIR/demo_native/episodes/seed<S>.hdf5 are what collect.py writes for OUT = DATA_DIR/demo.hdf5
(demo_native may hold a few more successful episodes than were kept). Writes DATA_DIR/native/episode<i>.hdf5 = links to
the native episode of data/demo_i, which policies/dp_robotwin/train.py takes as --data DATA_DIR/native[:SEL].
"""
from __future__ import annotations

import os
import sys
from pathlib import Path


def main(argv=None) -> None:
    import h5py
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        raise SystemExit(__doc__)
    d = Path(argv[0]).resolve()
    src = d / "demo_native" / "episodes"
    with h5py.File(d / "demo.hdf5", "r") as f:
        keys = sorted(f["data"], key=lambda k: int(k.rsplit("_", 1)[1]))
        seeds = [int(f["data"][k].attrs["seed"]) for k in keys]
    out = d / "native"
    if out.is_symlink() or out.is_file():
        out.unlink()
    out.mkdir(exist_ok=True)
    for i, s in enumerate(seeds):
        p = src / f"seed{s}.hdf5"
        if not p.exists():
            raise SystemExit(f"{p} missing")
        link = out / f"episode{i}.hdf5"
        if link.is_symlink() or link.exists():
            link.unlink()
        os.symlink(p.resolve(), link)
    print(f"{len(seeds)} native episodes linked -> {out}")


if __name__ == "__main__":
    main()
