#!/usr/bin/env python3
"""strip_images.py demo.hdf5: write demo_lowdim.hdf5 beside it without image observations (uint8 arrays of rank 4),
so `fx fetch data` and the failure analysis move only states, actions and low-dimensional obs. No-op without images."""
import sys
from pathlib import Path

import h5py


def is_image(d) -> bool:
    return isinstance(d, h5py.Dataset) and d.dtype == "uint8" and d.ndim == 4


src = Path(sys.argv[1])
dst = src.with_name("demo_lowdim.hdf5")
with h5py.File(src, "r") as f:
    keys = list(f["data"])
    if not keys or not any(is_image(d) for d in f["data"][keys[0]].get("obs", {}).values()):
        sys.exit(0)
    with h5py.File(str(dst) + ".part", "w") as g:
        data = g.create_group("data")
        for a, v in f["data"].attrs.items():
            data.attrs[a] = v
        for k in keys:
            s, d = f["data"][k], data.create_group(k)
            for a, v in s.attrs.items():
                d.attrs[a] = v
            for name, item in s.items():
                if name != "obs":
                    f.copy(item, d, name=name)
            o = d.create_group("obs")
            for ok, od in s.get("obs", {}).items():
                if not is_image(od):
                    f.copy(od, o, name=ok)
Path(str(dst) + ".part").replace(dst)
print(f"{dst}: images stripped")
