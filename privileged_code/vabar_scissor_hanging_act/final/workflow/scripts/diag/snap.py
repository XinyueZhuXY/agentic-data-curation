"""Diagnostic only: save the current camera images for offline inspection."""
import os
from typing import TypedDict
import numpy as np
from PIL import Image
from gap import NodeContext

DUMP = os.path.join(os.environ.get("GAP_DIAG_DIR", "analysis"), "snaps")


class Output(TypedDict):
    saved: str


def run(ctx: NodeContext, tag: str = "snap") -> Output:
    import uuid
    tag = f"{tag}_{uuid.uuid4().hex[:8]}"
    obs = ctx.tool("robot.get_observation")
    os.makedirs(DUMP, exist_ok=True)
    for cam in obs["cameras"]:
        Image.fromarray(np.asarray(cam["rgb"])).save(f"{DUMP}/{tag}_{cam['name']}.png")
    ee = ctx.tool("robot.get_ee_pose")["pose"]
    np.save(f"{DUMP}/{tag}_ee.npy", np.array([ee["position"][k] for k in "xyz"] + [ee["rotation"][k] for k in "wxyz"]))
    return {"saved": tag}
