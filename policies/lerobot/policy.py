"""Load a LeRobot checkpoint (ACT, Diffusion Policy, SmolVLA) and run it on raw env observations.

    policy = LeRobotPolicy(ckpt, device="cuda")
    policy.reset()
    action = policy.act({"top": hwc_uint8}, state_vector, task="...")   # -> np.ndarray (action_dim,)

``ckpt`` may be a RUN_DIR (uses train/checkpoints/last), a checkpoints/<step> dir, or a
pretrained_model dir. Images are given by camera name (the dataset key without the
``observation.images.`` prefix); they are resized to the training resolution for ACT and DP
(SmolVLA resizes internally). The checkpoint's own pre/post processors (normalization, SmolVLA
camera renaming and tokenization) are used, as in lerobot-eval.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import numpy as np
import torch


def resolve_checkpoint(ckpt: str | Path) -> Path:
    p = Path(ckpt).expanduser().resolve()
    for cand in (p, p / "pretrained_model", p / "train" / "checkpoints" / "last" / "pretrained_model",
                 p / "checkpoints" / "last" / "pretrained_model"):
        if (cand / "config.json").is_file() and (cand / "model.safetensors").is_file():
            return cand
    raise FileNotFoundError(f"no LeRobot pretrained_model under {p}")


def find_policy_json(model_dir: Path) -> dict:
    for parent in model_dir.parents:
        f = parent / "policy.json"
        if f.is_file():
            return json.loads(f.read_text())
    return {}


def _saved_rename_map(model_dir: Path):
    """The camera rename map saved in the checkpoint's policy_preprocessor.json (None if there is none)."""
    f = model_dir / "policy_preprocessor.json"
    if not f.is_file():
        return None
    for step in json.loads(f.read_text()).get("steps", []):
        if step.get("registry_name") == "rename_observations_processor":
            return dict((step.get("config") or {}).get("rename_map") or {})
    return None


class LeRobotPolicy:
    def __init__(self, ckpt: str | Path, device: str = "cuda", overrides: Mapping[str, object] | None = None):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.model_dir = resolve_checkpoint(ckpt)
        self.meta = find_policy_json(self.model_dir)
        cfg = PreTrainedConfig.from_pretrained(self.model_dir)
        cfg.device = device
        for k, v in (overrides or {}).items():
            setattr(cfg, k, v)
        self.cfg = cfg
        policy_cls = get_policy_class(cfg.type)
        self.policy = policy_cls.from_pretrained(self.model_dir, config=cfg)
        self.policy.to(device).eval()
        rename_map = (self.meta.get("recipe") or {}).get("rename_map")
        if rename_map is None and not self.meta:   # a released checkpoint (no policy.json): its own saved map
            rename_map = _saved_rename_map(self.model_dir)
        if rename_map is None:   # an explicit {} (e.g. smolvla_paper: a VLM-only init keeps the dataset's camera names) is kept
            rename_map = {}
            if cfg.type == "smolvla":
                cams = (self.meta.get("dataset") or {}).get("cameras") or []
                rename_map = {c: f"observation.images.camera{i + 1}" for i, c in enumerate(cams[:3])}
        self.rename_map = rename_map
        self.pre, self.post = make_pre_post_processors(
            cfg, pretrained_path=str(self.model_dir),
            preprocessor_overrides={"device_processor": {"device": device},
                                    "rename_observations_processor": {"rename_map": rename_map}})
        self.device = device
        # training resolution per raw camera key (ACT/DP); SmolVLA pads/resizes itself
        inverse = {v: k for k, v in rename_map.items()}
        self.image_shapes = {}
        for key, ft in cfg.input_features.items():
            if key.startswith("observation.images."):
                if rename_map and key not in inverse:
                    continue  # e.g. SmolVLA base's camera3 when the dataset has fewer cameras
                raw = inverse.get(key, key)
                self.image_shapes[raw] = tuple(ft.shape)  # (C, H, W)
        st = cfg.input_features.get("observation.state")
        self.state_dim = int(st.shape[0]) if st is not None else 0

    @property
    def camera_keys(self) -> list[str]:
        return [k.removeprefix("observation.images.") for k in self.image_shapes]

    def reset(self) -> None:
        self.policy.reset()
        if hasattr(self.pre, "reset"):
            self.pre.reset()

    def _image(self, img: np.ndarray, key: str) -> torch.Tensor:
        img = np.ascontiguousarray(img)
        if self.cfg.type != "smolvla" and key in self.image_shapes:
            _, h, w = self.image_shapes[key]
            if img.shape[:2] != (h, w):
                import cv2
                img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        t = torch.from_numpy(img).permute(2, 0, 1).float().div_(255.0)
        return t.unsqueeze(0)

    @torch.inference_mode()
    def act(self, images: Mapping[str, np.ndarray], state: np.ndarray, task: str = "") -> np.ndarray:
        obs = {f"observation.images.{k}": self._image(v, f"observation.images.{k}") for k, v in images.items()}
        obs["observation.state"] = torch.as_tensor(np.asarray(state, dtype=np.float32)).unsqueeze(0)
        obs["task"] = [task]
        obs = self.pre(obs)
        action = self.policy.select_action(obs)
        action = self.post(action)
        return action.squeeze(0).float().cpu().numpy()
