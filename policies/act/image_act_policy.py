"""Inference for an image ACT checkpoint trained by train_image_act.py (recipe policies/recipes/act_lerobot.yaml).

Images: robosuite camera observations are upside down relative to the training images (robomimic's env wrapper
flips them when the dataset is rendered); they are flipped here unless the checkpoint was trained with
student_env=yam, scaled to [0, 1] and, for an ImageNet-pretrained backbone, normalised with the ImageNet mean/std as
in training. Proprio = the checkpoint's proprio keys. Action selection: predict a chunk and execute its first
ACT_N_ACTION_STEPS actions open-loop (default 20), then query again; ACT_N_ACTION_STEPS=0 re-queries every step with
temporal ensembling (ACT_ENSEMBLE_M, default 0.01). Checkpoint: POLICY_CKPT, with norm_stats.json next to it;
device: POLICY_DEVICE (default cpu).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping

import numpy as np

if str(Path(__file__).resolve().parent) not in sys.path:   # act_model, image_act_model, lerobot_act_model
    sys.path.append(str(Path(__file__).resolve().parent))


class Policy:
    _cached: Any = None

    def __init__(self) -> None:
        if Policy._cached is None:
            import torch
            torch.set_num_threads(1)
            device = torch.device(os.environ.get("POLICY_DEVICE", "cpu"))
            path = os.environ["POLICY_CKPT"]
            ckpt = torch.load(path, map_location=device, weights_only=False)
            stats = json.load(open(Path(path).parent / "norm_stats.json"))
            cfg = ckpt["cfg"]
            if cfg["backend"] == "compact":
                import image_act_model as IAM
                model = IAM.ImageACT(cfg["proprio_dim"], cfg["action_dim"], num_cameras=len(cfg["image_keys"]),
                                     chunk=cfg["chunk"], hidden_dim=cfg["hidden_dim"],
                                     dim_feedforward=cfg["dim_feedforward"], enc_layers=cfg["enc_layers"],
                                     dec_layers=cfg["dec_layers"]).to(device)
            else:
                import lerobot_act_model as LA
                model = LA.ACT(LA.ImageACTConfig(
                    cfg["proprio_dim"], cfg["action_dim"], cfg["image_keys"], chunk_size=cfg["chunk"],
                    dim_model=cfg["hidden_dim"], dim_feedforward=cfg["dim_feedforward"],
                    n_encoder_layers=cfg["enc_layers"], n_decoder_layers=cfg["dec_layers"],
                    n_vae_encoder_layers=cfg["vae_layers"])).to(device)
            model.load_state_dict(ckpt["model"]); model.eval()
            Policy._cached = (model, stats, cfg, device)
        self.model, stats, cfg, self.device = Policy._cached
        self.backend = cfg["backend"]
        self.prop_keys, self.image_keys = list(cfg["proprio_keys"]), list(cfg["image_keys"])
        self.chunk, self.action_dim = cfg["chunk"], cfg["action_dim"]
        self.prop_mean = np.asarray(stats["prop_mean"], np.float32); self.prop_std = np.asarray(stats["prop_std"], np.float32)
        self.act_mean = np.asarray(stats["act_mean"], np.float32); self.act_std = np.asarray(stats["act_std"], np.float32)
        self.imagenet = bool(stats.get("imagenet_norm", cfg.get("imagenet_norm", False)))
        # robosuite: raw camera images are upside down vs training, actions are normalised deltas in [-1, 1];
        # yam: images already top-row-first, actions are absolute joint radians
        robosuite = cfg.get("student_env", "robosuite") == "robosuite"
        self.flip, self.clip = robosuite, (1.0 if robosuite else np.inf)
        self.m = float(os.environ.get("ACT_ENSEMBLE_M", "0.01"))
        self.n_action_steps = int(os.environ.get("ACT_N_ACTION_STEPS", "20"))   # 0 = temporal ensembling
        self.queue: list[np.ndarray] = []

    def reset(self) -> None:
        self.queue = []
        if self.backend == "compact":
            import act_model as AM
            self.ensembler = AM.TemporalEnsembler(self.chunk, self.action_dim, 4000, m=self.m)
        else:
            import lerobot_act_model as LA
            self.ensembler = LA.ACTTemporalEnsembler(self.m, self.chunk); self.ensembler.reset()

    def _image(self, raw: np.ndarray):
        import torch
        raw = np.asarray(raw)
        x = torch.as_tensor(np.ascontiguousarray(raw[::-1] if self.flip else raw), dtype=torch.float32,
                            device=self.device)
        x = x.permute(2, 0, 1).unsqueeze(0) / 255.0
        if self.imagenet:
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)
            x = (x - mean) / std
        return x

    def act(self, observation: Mapping[str, Any], state: Mapping[str, Any]) -> np.ndarray:
        import torch
        if self.n_action_steps and self.queue:
            return self.queue.pop(0)
        flat = np.concatenate([np.asarray(observation[k], np.float32).reshape(-1) for k in self.prop_keys])
        prop = torch.as_tensor((flat - self.prop_mean) / self.prop_std, device=self.device).unsqueeze(0)
        images = [self._image(observation[k]) for k in self.image_keys]
        with torch.inference_mode():
            if self.backend == "compact":
                pred = self.model(prop, images)[0][0].cpu().numpy()
            else:
                import lerobot_act_model as LA
                pred = self.model(LA.make_image_batch(prop, images, self.image_keys))[0]
            if self.n_action_steps:          # LeRobot ACTPolicy default: run the chunk open-loop
                chunk = pred[0].cpu().numpy() if hasattr(pred, "cpu") else np.asarray(pred)
                self.queue = [np.clip((a * self.act_std + self.act_mean).astype(np.float64), -self.clip, self.clip)
                              for a in chunk[:self.n_action_steps]]
                return self.queue.pop(0)
            if self.backend == "compact":
                action = self.ensembler(pred)
            else:
                action = self.ensembler.update(pred)[0].cpu().numpy()
        return np.clip((action * self.act_std + self.act_mean).astype(np.float64), -self.clip, self.clip)
