"""Thin state-only bridge to the unmodified LeRobot v0.4.4 ACT source.

LeRobot's top-level package imports its full dataset / hardware stack. Only the ACT module is needed, so this loader supplies the three tiny interface modules ACT imports and executes
the cloned upstream file verbatim. No transformer code is copied or edited here.
"""
from dataclasses import dataclass
import importlib.util
import os
from pathlib import Path
import sys
import types

import torch
from torch import nn

ACTION = "action"
OBS_ENV_STATE = "observation.environment_state"
OBS_IMAGES = "observation.images"
OBS_STATE = "observation.state"


@dataclass
class Feature:
    shape: tuple


@dataclass
class StateACTConfig:
    obs_dim: int
    action_dim: int
    chunk_size: int = 40
    n_action_steps: int = 1
    dim_model: int = 256
    n_heads: int = 8
    dim_feedforward: int = 1024
    n_encoder_layers: int = 2
    n_decoder_layers: int = 1
    n_vae_encoder_layers: int = 2
    latent_dim: int = 32
    dropout: float = 0.1
    kl_weight: float = 10.0
    use_vae: bool = True
    pre_norm: bool = False
    feedforward_activation: str = "relu"
    temporal_ensemble_coeff: float | None = 0.01
    optimizer_lr_backbone: float = 1e-5
    vision_backbone: str = "resnet18"
    pretrained_backbone_weights: str | None = None
    replace_final_stride_with_dilation: bool = False

    def __post_init__(self):
        # LeRobot needs environment_state to establish batch size, and robot_state to condition
        # the CVAE. For flat low-dimensional observations they intentionally contain the
        # same vector.
        self.robot_state_feature = Feature((self.obs_dim,))
        self.env_state_feature = Feature((self.obs_dim,))
        self.action_feature = Feature((self.action_dim,))
        self.image_features = []

    def validate_features(self):
        return None


class ImageACTConfig(StateACTConfig):
    """Native LeRobot ACT visual path: shared ResNet18 plus proprio, no object state."""
    def __init__(self, obs_dim, action_dim, image_keys, **kwargs):
        super().__init__(obs_dim, action_dim, **kwargs)
        self.image_features = {key: Feature((3, 84, 84)) for key in image_keys}
        self.env_state_feature = None


class _PreTrainedPolicy(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config


def _lerobot_src() -> Path:
    """src/ of a LeRobot v0.4.4 checkout ($LEROBOT_V044_SRC, the checkout root or its src/); without the variable,
    the directory holding the installed `lerobot` package (LeRobot 0.4.4 in the policy interpreter)."""
    if not os.environ.get("LEROBOT_V044_SRC"):
        import importlib.util
        spec = importlib.util.find_spec("lerobot")
        if spec is None or not spec.submodule_search_locations:
            raise RuntimeError("LeRobot 0.4.4 not found: install it or set LEROBOT_V044_SRC to its checkout")
        return Path(list(spec.submodule_search_locations)[0]).parent
    root = Path(os.environ["LEROBOT_V044_SRC"]).expanduser()
    return root / "src" if (root / "src" / "lerobot").is_dir() else root


def _load_upstream():
    name = "_lerobot_act_v044"
    if name in sys.modules:
        return sys.modules[name]
    stubs = {
        "lerobot.policies.act.configuration_act": {"ACTConfig": StateACTConfig},
        "lerobot.policies.pretrained": {"PreTrainedPolicy": _PreTrainedPolicy},
        "lerobot.utils.constants": dict(ACTION=ACTION, OBS_ENV_STATE=OBS_ENV_STATE,
                                         OBS_IMAGES=OBS_IMAGES, OBS_STATE=OBS_STATE),
    }
    for module_name, attrs in stubs.items():
        module = types.ModuleType(module_name)
        for key, value in attrs.items():
            setattr(module, key, value)
        sys.modules[module_name] = module
    path = _lerobot_src() / "lerobot" / "policies" / "act" / "modeling_act.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


UPSTREAM = _load_upstream()


def make_image_transforms(enable: bool = True):
    """LeRobot v0.4.4's own training-time image augmentation (datasets/transforms.py, ImageTransformsConfig
    defaults: up to 3 of brightness, contrast, saturation, hue, sharpness, small random affine per frame).
    LeRobot applies it in the dataset, per camera image, to float CHW images in [0, 1]."""
    name = "_lerobot_transforms_v044"
    if name not in sys.modules:
        path = _lerobot_src() / "lerobot" / "datasets" / "transforms.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    T = sys.modules[name]
    # LeRobot 0.4.4 targets torchvision >= 0.21 (custom transforms define `transform` / `make_params`);
    # torchvision 0.20 calls `_transform` / `_get_params`: alias them so its SharpnessJitter runs unchanged
    for cls in (T.SharpnessJitter,):
        if "transform" in cls.__dict__ and "_transform" not in cls.__dict__:
            cls._transform = cls.transform
        if "make_params" in cls.__dict__ and "_get_params" not in cls.__dict__:
            cls._get_params = cls.make_params
    return T.ImageTransforms(T.ImageTransformsConfig(enable=enable))
ACT = UPSTREAM.ACT
ACTTemporalEnsembler = UPSTREAM.ACTTemporalEnsembler


def make_batch(obs, actions=None, is_pad=None):
    batch = {OBS_STATE: obs, OBS_ENV_STATE: obs}
    if actions is not None:
        batch[ACTION] = actions
        batch["action_is_pad"] = is_pad
    return batch


def make_image_batch(obs, images, image_keys, actions=None, is_pad=None):
    # Training uses LeRobot's underlying ACT module directly (rather than ACTPolicy), so do
    # the tiny ACTPolicy adapter step here as well.
    batch = {OBS_STATE: obs, OBS_IMAGES: images}
    batch.update(dict(zip(image_keys, images)))
    if actions is not None:
        batch[ACTION] = actions
        batch["action_is_pad"] = is_pad
    return batch


def loss(model, batch, kl_weight=10.0):
    pred, (mu, logvar) = model(batch)
    valid = ~batch["action_is_pad"].unsqueeze(-1)
    # This is LeRobot's exact reduction (padding positions become zero before global mean).
    l1 = (torch.nn.functional.l1_loss(batch[ACTION], pred, reduction="none") * valid).mean()
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
    return l1 + kl_weight * kl, {"l1": l1.detach(), "kl": kl.detach()}
