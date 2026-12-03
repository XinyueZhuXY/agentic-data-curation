"""Compact ACT with a shared ResNet18 + spatial-softmax two-camera frontend."""
import torch
from torch import nn
import torchvision

import act_model


class SpatialSoftmax(nn.Module):
    def forward(self, x):
        b, c, h, w = x.shape
        prob = torch.softmax(x.reshape(b, c, h * w), dim=-1)
        yy, xx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device),
                                torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        return torch.cat([(prob * xx.flatten()).sum(-1),
                          (prob * yy.flatten()).sum(-1)], dim=-1)


class ImageACT(nn.Module):
    def __init__(self, proprio_dim, action_dim, num_cameras=2, image_crop=76, **act_cfg):
        super().__init__()
        net = torchvision.models.resnet18(weights=None)
        self.backbone = nn.Sequential(*list(net.children())[:-2])
        self.keypoint_proj = nn.Conv2d(512, 32, 1)
        self.spatial = SpatialSoftmax()
        self.num_cameras, self.image_crop = num_cameras, image_crop
        encoded_dim = act_cfg.get("hidden_dim", 256)
        self.fuse = nn.Sequential(nn.Linear(num_cameras * 64 + proprio_dim, encoded_dim),
                                  nn.LayerNorm(encoded_dim), nn.ReLU(inplace=True))
        self.act = act_model.ACT(encoded_dim, action_dim, **act_cfg)

    def _crop(self, x):
        size = self.image_crop
        if x.shape[-1] == size and x.shape[-2] == size:
            return x
        if self.training:
            top = torch.randint(0, x.shape[-2] - size + 1, (1,), device=x.device).item()
            left = torch.randint(0, x.shape[-1] - size + 1, (1,), device=x.device).item()
        else:
            top, left = (x.shape[-2] - size) // 2, (x.shape[-1] - size) // 2
        return x[..., top:top + size, left:left + size]

    def encode(self, proprio, images):
        features = []
        for image in images:
            x = self._crop(image)
            x = self.backbone(x)
            features.append(self.spatial(self.keypoint_proj(x)))
        return self.fuse(torch.cat([proprio] + features, dim=-1))

    def forward(self, proprio, images, actions=None, is_pad=None):
        return self.act(self.encode(proprio, images), actions, is_pad)
