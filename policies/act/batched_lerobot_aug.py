"""Batched GPU version of LeRobot v0.4.4's default training image augmentation (datasets/transforms.py,
ImageTransformsConfig with enable=True), for float images (B, 3, H, W) in [0, 1].

LeRobot applies, to every image independently: RandomSubsetApply over six transforms with equal weights,
n_subset = min(6, max_num_transforms=3) = 3, sampled without replacement (torch.multinomial) and applied in
the configured order (random_order=False):

  brightness  ColorJitter(brightness=(0.8, 1.2))          adjust_brightness: img * f
  contrast    ColorJitter(contrast=(0.8, 1.2))            adjust_contrast:   blend(img, mean(gray(img)), f)
  saturation  ColorJitter(saturation=(0.5, 1.5))          adjust_saturation: blend(img, gray(img), f)
  hue         ColorJitter(hue=(-0.05, 0.05))              adjust_hue:        rotate hue in HSV by f
  sharpness   SharpnessJitter((0.5, 1.5))                 adjust_sharpness:  blend(img, smoothed(img), f)
  affine      RandomAffine(degrees=(-5, 5), translate=(0.05, 0.05)), nearest, fill 0

Factors are drawn uniformly from those ranges, per image. Each operation follows torchvision's functional
definition (torchvision.transforms.v2.functional) so a batch of B images costs a handful of kernels instead of
thousands; test_batched_aug() checks each one against torchvision on the same parameters.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

ORDER = ("brightness", "contrast", "saturation", "hue", "sharpness", "affine")
RANGES = {"brightness": (0.8, 1.2), "contrast": (0.8, 1.2), "saturation": (0.5, 1.5), "hue": (-0.05, 0.05),
          "sharpness": (0.5, 1.5)}
DEGREES, TRANSLATE, N_SUBSET = 5.0, 0.05, 3


def _blend(img1: torch.Tensor, img2: torch.Tensor, ratio: torch.Tensor) -> torch.Tensor:
    return (ratio * img1 + (1.0 - ratio) * img2).clamp(0.0, 1.0)


def _gray(img: torch.Tensor) -> torch.Tensor:
    r, g, b = img.unbind(dim=-3)
    return (0.2989 * r + 0.587 * g + 0.114 * b).unsqueeze(-3)


def brightness(img, f):
    return _blend(img, torch.zeros_like(img), f)


def contrast(img, f):
    mean = _gray(img).mean(dim=(-3, -2, -1), keepdim=True)
    return _blend(img, mean, f)


def saturation(img, f):
    return _blend(img, _gray(img), f)


def _rgb2hsv(image):
    r, g, _ = image.unbind(dim=-3)
    maxc, _ = torch.max(image, dim=-3)
    minc, _ = torch.min(image, dim=-3)
    eqc = maxc == minc
    cr = maxc - minc
    ones = torch.ones_like(maxc)
    s = cr / torch.where(eqc, ones, maxc)
    cr_divisor = torch.where(eqc, ones, cr)
    rc, gc, bc = ((maxc.unsqueeze(-3) - image) / cr_divisor.unsqueeze(-3)).unbind(dim=-3)
    b = image[..., 2, :, :]
    mask_maxc_neq_r = maxc != r
    mask_maxc_eq_g = maxc == g
    hg = rc.add(2.0).sub_(bc).mul_(mask_maxc_eq_g & mask_maxc_neq_r)
    hr = bc.sub_(gc).mul_(~mask_maxc_neq_r)
    hb = gc.add_(4.0).sub_(rc).mul_(mask_maxc_neq_r.logical_and_(mask_maxc_eq_g.logical_not_()))
    h = hr.add_(hg).add_(hb)
    h = h.mul_(1.0 / 6.0).add_(1.0).fmod_(1.0)
    return torch.stack((h, s, maxc), dim=-3)


def _hsv2rgb(img):
    h, s, v = img.unbind(dim=-3)
    h6 = h.mul(6)
    i = torch.floor(h6)
    f = h6.sub_(i)
    i = i.to(dtype=torch.int32)
    sxv = s.mul(v)
    w = v.sub(sxv)
    q = v.sub(sxv.mul(f))
    t = sxv.mul_(f).add_(w)
    mask = i.remainder_(6).unsqueeze(dim=-3) == torch.arange(6, device=i.device).view(-1, 1, 1)
    a1 = torch.stack((v, q, w, w, t, v), dim=-3)
    a2 = torch.stack((t, v, v, q, w, w), dim=-3)
    a3 = torch.stack((w, w, t, v, v, q), dim=-3)
    a4 = torch.stack((a1, a2, a3), dim=-4)
    return (a4.mul_(mask.unsqueeze(dim=-4))).sum(dim=-3)


def hue(img, f):
    hsv = _rgb2hsv(img)
    h, s, v = hsv.unbind(dim=-3)
    h = (h + f.view(-1, 1, 1)).remainder_(1.0)
    return _hsv2rgb(torch.stack((h, s, v), dim=-3))


def sharpness(img, f):
    kernel = torch.ones((3, 3), dtype=img.dtype, device=img.device)
    kernel[1, 1] = 5.0
    kernel = (kernel / kernel.sum()).expand(img.shape[-3], 1, 3, 3)
    blurred = F.conv2d(img, kernel, groups=img.shape[-3])
    degenerate = img.clone()
    degenerate[..., 1:-1, 1:-1] = blurred           # borders keep the original pixels, as in torchvision
    return _blend(img, degenerate, f)


def affine(img, angle_deg, tx, ty):
    """rotation about the image centre and integer-pixel translation, nearest, fill 0. Same inverse matrix
    (_get_inverse_affine_matrix with centre 0, scale 1, no shear) and the same pixel-centre grid (_affine_grid)
    as torchvision's affine on tensors, batched"""
    B, _, H, W = img.shape
    rot = torch.deg2rad(angle_deg)
    cos, sin = torch.cos(rot), torch.sin(rot)
    m = torch.stack([cos, sin, cos * (-tx) + sin * (-ty),
                     -sin, cos, -sin * (-tx) + cos * (-ty)], dim=1).view(B, 2, 3).to(img.dtype)
    d = 0.5
    xs = torch.linspace(-W * 0.5 + d, W * 0.5 + d - 1, steps=W, device=img.device, dtype=img.dtype)
    ys = torch.linspace(-H * 0.5 + d, H * 0.5 + d - 1, steps=H, device=img.device, dtype=img.dtype)
    base = torch.empty(1, H, W, 3, device=img.device, dtype=img.dtype)
    base[..., 0] = xs; base[..., 1] = ys.unsqueeze(-1); base[..., 2] = 1.0
    scale = torch.tensor([0.5 * W, 0.5 * H], device=img.device, dtype=img.dtype)
    rescaled = m.transpose(1, 2) / scale                                     # (B, 3, 2)
    grid = base.view(1, H * W, 3).expand(B, -1, -1).bmm(rescaled).view(B, H, W, 2)
    return F.grid_sample(img, grid, mode="nearest", padding_mode="zeros", align_corners=False)


def augment(img: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """img (B, 3, H, W) float in [0, 1] -> independently augmented images, LeRobot default distribution"""
    B, _, H, W = img.shape
    dev = img.device
    # 3 of the 6 transforms per image, without replacement, equal weights (RandomSubsetApply)
    keys = torch.rand(B, len(ORDER), device=dev, generator=generator)
    chosen = torch.zeros(B, len(ORDER), dtype=torch.bool, device=dev)
    chosen.scatter_(1, keys.topk(N_SUBSET, dim=1).indices, True)
    out = img
    for j, name in enumerate(ORDER):
        sel = chosen[:, j]
        if not sel.any():
            continue
        x = out[sel]
        n = x.shape[0]
        u = torch.rand(n, device=dev, generator=generator)
        if name == "affine":
            angle = (u * 2 - 1) * DEGREES
            max_dx, max_dy = TRANSLATE * W, TRANSLATE * H
            tx = torch.round((torch.rand(n, device=dev, generator=generator) * 2 - 1) * max_dx)
            ty = torch.round((torch.rand(n, device=dev, generator=generator) * 2 - 1) * max_dy)
            y = affine(x, angle, tx, ty)
        else:
            lo, hi = RANGES[name]
            f = lo + (hi - lo) * u
            y = {"brightness": brightness, "contrast": contrast, "saturation": saturation,
                 "hue": hue, "sharpness": sharpness}[name](x, f if name == "hue" else f.view(-1, 1, 1, 1))
        out = out.clone()
        out[sel] = y
    return out


def test_batched_aug(device="cpu") -> None:
    """each batched op vs torchvision.transforms.v2.functional on the same parameters"""
    import torchvision.transforms.v2.functional as TF
    torch.manual_seed(0)
    img = torch.rand(4, 3, 64, 48, device=device)
    f = torch.tensor([0.6, 0.9, 1.1, 1.4], device=device)
    checks = {
        "brightness": (brightness(img, f.view(-1, 1, 1, 1)), [TF.adjust_brightness(img[i], float(f[i])) for i in range(4)]),
        "contrast": (contrast(img, f.view(-1, 1, 1, 1)), [TF.adjust_contrast(img[i], float(f[i])) for i in range(4)]),
        "saturation": (saturation(img, f.view(-1, 1, 1, 1)), [TF.adjust_saturation(img[i], float(f[i])) for i in range(4)]),
        "sharpness": (sharpness(img, f.view(-1, 1, 1, 1)), [TF.adjust_sharpness(img[i], float(f[i])) for i in range(4)]),
    }
    hf = torch.tensor([-0.05, -0.01, 0.02, 0.05], device=device)
    checks["hue"] = (hue(img, hf), [TF.adjust_hue(img[i], float(hf[i])) for i in range(4)])
    ang = torch.tensor([-5.0, -2.0, 1.0, 4.0], device=device)
    tx = torch.tensor([-2.0, 0.0, 1.0, 2.0], device=device); ty = torch.tensor([1.0, -2.0, 0.0, 2.0], device=device)
    checks["affine"] = (affine(img, ang, tx, ty), [TF.affine(img[i], angle=float(ang[i]), translate=[int(tx[i]), int(ty[i])],
                                                             scale=1.0, shear=[0.0, 0.0]) for i in range(4)])
    for name, (mine, ref) in checks.items():
        ref = torch.stack(ref)
        diff = (mine - ref).abs()
        print(f"{name:10s} max abs diff {diff.max().item():.2e}  share of pixels differing > 1e-3: "
              f"{(diff > 1e-3).float().mean().item():.4f}")


if __name__ == "__main__":
    test_batched_aug()
