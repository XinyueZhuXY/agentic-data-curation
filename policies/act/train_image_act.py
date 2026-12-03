#!/usr/bin/env python3
"""Train image ACT (LeRobot v0.4.4 ACT model, or a compact variant) on a robomimic-layout HDF5 with RGB observations.

Called by policies/act/train.py with the fixed recipe policies/recipes/act_lerobot.yaml; run with this directory as cwd."""
import argparse
import json
import math
import os
import time
import bisect

import h5py
import numpy as np
import torch
import robomimic.utils.obs_utils as ObsUtils

import act_model as AM
import image_act_model as IAM
import lerobot_act_model as LA

PROP_KEYS = ["robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos"]
IMAGE_KEYS = ["agentview_image", "robot0_eye_in_hand_image"]


class ImageChunkDataset(torch.utils.data.Dataset):
    """One RGB observation at t plus actions[t:t+chunk].

    SequenceDataset loads an RGB sequence of length ``chunk`` even though ACT observes only
    its first frame. That made image decoding the bottleneck (80 images/sample for 2 cams).
    """
    def __init__(self, path, chunk, transform=None):
        self.path, self.chunk, self.transform = path, chunk, transform
        self.h5 = h5py.File(path, "r")
        self.demos = sorted(self.h5["data"], key=lambda x: int(x.split("_")[1]))
        self.lengths = [len(self.h5[f"data/{d}/actions"]) for d in self.demos]
        self.ends = np.cumsum(self.lengths).tolist()

    def __len__(self): return self.ends[-1]

    def __getitem__(self, index):
        di = bisect.bisect_right(self.ends, index)
        start = 0 if di == 0 else self.ends[di - 1]
        t, n, d = index - start, self.lengths[di], self.demos[di]
        g = self.h5[f"data/{d}"]
        obs = {k: g[f"obs/{k}"][t] for k in PROP_KEYS}
        for k in IMAGE_KEYS:      # uint8 HWC -> float CHW in [0, 1], then LeRobot's augmentation per camera
            img = torch.from_numpy(np.ascontiguousarray(g[f"obs/{k}"][t])).permute(2, 0, 1).float() / 255.0
            obs[k] = self.transform(img) if self.transform is not None else img
        end = min(t + self.chunk, n)
        actions = np.zeros((self.chunk, g["actions"].shape[-1]), dtype=np.float32)
        actions[:end-t] = g["actions"][t:end]
        mask = np.zeros((self.chunk, 1), dtype=np.bool_); mask[:end-t] = True
        return {"obs": obs, "actions": actions, "pad_mask": mask}


def dataset(path, chunk, transform=None):
    ObsUtils.initialize_obs_utils_with_obs_specs(
        {"obs": {"low_dim": PROP_KEYS, "rgb": IMAGE_KEYS}})
    return ImageChunkDataset(path, chunk, transform)


def first(batch, key, device):
    return batch["obs"][key].float().to(device, non_blocking=True)


def image_first(batch, key, device):
    # the dataset already returns float BCHW in [0, 1] (augmented when --augment)
    return first(batch, key, device)


def main():
    global PROP_KEYS, IMAGE_KEYS      # set from --proprio_keys/--image_keys; read by the dataset (forked loader workers too)
    p = argparse.ArgumentParser()
    p.add_argument("--backend", choices=["compact", "lerobot"], required=True)
    p.add_argument("--dataset", required=True); p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--steps_per_epoch", type=int, default=100)
    p.add_argument("--chunk", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=256,
                   help="epochs are a fixed number of steps, so this sets how much data an epoch sees")
    p.add_argument("--num_workers", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-4); p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--kl_weight", type=float, default=10.0)
    p.add_argument("--hidden_dim", type=int, default=256); p.add_argument("--dim_feedforward", type=int, default=1024)
    p.add_argument("--enc_layers", type=int, default=2); p.add_argument("--dec_layers", type=int, default=4)
    p.add_argument("--vae_layers", type=int, default=2); p.add_argument("--save_every", type=int, default=100)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--warmup_steps", type=int, default=0, help="linear warm-up steps (0 = none)")
    p.add_argument("--cosine", action="store_true", help="cosine-decay the lr after warm-up, down to 0.1 x")
    p.add_argument("--decay_steps", type=int, default=0,
                   help="without --cosine: hold the lr constant after warm-up, then decay it to 0.1 x over the run's "
                        "last DECAY_STEPS steps (warmup-stable-decay; 0 = constant to the end)")
    p.add_argument("--decay_shape", choices=["sqrt", "linear"], default="sqrt",
                   help="decay multiplier 0.1 + 0.9 (1 - sqrt(t)) or 0.1 + 0.9 (1 - t), t from 0 to 1 over the decay")
    p.add_argument("--resume", default=None,
                   help="continue from this checkpoint: its weights, optimizer state, epoch and norm_stats.json; "
                        "--epochs is then the epoch to end at (checkpoints keep the global epoch numbers)")
    p.add_argument("--max_grad_norm", type=float, default=0.0, help="gradient clipping (0 = off)")
    p.add_argument("--lr_backbone", type=float, default=None,
                   help="lerobot: learning rate of the ResNet backbone (LeRobot default 1e-5; default: --lr)")
    p.add_argument("--pretrained_backbone", default=None,
                   help="lerobot: torchvision weights for the backbone, e.g. ResNet18_Weights.IMAGENET1K_V1 "
                        "(the LeRobot default); images are then normalised with ImageNet mean/std")
    p.add_argument("--augment", action="store_true",
                   help="LeRobot's training image augmentation (ImageTransformsConfig defaults, enable=True)")
    p.add_argument("--augment_device", choices=["cpu", "gpu"], default="gpu",
                   help="where the augmentation runs: cpu = LeRobot's own ImageTransforms in the loader workers; gpu = "
                        "batched_lerobot_aug.augment, the same distribution and ops batched on the GPU (frees the CPU)")
    p.add_argument("--amp", action="store_true",
                   help="bf16 autocast (on GPUs without native bf16, compute capability < 8.0, the run uses fp32). A100-class hardware runs bf16 natively so no GradScaler "
                        "is needed: master weights and the optimizer stay fp32, only the "
                        "forward/backward math is bf16. It changes numerics slightly, so a run "
                        "with it is not bit-comparable against one without.")
    p.add_argument("--proprio_keys", default=",".join(PROP_KEYS), help="comma-separated obs keys for proprio")
    p.add_argument("--image_keys", default=",".join(IMAGE_KEYS), help="comma-separated obs keys for images")
    p.add_argument("--student_env", choices=["robosuite", "yam"], default="robosuite",
                   help="saved in the checkpoint for image_act_policy.py: robosuite images are "
                        "flipped and actions clipped to [-1, 1]; yam (absolute joint radians) does neither")

    args = p.parse_args()
    if args.cosine and args.decay_steps:
        p.error("--decay_steps is for the constant schedule; drop --cosine")
    PROP_KEYS = [k for k in args.proprio_keys.split(",") if k]
    IMAGE_KEYS = [k for k in args.image_keys.split(",") if k]
    torch.manual_seed(args.seed); np.random.seed(args.seed); os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.amp and not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8):
        # bf16 autocast needs native bf16 (compute capability 8.0+); elsewhere it is emulated and many times slower
        print("--amp: this GPU has no native bf16 (compute capability < 8.0), training in fp32", flush=True)
        args.amp = False
    cpu_aug = args.augment and args.augment_device == "cpu"
    ds = dataset(args.dataset, args.chunk, LA.make_image_transforms() if cpu_aug else None)
    gpu_aug = args.augment and not cpu_aug
    if gpu_aug:
        import batched_lerobot_aug as BA
    # images are read from the hdf5 per sample: use several loader workers
    loader = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, drop_last=True, pin_memory=torch.cuda.is_available(),
        persistent_workers=args.num_workers > 0,
        prefetch_factor=4 if args.num_workers > 0 else None)

    props, acts = [], []
    with h5py.File(args.dataset, "r") as f:
        for demo in ds.demos:
            props.append(np.concatenate([f[f"data/{demo}/obs/{k}"][()] for k in PROP_KEYS], -1))
            acts.append(f[f"data/{demo}/actions"][()])
    props, acts = np.concatenate(props), np.concatenate(acts)
    stats = dict(prop_mean=props.mean(0).tolist(), prop_std=(props.std(0)+1e-6).tolist(),
        act_mean=acts.mean(0).tolist(), act_std=(acts.std(0)+1e-6).tolist(),
        proprio_keys=PROP_KEYS, image_keys=IMAGE_KEYS, chunk=args.chunk,
        proprio_dim=props.shape[-1], action_dim=acts.shape[-1], backend=args.backend)
    resume = torch.load(args.resume, map_location="cpu", weights_only=False) if args.resume else None
    if resume is not None:   # the resumed model keeps the normalisation it was trained with
        src = json.load(open(os.path.join(os.path.dirname(os.path.abspath(args.resume)), "norm_stats.json")))
        if src.get("image_keys") != IMAGE_KEYS or src.get("proprio_keys") != PROP_KEYS:
            raise SystemExit("--resume: the checkpoint was trained on other image/proprio keys")
        stats = {k: v for k, v in src.items() if k != "imagenet_norm"}
    json.dump(stats, open(os.path.join(args.out, "norm_stats.json"), "w"), indent=1)
    pm = torch.tensor(stats["prop_mean"], dtype=torch.float32, device=device)
    ps = torch.tensor(stats["prop_std"], dtype=torch.float32, device=device)
    am = torch.tensor(stats["act_mean"], dtype=torch.float32, device=device)
    ast = torch.tensor(stats["act_std"], dtype=torch.float32, device=device)

    common = dict(chunk=args.chunk, hidden_dim=args.hidden_dim, nheads=8,
                  enc_layers=args.enc_layers, dec_layers=args.dec_layers,
                  dim_feedforward=args.dim_feedforward)
    if args.backend == "compact":
        model = IAM.ImageACT(stats["proprio_dim"], stats["action_dim"], **common).to(device)
    else:
        cfg = LA.ImageACTConfig(stats["proprio_dim"], stats["action_dim"], IMAGE_KEYS,
            chunk_size=args.chunk, dim_model=args.hidden_dim,
            dim_feedforward=args.dim_feedforward, n_encoder_layers=args.enc_layers,
            n_decoder_layers=args.dec_layers, n_vae_encoder_layers=args.vae_layers,
            kl_weight=args.kl_weight)
        cfg.pretrained_backbone_weights = args.pretrained_backbone
        model = LA.ACT(cfg).to(device)
    # LeRobot ACTPolicy.get_optim_params: the backbone gets its own learning rate
    lr_bb = args.lr if args.lr_backbone is None else args.lr_backbone
    groups = [{"params": [p_ for n_, p_ in model.named_parameters() if not n_.startswith("backbone") and p_.requires_grad]},
              {"params": [p_ for n_, p_ in model.named_parameters() if n_.startswith("backbone") and p_.requires_grad],
               "lr": lr_bb}]
    opt = torch.optim.AdamW([g for g in groups if g["params"]], lr=args.lr, weight_decay=args.weight_decay)
    start_epoch = 0
    if resume is not None:
        model.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        for g, lr in zip(opt.param_groups, [args.lr, lr_bb]):   # this run's lrs, not the saved (scheduled) ones
            g["lr"] = g["initial_lr"] = lr
        start_epoch = int(resume["epoch"])
        if args.epochs <= start_epoch:
            raise SystemExit(f"--resume: the checkpoint is at epoch {start_epoch}; --epochs must be larger")
        print(f"resumed {args.resume} at epoch {start_epoch}", flush=True)
        del resume
    total_steps = args.epochs * args.steps_per_epoch
    start_step = start_epoch * args.steps_per_epoch
    def lr_factor(step):   # step counts from the start of training, across resumes
        if args.warmup_steps and step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        if args.cosine:
            t = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * t))
        if args.decay_steps and step >= total_steps - args.decay_steps:
            t = min(1.0, (step - (total_steps - args.decay_steps)) / args.decay_steps)
            return 0.1 + 0.9 * (1 - (math.sqrt(t) if args.decay_shape == "sqrt" else t))
        return 1.0
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s + start_step))
    img_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    img_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    imagenet = args.backend == "lerobot" and bool(args.pretrained_backbone)
    stats["imagenet_norm"] = imagenet
    json.dump(stats, open(os.path.join(args.out, "norm_stats.json"), "w"), indent=1)
    print(f"{args.backend} image ACT: {sum(x.numel() for x in model.parameters())/1e6:.2f}M params, "
          f"{len(ds)} samples", flush=True)
    t0 = time.time()
    for epoch in range(start_epoch + 1, args.epochs + 1):
        model.train(); sums=np.zeros(3); n=0
        for step, batch in enumerate(loader, 1):
            prop = (torch.cat([first(batch,k,device) for k in PROP_KEYS], -1)-pm)/ps
            images = [image_first(batch,k,device) for k in IMAGE_KEYS]
            if gpu_aug:                 # independent random transforms for every image, as in LeRobot's dataset
                images = [BA.augment(x) for x in images]
            if imagenet:
                images = [(x - img_mean) / img_std for x in images]
            action = (batch["actions"].float().to(device, non_blocking=True)-am)/ast
            is_pad = ~batch["pad_mask"].to(device).squeeze(-1).bool()
            # autocast covers the forward only; the loss reduces in fp32 (bf16 makes a
            # collapsed KL round negative, which is impossible and skews the reported loss).
            if args.backend == "compact":
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                    pred, mu, lv = model(prop, images, action, is_pad)
                loss, l1, kl = AM.act_loss(pred.float(), action, is_pad, mu.float(), lv.float(),
                                           args.kl_weight)
            else:
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.amp):
                    pred, (mu, lv) = model(LA.make_image_batch(prop, images, IMAGE_KEYS, action, is_pad))
                valid = (~is_pad).unsqueeze(-1)
                l1 = (torch.nn.functional.l1_loss(action, pred.float(), reduction="none") * valid).mean()
                mu, lv = mu.float(), lv.float()
                kl = (-0.5 * (1 + lv - mu.pow(2) - lv.exp())).sum(-1).mean()
                loss = l1 + args.kl_weight * kl
            opt.zero_grad(set_to_none=True); loss.backward()
            if args.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            opt.step(); sched.step()
            sums += [loss.item(), l1.item(), kl.item()]; n += 1
            if step >= args.steps_per_epoch: break
        print(json.dumps({"Epoch": epoch, "Loss": sums[0] / n}), flush=True)
        if epoch == start_epoch + 1 or epoch % 10 == 0:
            print(f"Epoch {epoch}/{args.epochs} loss={sums[0]/n:.4f} l1={sums[1]/n:.4f} "
                  f"kl={sums[2]/n:.4f} lr={opt.param_groups[0]['lr']:.2e} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        if epoch % args.save_every == 0 or epoch == args.epochs:
            cfg = vars(args).copy(); cfg.update(proprio_dim=stats["proprio_dim"], action_dim=stats["action_dim"],
                                                 image_keys=IMAGE_KEYS, proprio_keys=PROP_KEYS, imagenet_norm=imagenet,
                                                 student_env=args.student_env)
            torch.save({"model":model.state_dict(), "optimizer":opt.state_dict(), "epoch":epoch, "cfg":cfg},
                       os.path.join(args.out, f"model_epoch_{epoch}.pt"))


if __name__ == "__main__": main()
