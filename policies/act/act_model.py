#!/usr/bin/env python3
"""State-only ACT (Action Chunking Transformer) for robosuite / MimicGen low-dim tasks.

The transformer itself is the ORIGINAL one, imported unmodified from
`detr/models/transformer.py` of the ACT repository ($ALOHA_ACT_ROOT) (Zhao et al., "Learning Fine-Grained
Bimanual Manipulation with Low-Cost Hardware", which took it from DETR). Nothing upstream is
edited, so it stays diffable against the reference implementation.

What this file adds is the head, because upstream's `DETRVAE` hard-codes ALOHA's dimensions:

    self.input_proj_robot_state = nn.Linear(14, hidden_dim)   # 14 = two 7-DoF arms
    self.input_proj_env_state   = nn.Linear(7,  hidden_dim)
    self.encoder_action_proj    = nn.Linear(14, hidden_dim)
    self.action_head            = nn.Linear(hidden_dim, state_dim)   # action_dim, misnamed

Our observation is a single flat low-dim vector (object pose + proprioception, 37-59 dims
depending on task) and the action is the 7-dim OSC command, so every one of those has to be
parameterised. Upstream also always builds an image backbone path; there are no images here.

Architecture, unchanged from the paper:

  CVAE encoder (training only)   [CLS, obs, a_1..a_k] -> transformer encoder -> mu, logvar
  latent z ~ N(mu, logvar), 32-dim; at inference z = 0 (the paper's deterministic mode)
  decoder                        [z, obs] -> transformer decoder with k learned queries
                                 -> k actions

Loss is L1 on the chunk plus `kl_weight` * KL, as in the paper. L1 rather than L2 is the
paper's own choice and matters: L2 on a multimodal action distribution averages the modes.
"""
import numpy as np
import torch
from torch import nn


def _upstream():
    """Import the reference transformer without permanently polluting sys.path."""
    import os
    import sys
    d = os.path.join(os.environ["ALOHA_ACT_ROOT"], "detr")
    if d not in sys.path:
        sys.path.insert(0, d)
    from models.transformer import (Transformer, TransformerEncoder,  # noqa: E402
                                    TransformerEncoderLayer)
    return Transformer, TransformerEncoder, TransformerEncoderLayer


def sinusoid_table(n_position, d_hid):
    """Fixed positional encoding for the CVAE encoder. Copied from upstream's detr_vae.py so
    that this file does not have to import it -- that module pulls in the ResNet backbone and
    with it torchvision, for an image path we never use."""
    tab = np.array([[pos / np.power(10000, 2 * (j // 2) / d_hid) for j in range(d_hid)]
                    for pos in range(n_position)])
    tab[:, 0::2] = np.sin(tab[:, 0::2])
    tab[:, 1::2] = np.cos(tab[:, 1::2])
    return torch.FloatTensor(tab).unsqueeze(0)


class ACT(nn.Module):
    """ACT over a flat observation vector.

    Args:
        obs_dim:     width of the observation vector
        action_dim:  width of one action
        chunk:       actions predicted per forward pass (`num_queries` in the paper)
        hidden_dim, nheads, enc_layers, dec_layers, dim_feedforward, dropout: transformer size
        latent_dim:  CVAE latent width (paper uses 32)
    """

    def __init__(self, obs_dim, action_dim, chunk=40, hidden_dim=256, nheads=8,
                 enc_layers=2, dec_layers=4, dim_feedforward=1024, dropout=0.1,
                 latent_dim=32):
        super().__init__()
        Transformer, TransformerEncoder, TransformerEncoderLayer = _upstream()
        self.chunk, self.latent_dim = chunk, latent_dim

        self.transformer = Transformer(
            d_model=hidden_dim, dropout=dropout, nhead=nheads,
            dim_feedforward=dim_feedforward, num_encoder_layers=enc_layers,
            num_decoder_layers=dec_layers, normalize_before=False,
            return_intermediate_dec=True)

        # CVAE encoder: its own stack, as in the paper (not the decoder's encoder)
        layer = TransformerEncoderLayer(hidden_dim, nheads, dim_feedforward, dropout,
                                        "relu", False)
        self.encoder = TransformerEncoder(layer, enc_layers, None)

        self.cls_embed = nn.Embedding(1, hidden_dim)
        self.enc_action_proj = nn.Linear(action_dim, hidden_dim)
        self.enc_obs_proj = nn.Linear(obs_dim, hidden_dim)
        self.latent_proj = nn.Linear(hidden_dim, latent_dim * 2)
        self.register_buffer("pos_table", sinusoid_table(2 + chunk, hidden_dim))

        self.latent_out_proj = nn.Linear(latent_dim, hidden_dim)
        self.obs_proj = nn.Linear(obs_dim, hidden_dim)
        # Two decoder-memory tokens: the latent and the observation. Upstream uses the same
        # two-token layout for its state-only path.
        self.src_pos = nn.Embedding(2, hidden_dim)
        self.query_embed = nn.Embedding(chunk, hidden_dim)
        self.action_head = nn.Linear(hidden_dim, action_dim)

    def forward(self, obs, actions=None, is_pad=None):
        """obs (B, obs_dim); actions (B, chunk, action_dim) during training.

        Returns (a_hat, mu, logvar); mu/logvar are None at inference.
        """
        bs = obs.shape[0]
        if actions is not None:
            a_emb = self.enc_action_proj(actions)                       # B,k,H
            o_emb = self.enc_obs_proj(obs).unsqueeze(1)                 # B,1,H
            cls = self.cls_embed.weight.unsqueeze(0).repeat(bs, 1, 1)   # B,1,H
            enc_in = torch.cat([cls, o_emb, a_emb], dim=1).permute(1, 0, 2)
            pad = torch.cat([torch.zeros(bs, 2, dtype=torch.bool, device=obs.device),
                             is_pad], dim=1)
            pos = self.pos_table.clone().detach().permute(1, 0, 2)
            out = self.encoder(enc_in, pos=pos, src_key_padding_mask=pad)[0]
            info = self.latent_proj(out)
            mu, logvar = info[:, :self.latent_dim], info[:, self.latent_dim:]
            z = mu + (logvar / 2).exp() * torch.randn_like(mu)
        else:
            # The paper evaluates with z fixed at the prior mean, which makes the policy
            # deterministic; sampling here would inject the CVAE's own noise at test time.
            mu = logvar = None
            z = torch.zeros(bs, self.latent_dim, device=obs.device)

        # (B, 2, H): upstream's non-image branch takes batch-first and permutes internally.
        src = torch.stack([self.latent_out_proj(z), self.obs_proj(obs)], dim=1)
        # The decoder returns every layer's output stacked, (n_layers, B, chunk, H).
        # This model reads the last decoder layer (`[-1]`, the DETR convention); upstream reads the
        # first (`[0]`). Use [0] to reproduce upstream exactly.
        hs = self.transformer(src, None, self.query_embed.weight, self.src_pos.weight)[-1]
        return self.action_head(hs), mu, logvar


def act_loss(a_hat, actions, is_pad, mu, logvar, kl_weight=10.0):
    """Paper's loss: L1 over the unpadded chunk plus kl_weight * KL(q||N(0,I))."""
    l1 = (torch.nn.functional.l1_loss(a_hat, actions, reduction="none").mean(-1)
          * (~is_pad)).sum() / (~is_pad).sum().clamp(min=1)
    if mu is None:
        return l1, l1.detach(), torch.zeros((), device=l1.device)
    kl = (-0.5 * (1 + logvar - mu.pow(2) - logvar.exp())).sum(-1).mean()
    return l1 + kl_weight * kl, l1.detach(), kl.detach()


class TemporalEnsembler:
    """The paper's temporal ensembling: at each step average every prediction made for it.

    Query the policy every step; the action for time t has been predicted by the chunks
    starting at t, t-1, ... t-k+1. Older predictions are down-weighted by exp(-m * age).
    Without this, ACT executes a whole chunk open-loop and the seams between chunks show up
    as jerks -- which on a contact-rich task is where things get knocked over.
    """

    def __init__(self, chunk, action_dim, horizon, m=0.01):
        self.chunk, self.m = chunk, m
        self.buf = np.zeros((horizon + chunk, chunk, action_dim), dtype=np.float32)
        self.filled = np.zeros((horizon + chunk, chunk), dtype=bool)
        self.t = 0

    def __call__(self, chunk_pred):
        """chunk_pred (chunk, action_dim) predicted at the current step; returns one action."""
        t = self.t
        for i in range(self.chunk):
            self.buf[t + i, i] = chunk_pred[i]
            self.filled[t + i, i] = True
        idx = np.where(self.filled[t])[0]
        w = np.exp(-self.m * idx)
        a = (self.buf[t, idx] * w[:, None]).sum(0) / w.sum()
        self.t += 1
        return a
