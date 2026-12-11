"""Conditional flow matching (rectified flow) on fixed-length padded glyph sequences, DiT-style backbone."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .data import CLS_END
from .nn import AdaBlock, sinusoidal


class FlowTransformer(nn.Module):
    NCLS = 4  # draw, lift, end, pad

    def __init__(self, vocab, cont_dim, Tmax, d=256, layers=8, heads=8, p_uncond=0.1):
        super().__init__()
        self.cont_dim, self.Tmax, self.d, self.p_uncond = cont_dim, Tmax, d, p_uncond
        self.cin = cont_dim + self.NCLS
        self.inp = nn.Linear(self.cin, d)
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.pos_c = nn.Embedding(32, d)
        self.pos_i = nn.Parameter(torch.randn(1, Tmax, d) * 0.02)
        self.tmlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.blocks = nn.ModuleList([AdaBlock(d, heads) for _ in range(layers)])
        self.fln = nn.LayerNorm(d, elementwise_affine=False)
        self.fmod = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, self.cin)
        for m in (self.out, self.fmod):
            nn.init.zeros_(m.weight)
            nn.init.zeros_(m.bias)

    def net(self, xt, t, chars, drop):
        B, U = chars.shape
        seq = torch.cat([self.tok(chars) + self.pos_c(torch.arange(U, device=xt.device))[None],
                         self.inp(xt) + self.pos_i[:, :xt.shape[1]]], 1)
        keep = torch.cat([(chars > 0) & ~drop[:, None], torch.ones(B, xt.shape[1], dtype=torch.bool, device=xt.device)], 1)
        mask = keep[:, None, None, :]
        c = self.tmlp(sinusoidal(t * 1000, self.d))
        for b in self.blocks:
            seq = b(seq, c, mask)
        sh, sc = self.fmod(F.silu(c))[:, None].chunk(2, -1)
        return self.out(self.fln(seq[:, U:]) * (1 + sc) + sh)

    def target(self, batch):
        cls = batch["cls"]  # padded with 3
        oh = F.one_hot(cls.clamp(0, 3), self.NCLS).float() * 2 - 1
        return torch.cat([batch["x"], oh], -1)

    def loss(self, batch):
        x1 = self.target(batch)
        B = x1.shape[0]
        x0 = torch.randn_like(x1)
        t = torch.rand(B, device=x1.device)
        xt = (1 - t[:, None, None]) * x0 + t[:, None, None] * x1
        drop = torch.rand(B, device=x1.device) < self.p_uncond
        v = self.net(xt, t, batch["chars"], drop)
        loss = F.mse_loss(v, x1 - x0)
        return loss, {"mse": loss.item()}

    @torch.no_grad()
    def generate(self, chars, max_len=None, steps=50, cfg=1.5):
        B, dev = chars.shape[0], chars.device
        x = torch.randn(B, self.Tmax, self.cin, device=dev)
        nodrop, drop = torch.zeros(B, dtype=torch.bool, device=dev), torch.ones(B, dtype=torch.bool, device=dev)
        for i in range(steps):
            t = torch.full((B,), i / steps, device=dev)
            vc = self.net(x, t, chars, nodrop)
            if cfg == 1.0:
                v = vc
            else:
                vu = self.net(x, t, chars, drop)
                v = vu + cfg * (vc - vu)
            x = x + v / steps
        cont, cls4 = x[..., :self.cont_dim], x[..., self.cont_dim:].argmax(-1)
        cls = cls4.clamp(max=2).clone()
        lens = torch.empty(B, dtype=torch.long, device=dev)
        for b in range(B):
            stop = (cls4[b] >= 2).nonzero()
            if len(stop) == 0:
                n = self.Tmax
            elif cls4[b, stop[0, 0]] == 2:
                n = int(stop[0, 0]) + 1
            else:
                n = max(int(stop[0, 0]), 1)
            cls[b, n - 1] = CLS_END
            lens[b] = n
        return {"x": cont, "cls": cls, "lens": lens}
