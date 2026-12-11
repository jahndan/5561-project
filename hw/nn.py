import math
import torch
import torch.nn as nn
import torch.nn.functional as F

LOG2PI = math.log(2 * math.pi)


class MDNHead(nn.Module):
    """Mixture of K components; each component is a product over groups of
    (1-D Gaussian | bivariate Gaussian with correlation).  Per-group masks allow
    ignoring groups that are not defined for a token."""

    def __init__(self, in_dim, K, groups):
        super().__init__()
        self.K, self.groups = K, list(groups)
        self.sizes = [K * sz * 2 + (K if sz == 2 else 0) for sz in self.groups]
        self.lin = nn.Linear(in_dim, K + sum(self.sizes))

    def split(self, h):
        K, o = self.K, self.lin(h)
        pi, rest, i, outs = o[..., :K], o[..., K:], 0, []
        for sz, n in zip(self.groups, self.sizes):
            g = rest[..., i:i + n]
            i += n
            mu = g[..., :K * sz].reshape(*g.shape[:-1], K, sz)
            ls = g[..., K * sz:2 * K * sz].reshape(*g.shape[:-1], K, sz).clamp(-6, 3)
            rho = torch.tanh(g[..., 2 * K * sz:]) * 0.99 if sz == 2 else None
            outs.append((mu, ls, rho))
        return pi, outs

    def nll(self, h, x, gmask):
        pi, outs = self.split(h)
        ll = F.log_softmax(pi, -1)
        i = 0
        for g, (sz, (mu, ls, rho)) in enumerate(zip(self.groups, outs)):
            t = x[..., i:i + sz].unsqueeze(-2)
            i += sz
            z = (t - mu) * torch.exp(-ls)
            if sz == 1:
                lp = -0.5 * z[..., 0] ** 2 - ls[..., 0] - 0.5 * LOG2PI
            else:
                z1, z2 = z[..., 0], z[..., 1]
                lp = (-(z1 ** 2 + z2 ** 2 - 2 * rho * z1 * z2) / (2 * (1 - rho ** 2))
                      - ls.sum(-1) - LOG2PI - 0.5 * torch.log(1 - rho ** 2))
            ll = ll + lp * gmask[..., g:g + 1]
        return -torch.logsumexp(ll, -1)

    @torch.no_grad()
    def sample(self, h, bias=0.0):
        """h: (B,H). bias>0 -> less random (Graves' sampling bias)."""
        pi, outs = self.split(h)
        k = torch.multinomial(F.softmax(pi * (1 + bias), -1), 1)[:, 0]
        ar = torch.arange(len(k), device=h.device)
        res = []
        for sz, (mu, ls, rho) in zip(self.groups, outs):
            m, s = mu[ar, k], torch.exp(ls[ar, k] - bias)
            e = torch.randn_like(m)
            if sz == 2:
                r = rho[ar, k]
                a = m[:, 0] + s[:, 0] * e[:, 0]
                b = m[:, 1] + s[:, 1] * (r * e[:, 0] + torch.sqrt(1 - r ** 2) * e[:, 1])
                res.append(torch.stack([a, b], -1))
            else:
                res.append(m + s * e)
        return torch.cat(res, -1)


def sinusoidal(x, dim):
    """x: (B,) float -> (B,dim)."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=x.device) / half)
    a = x[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], -1)


class Block(nn.Module):
    def __init__(self, d, heads, ff=4, drop=0.1):
        super().__init__()
        self.h, self.drop = heads, drop
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d), nn.Dropout(drop))

    def attn(self, x, mask):
        B, L, d = x.shape
        q, k, v = self.qkv(x).reshape(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.drop if self.training else 0.0)
        return self.proj(o.transpose(1, 2).reshape(B, L, d))

    def forward(self, x, mask=None):
        x = x + F.dropout(self.attn(self.ln1(x), mask), self.drop, self.training)
        return x + self.mlp(self.ln2(x))


class AdaBlock(nn.Module):
    """Transformer block with adaLN-zero conditioning (DiT style)."""

    def __init__(self, d, heads, ff=4):
        super().__init__()
        self.h = heads
        self.ln1, self.ln2 = nn.LayerNorm(d, elementwise_affine=False), nn.LayerNorm(d, elementwise_affine=False)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ff * d), nn.GELU(), nn.Linear(ff * d, d))
        self.mod = nn.Linear(d, 6 * d)
        nn.init.zeros_(self.mod.weight)
        nn.init.zeros_(self.mod.bias)

    def forward(self, x, c, mask=None):
        s1, sc1, g1, s2, sc2, g2 = self.mod(F.silu(c))[:, None].chunk(6, -1)
        B, L, d = x.shape
        y = self.ln1(x) * (1 + sc1) + s1
        q, k, v = self.qkv(y).reshape(B, L, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + g1 * self.proj(o.transpose(1, 2).reshape(B, L, d))
        y = self.ln2(x) * (1 + sc2) + s2
        return x + g2 * self.mlp(y)


def length_mask(lens, T):
    return torch.arange(T, device=lens.device)[None] < lens[:, None]
