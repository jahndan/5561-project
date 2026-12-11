"""Differentiable brush renderer from "Bridging Online and Offline Handwriting via Differentiable
Physical Rendering" (Park et al., arXiv 2608.03198), Sec. 3.

theta = {w_base, k_spread, rho_ink, sigma_sharp, p_min, p_max}
  v_t        = ||u_{t+1} - u_t||                         (2)  per segment, normalised per stroke
  p_proxy_t  = p_min + (p_max - p_min) (1 - v~_t)         (3)
  p_t        = (1-beta) p_{t-1} + beta p_proxy_t          (4)  exponential smoothing
  w_t        = w_base + k_spread p_t                      (5)
  d^_t(q)    = dist(q, segment_t) / (w_t / 2)             (6)
  K_t(q)     = max(0, 1 - d^_t(q)^gamma),  gamma = gamma_min + lambda (1 - sigma_sharp)   (7)
  alpha_t(q) = O_t K_t(q),  O_t = 1 - exp(-rho_ink p_t)   (8)   (pen-down only: all segments here)
  A(q)       = max_t alpha_t(q);  I = 1 - A                (9, 10)

Not specified in the paper (my choices, change as needed): the stroke-wise normalisation of speed
(v / max v per stroke), beta, the physical ranges used to map theta in [0,1]^6 to physical units, and
the tool presets.  gamma_min = 2, lambda = 8 are from the appendix.  Lengths are in canvas units
(the canvas is the unit square), so widths are fractions of the canvas.
"""
import numpy as np
import torch

PARAMS = ["w_base", "k_spread", "rho_ink", "sigma_sharp", "p_min", "p_max"]
RANGES = {"w_base": (0.004, 0.06), "k_spread": (0.0, 0.05), "rho_ink": (0.3, 8.0),
          "sigma_sharp": (0.0, 1.0), "p_min": (0.05, 0.6), "p_max": (0.4, 1.0)}
GAMMA_MIN, LAMBDA = 2.0, 8.0

TOOLS = {  # physical units
    "pencil":     dict(w_base=0.020, k_spread=0.006, rho_ink=1.2, sigma_sharp=0.70, p_min=0.25, p_max=0.80),
    "rollerball": dict(w_base=0.010, k_spread=0.004, rho_ink=4.0, sigma_sharp=0.15, p_min=0.40, p_max=0.90),
    "marker":     dict(w_base=0.032, k_spread=0.008, rho_ink=6.0, sigma_sharp=0.30, p_min=0.60, p_max=0.95),
    "brushpen":   dict(w_base=0.010, k_spread=0.030, rho_ink=5.0, sigma_sharp=0.40, p_min=0.10, p_max=1.00),
}


def to_physical(theta01):
    """theta in [0,1]^6 (tensor, differentiable) -> dict of physical-unit tensors."""
    th = theta01.clamp(0, 1)
    out = {k: RANGES[k][0] + th[i] * (RANGES[k][1] - RANGES[k][0]) for i, k in enumerate(PARAMS)}
    out["p_max"] = torch.maximum(out["p_max"], out["p_min"] + 0.02)
    return out


def from_physical(d, device=None):
    return torch.tensor([(d[k] - RANGES[k][0]) / (RANGES[k][1] - RANGES[k][0]) for k in PARAMS],
                        dtype=torch.float32, device=device).clamp(0, 1)


def prepare_segments(timeline, device):
    """timeline: list of (points (n,2), times (n,)) -> segment tensors in time order."""
    a, b, t, ranges, n = [], [], [], [], 0
    for pts, tt in timeline:
        p = torch.as_tensor(np.asarray(pts, np.float32), device=device)
        a.append(p[:-1])
        b.append(p[1:])
        t.append(torch.as_tensor(np.asarray(tt[:-1], np.float32), device=device))
        ranges.append((n, n + len(p) - 1))
        n += len(p) - 1
    return {"a": torch.cat(a), "b": torch.cat(b), "t": torch.cat(t), "ranges": ranges}


def pressure(seg, th, beta):
    out = []
    for s, e in seg["ranges"]:
        v = (seg["b"][s:e] - seg["a"][s:e]).norm(dim=-1)
        vt = v / (v.max() + 1e-8)                                   # stroke-wise normalised speed in [0,1]
        proxy = th["p_min"] + (th["p_max"] - th["p_min"]) * (1 - vt)
        n = e - s
        i = torch.arange(n, device=v.device)
        lag = (i[:, None] - i[None, :]).clamp(min=0).float()
        M = beta * (1 - beta) ** lag * (i[:, None] >= i[None, :])
        M[:, 0] = (1 - beta) ** i.float()                            # p_0 = proxy_0
        out.append(M @ proxy)
    return torch.cat(out)


def render_alpha(seg, theta01, S, beta=0.3, chunk=64, want_time=False, frame_times=None):
    """-> A (S,S) coverage tensor [differentiable w.r.t. theta01 and segment points];
    optionally time map (S,S) and frame stack (F,S,S) (computed without gradients)."""
    dev = seg["a"].device
    th = to_physical(theta01.to(dev))
    p = pressure(seg, th, beta)
    w = th["w_base"] + th["k_spread"] * p
    O = 1 - torch.exp(-th["rho_ink"] * p)
    gamma = GAMMA_MIN + LAMBDA * (1 - th["sigma_sharp"])
    ys, xs = torch.meshgrid(torch.arange(S, device=dev), torch.arange(S, device=dev), indexing="ij")
    q = torch.stack([(xs.reshape(-1) + 0.5) / S, (ys.reshape(-1) + 0.5) / S], -1)[None]   # (1,HW,2)
    N = len(w)
    A = torch.zeros(S * S, device=dev)
    keep = frame_times is not None
    allp, best_t = [], torch.full((S * S,), float("nan"), device=dev)
    for i in range(0, N, chunk):
        a, b = seg["a"][i:i + chunk, None], seg["b"][i:i + chunk, None]
        ab = b - a
        u = (((q - a) * ab).sum(-1) / ((ab * ab).sum(-1) + 1e-12)).clamp(0, 1)
        d = torch.sqrt(((q - (a + u[..., None] * ab)) ** 2).sum(-1) + 1e-12)
        dh = d / (w[i:i + chunk, None] / 2)
        alpha = O[i:i + chunk, None] * torch.relu(1 - dh ** gamma)               # (c,HW)
        cm = alpha.max(0)
        if want_time:
            with torch.no_grad():
                upd = cm.values > torch.maximum(A.detach(), torch.tensor(1e-3, device=dev))
                best_t = torch.where(upd, seg["t"][i:i + chunk][cm.indices], best_t)
        A = torch.maximum(A, cm.values)
        if keep:
            allp.append(alpha.detach())
    out = {"A": A.reshape(S, S)}
    if want_time:
        out["tmap"] = best_t.reshape(S, S)
    if keep:
        cum = torch.cummax(torch.cat(allp), 0).values                              # (N,HW)
        idx = np.searchsorted(seg["t"].cpu().numpy(), frame_times, side="right")
        fr = torch.zeros(len(idx), S * S, device=dev)
        for k, j in enumerate(idx):
            if j > 0:
                fr[k] = cum[j - 1]
        out["frames"] = fr.reshape(-1, S, S)
    return out
