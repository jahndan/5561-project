"""Cubic Bezier curve fitting (used for both pre- and post-processing).

Input strokes are polylines sampled at uniform time steps (see 01_prepare_data.py),
so the polyline index is a time parameter.  Fitting keeps that time parametrisation:
each Bezier segment stores the number of time steps it spans (`dur`), which preserves
the speed profile along the stroke (needed by brush dynamics).

Pipeline per stroke:
  1. endpoint-preserving Gaussian smoothing
  2. corner detection -> stroke is cut into smooth pieces (corners stay sharp, C0)
  3. per piece: Schneider-style recursive least-squares fit with shared (G1) tangents
     at split points, using the time parametrisation u = i/(n-1)
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

PROFILES = {
    # clean collected data
    "data": dict(sigma=1.0, tol=0.003, corner_angle=60.0, corner_len=0.025, min_stroke_len=0.0),
    # generated data points: noisier, so smooth harder / allow larger error / drop stray specks
    "generated": dict(sigma=1.6, tol=0.005, corner_angle=65.0, corner_len=0.03, min_stroke_len=0.008),
}


def bez(ctrl, u):
    u = np.asarray(u, dtype=np.float64)[:, None]
    m = 1.0 - u
    return (m ** 3) * ctrl[0] + 3 * (m ** 2) * u * ctrl[1] + 3 * m * (u ** 2) * ctrl[2] + (u ** 3) * ctrl[3]


def arclen(p):
    d = np.linalg.norm(np.diff(p, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(d)])


def smooth_stroke(p, sigma):
    n = len(p)
    if sigma <= 0 or n < 3:
        return p.copy()
    k = min(int(3 * sigma) + 1, n - 1)
    pre = 2 * p[:1] - p[1:k + 1][::-1]
    post = 2 * p[-1:] - p[-k - 1:-1][::-1]
    q = np.concatenate([pre, p, post])
    q = gaussian_filter1d(q, sigma, axis=0, mode="nearest")
    return q[k:len(q) - k]


def find_corners(p, min_len, angle_deg):
    n = len(p)
    if n < 5:
        return []
    s = arclen(p)
    cand = []
    for i in range(1, n - 1):
        j = int(np.searchsorted(s, s[i] - min_len, side="right")) - 1
        k = int(np.searchsorted(s, s[i] + min_len, side="left"))
        if j < 0 or k >= n:
            continue
        a, b = p[i] - p[j], p[k] - p[i]
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            continue
        ang = np.degrees(np.arccos(np.clip(a @ b / (na * nb), -1, 1)))
        if ang >= angle_deg:
            cand.append((ang, i))
    cand.sort(reverse=True)
    acc = []
    for ang, i in cand:
        if all(abs(s[i] - s[j]) >= min_len for j in acc):
            acc.append(i)
    return sorted(acc)


def _tangent(p, i, direction, mind):
    n = len(p)
    j = i
    while 0 <= j + direction < n:
        j += direction
        if np.linalg.norm(p[j] - p[i]) >= mind:
            break
    v = p[j] - p[i]
    nv = np.linalg.norm(v)
    return v / nv if nv > 1e-12 else np.zeros(2)


def _line(p0, p3):
    return np.stack([p0, p0 + (p3 - p0) / 3, p0 + 2 * (p3 - p0) / 3, p3])


def _generate(p, u, t1, t2):
    p0, p3 = p[0], p[-1]
    seg = np.linalg.norm(p3 - p0)
    total = arclen(p)[-1]
    if np.linalg.norm(t1) < 1e-9 or np.linalg.norm(t2) < 1e-9:
        return _line(p0, p3)
    b0, b1, b2, b3 = (1 - u) ** 3, 3 * u * (1 - u) ** 2, 3 * u ** 2 * (1 - u), u ** 3
    a1, a2 = t1[None] * b1[:, None], t2[None] * b2[:, None]
    c00, c01, c11 = (a1 * a1).sum(), (a1 * a2).sum(), (a2 * a2).sum()
    tmp = p - (p0[None] * (b0 + b1)[:, None] + p3[None] * (b2 + b3)[:, None])
    x0, x1 = (a1 * tmp).sum(), (a2 * tmp).sum()
    det = c00 * c11 - c01 * c01
    alpha1 = alpha2 = seg / 3
    if abs(det) > 1e-14:
        al1 = (x0 * c11 - x1 * c01) / det
        al2 = (c00 * x1 - c01 * x0) / det
        eps = 1e-3 * max(seg, 1e-6)
        if al1 > eps and al2 > eps and al1 < total and al2 < total:
            alpha1, alpha2 = al1, al2
    return np.stack([p0, p0 + t1 * alpha1, p3 + t2 * alpha2, p3])


def _fit(p, t1, t2, tol, mind, out, depth=0):
    n = len(p)
    if n == 1:
        out.append((_line(p[0], p[0]), 1))
        return
    if n == 2:
        out.append((_line(p[0], p[1]), 1))
        return
    u = np.linspace(0, 1, n)
    ctrl = _generate(p, u, t1, t2)
    err = np.linalg.norm(bez(ctrl, u) - p, axis=1)
    if err.max() <= tol or depth > 12:
        out.append((ctrl, n - 1))
        return
    idx = int(np.argmax(err[1:-1])) + 1
    a, b = p[max(idx - 1, 0)], p[min(idx + 1, n - 1)]
    tc = a - b
    ntc = np.linalg.norm(tc)
    tc = tc / ntc if ntc > 1e-12 else np.zeros(2)
    _fit(p[:idx + 1], t1, tc, tol, mind, out, depth + 1)
    _fit(p[idx:], -tc, t2, tol, mind, out, depth + 1)


def fit_stroke(points, sigma=1.0, tol=0.003, corner_angle=60.0, corner_len=0.025, **_):
    """points: (n,2) uniform-time polyline -> (ctrl (m,4,2) float32, dur (m,) float32)."""
    p = np.asarray(points, dtype=np.float64)
    n = len(p)
    if n == 1:
        c, d = _line(p[0], p[0]), 1
        return c[None].astype(np.float32), np.array([d], np.float32)
    q = smooth_stroke(p, sigma)
    corners = find_corners(q, corner_len, corner_angle)
    cuts = [0] + corners + [n - 1]
    out = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        piece = q[a:b + 1]
        t1 = _tangent(piece, 0, +1, 0.006)
        t2 = _tangent(piece, len(piece) - 1, -1, 0.006)
        _fit(piece, t1, t2, tol, 0.006, out)
    ctrl = np.stack([o[0] for o in out]).astype(np.float32)
    dur = np.array([o[1] for o in out], np.float32)
    return ctrl, dur


def fit_strokes(strokes, profile="data", **overrides):
    cfg = dict(PROFILES[profile])
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    lens = [arclen(np.asarray(s, np.float64))[-1] if len(s) > 1 else 0.0 for s in strokes]
    keep = [i for i, l in enumerate(lens) if l >= cfg["min_stroke_len"]]
    if not keep:  # never return an empty glyph
        keep = [int(np.argmax(lens))] if len(lens) else []
    out = []
    for i in keep:
        c, d = fit_stroke(strokes[i], **cfg)
        out.append({"ctrl": c, "dur": d})
    return out


def sample_bezier(stroke, subdiv=1):
    """Bezier stroke dict -> polyline (N,2), uniformly spaced in time (dur steps per segment)."""
    pts = []
    for j, (c, d) in enumerate(zip(stroke["ctrl"], stroke["dur"])):
        n = max(1, int(round(float(d)))) * subdiv
        u = np.linspace(0, 1, n + 1)
        seg = bez(c.astype(np.float64), u)
        pts.append(seg if j == 0 else seg[1:])
    return np.concatenate(pts).astype(np.float32)


def fit_error(points, stroke):
    """Max / mean distance from original points to the fitted curve (dense sampling)."""
    from scipy.spatial import cKDTree
    dense = sample_bezier(stroke, subdiv=8)
    d, _ = cKDTree(dense).query(np.asarray(points))
    return float(d.max()), float(d.mean())
