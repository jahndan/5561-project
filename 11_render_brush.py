#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2.5.5", "scipy>=1.18.1", "pillow>=13.0.0", "matplotlib>=3.11.2", "imageio-ffmpeg>=0.6.0"]
# ///
"""Stage 4a: drawing-app style brush rasterizer for bezier strokes.

Mimics a raster brush engine: the curve is stamped with round "dabs" at a fixed spacing (fraction of
brush size).  Brush settings: size, hardness (tip falloff), flow (per-dab alpha, accumulates),
opacity (per-stroke ceiling), spacing, speed->size dynamics (stand-in for pen pressure) and start/end taper.
Strokes are composited with the usual "over" operator onto white paper.

Time: every dab carries its pen time (stroke durations from the data, pen-up gaps from the sample or
work/gap_model.json), which drives animations (--animate webp mp4) and viridis time-colormapped stills
(--time-map).

Input: bezier sample files (output of 02_fit_curves.py generated / bezier model scripts) or work/beziers.pkl.
Output: work/renders/<stem>_<preset>.npz (+ .png contact sheet, optional _time.png / _anim.webp / _anim.mp4).
"""
import argparse
import os
from dataclasses import dataclass, replace
import numpy as np
from PIL import Image
from hw.bezier import sample_bezier
from hw.data import load_pkl
from hw.timing import bezier_timeline
from hw import viz


@dataclass
class Brush:
    size: float = 0.030      # diameter, fraction of canvas
    hardness: float = 0.8    # 1 = hard edge, 0 = fully soft
    flow: float = 0.9        # alpha of a single dab
    opacity: float = 1.0     # max alpha of a whole stroke
    spacing: float = 0.12    # dab spacing, fraction of size
    speed_size: float = 0.4  # 0..1: how much fast motion thins the stroke
    taper: float = 0.12      # fraction of stroke length used for taper at each end
    min_scale: float = 0.3   # smallest size multiplier at a taper tip
    ink: float = 0.05        # ink grey level (0 black)


PRESETS = {
    "pen": Brush(),
    "marker": Brush(size=0.040, hardness=0.95, flow=1.0, opacity=0.85, spacing=0.1, speed_size=0.0, taper=0.0),
    "pencil": Brush(size=0.020, hardness=0.35, flow=0.25, opacity=0.9, spacing=0.08, speed_size=0.25, taper=0.08, ink=0.15),
    "airbrush": Brush(size=0.055, hardness=0.0, flow=0.12, opacity=1.0, spacing=0.05, speed_size=0.0, taper=0.0),
}


def stroke_dabs(stroke, brush, S, t0):
    """Dab centres (px), radii (px) and pen times (steps) along one stroke."""
    sub = 2
    poly = sample_bezier(stroke, subdiv=sub).astype(np.float64) * S
    times = t0 + np.arange(len(poly)) / sub
    step = np.linalg.norm(np.diff(poly, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(step)])
    L = arc[-1]
    spd = np.concatenate([step, step[-1:]]) if len(step) else np.zeros(1)
    spd = spd / (spd.max() + 1e-9)
    size_px = brush.size * S
    gap = max(0.5, brush.spacing * size_px)
    if L < 1e-6:
        pos, sp, s, td = poly[:1], spd[:1], np.zeros(1), times[:1]
    else:
        s = np.arange(0, L + 1e-9, gap)
        pos = np.stack([np.interp(s, arc, poly[:, 0]), np.interp(s, arc, poly[:, 1])], 1)
        sp = np.interp(s, arc, spd)
        td = np.interp(s, arc, times)
    scale = 1.0 - brush.speed_size * sp
    if brush.taper > 0 and L > 1e-6:
        ramp = np.minimum(s, L - s) / (brush.taper * L)
        scale = scale * (brush.min_scale + (1 - brush.min_scale) * np.clip(ramp, 0, 1))
    return pos, np.maximum(0.5 * size_px * scale, 0.4), td


def render_stroke(stroke, brush, S, t0, frame_times=None):
    """-> alpha (h,w), time map (h,w), crop origin (x,y), frame alphas (F,h,w) | None."""
    pos, rad, td = stroke_dabs(stroke, brush, S, t0)
    pad = rad.max() + 2
    lo = np.floor(pos.min(0) - pad).astype(int).clip(0, S)
    hi = np.ceil(pos.max(0) + pad).astype(int).clip(0, S)
    w, h = hi[0] - lo[0], hi[1] - lo[1]
    if w <= 0 or h <= 0:
        return None
    X, Y = np.meshgrid(np.arange(lo[0], hi[0]) + 0.5, np.arange(lo[1], hi[1]) + 0.5)
    acc, num, den = np.zeros((h, w)), np.zeros((h, w)), np.zeros((h, w))
    soft = max(1e-3, 1.0 - brush.hardness)
    M = len(pos)
    if frame_times is not None:
        fidx = np.searchsorted(td, frame_times, side="right")  # dabs already laid down at each frame
        snaps = np.zeros((len(frame_times), h, w))
    for i in range(0, M, 32):
        c, r, tt = pos[i:i + 32], rad[i:i + 32], td[i:i + 32]
        d = np.sqrt((X[None] - c[:, 0, None, None]) ** 2 + (Y[None] - c[:, 1, None, None]) ** 2) / r[:, None, None]
        tip = np.clip((1.0 - d) / soft, 0, 1)
        tip = tip * tip * (3 - 2 * tip)                  # smoothstep -> antialiased edge
        a = np.clip(brush.flow * tip, 0, 0.999)
        la = np.log1p(-a)
        if frame_times is not None:
            cs = np.cumsum(la, 0)
            for k in np.nonzero((fidx > i) & (fidx <= i + len(c)))[0]:
                snaps[k] = acc + cs[fidx[k] - i - 1]
        acc += la.sum(0)
        num += (a * tt[:, None, None]).sum(0)
        den += a.sum(0)
    alpha = np.minimum(1.0 - np.exp(acc), brush.opacity)
    frames = None
    if frame_times is not None:
        frames = np.minimum(1.0 - np.exp(snaps), brush.opacity)
    return alpha, num / (den + 1e-12), lo, frames


def render_glyph(strokes, gaps, brush, S, frame_times=None, dt_ms=10.0):
    """Composite all strokes; returns the dict expected by hw.viz.process."""
    timeline, _ = bezier_timeline(strokes, gaps, 1)
    A, tm = np.zeros((S, S)), np.full((S, S), np.nan)
    F = None if frame_times is None else np.zeros((len(frame_times), S, S))
    for st, (_, t) in zip(strokes, timeline):
        r = render_stroke(st, brush, S, t[0], frame_times)
        if r is None:
            continue
        a, tmap, lo, fr = r
        h, w = a.shape
        sl = (slice(lo[1], lo[1] + h), slice(lo[0], lo[0] + w))
        old_a, old_t = A[sl], tm[sl]
        w_old, w_new = old_a * (1 - a), a
        mixed = (np.nan_to_num(old_t) * w_old + tmap * w_new) / (w_old + w_new + 1e-12)
        tm[sl] = np.where(w_old + w_new > 1e-4, mixed, old_t)
        A[sl] = old_a + a - old_a * a
        if F is not None:
            F[(slice(None),) + sl] = F[(slice(None),) + sl] + fr - F[(slice(None),) + sl] * fr
    tm = np.where(A > 1e-3, tm, np.nan)
    return {"alpha": A.astype(np.float32), "tmap": tm.astype(np.float32), "ink": brush.ink,
            "frames": None if F is None else (F * 255 + 0.5).astype(np.uint8)}


def load_bezier_samples(path):
    obj = load_pkl(path)
    samples = obj["samples"] if isinstance(obj, dict) else obj
    if samples[0]["strokes"] and not isinstance(samples[0]["strokes"][0], dict):
        raise SystemExit(f"{path} holds point strokes; run 02_fit_curves.py generated {path} first")
    return samples


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--preset", choices=list(PRESETS), default="pen")
    ap.add_argument("--size", type=int, default=128, help="output resolution (square)")
    ap.add_argument("--split", default=None, help="only for work/beziers.pkl: train|val|test")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--cols", type=int, default=17)
    ap.add_argument("--out-dir", default="work/renders")
    for f in ("size", "hardness", "flow", "opacity", "spacing", "speed_size", "taper", "min_scale", "ink"):
        ap.add_argument("--brush-" + f.replace("_", "-"), type=float, default=None,
                        help="override preset (--size is output pixels; --brush-size is a canvas fraction)")
    viz.add_time_args(ap)
    args = ap.parse_args()
    brush = PRESETS[args.preset]
    brush = replace(brush, **{f: getattr(args, "brush_" + f) for f in vars(brush) if getattr(args, "brush_" + f, None) is not None})
    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.inputs:
        samples = load_bezier_samples(path)
        if args.split:
            samples = [s for s in samples if s.get("split") == args.split]
        if args.max_samples:
            samples = samples[:args.max_samples]
        stem = os.path.join(args.out_dir, f"{os.path.splitext(os.path.basename(path))[0]}_{args.preset}")
        print(f"{path}: {len(samples)} glyphs")
        render = lambda strokes, gaps, ft: render_glyph(strokes, gaps, brush, args.size, ft, args.dt_ms)
        viz.process(args, samples, render, stem, args.size, args.cols)


if __name__ == "__main__":
    main()
