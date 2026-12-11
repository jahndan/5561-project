#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2.5.5", "scipy>=1.18.1", "torch>=2.14.0", "pillow>=13.0.0", "matplotlib>=3.11.2", "imageio-ffmpeg>=0.6.0"]
# ///
"""Stage 4b: differentiable physical brush renderer (Park et al., arXiv 2608.03198, Sec. 3) for bezier strokes.

Six brush parameters (w_base, k_spread, rho_ink, sigma_sharp, p_min, p_max); a speed-derived pressure
proxy drives stroke width and ink opacity; per-segment alpha maps are combined by max composition.
See hw/diffbrush.py for the equations and for which details are my assumptions (the paper does not
specify them).  The renderer is differentiable w.r.t. the parameters and the stroke points.

Time: strokes carry durations (data) and pen-up gaps (sample or work/gap_model.json), giving
animations (--animate webp mp4) and viridis time-colormapped stills (--time-map).  For the time map each
pixel takes the time of the segment that dominates the max composition.

  ./12_render_diffbrush.py work/samples/lstm_bezier.pkl --tool marker --time-map --animate webp mp4
  ./12_render_diffbrush.py work/beziers.pkl --fit-demo       # recover theta by gradient descent (sanity check)
"""
import argparse
import os
import numpy as np
import torch
from hw import diffbrush as db
from hw import viz
from hw.timing import bezier_timeline, load_gap_model, sample_gaps


def load_bezier_samples(path):
    from hw.data import load_pkl
    obj = load_pkl(path)
    samples = obj["samples"] if isinstance(obj, dict) else obj
    if samples[0]["strokes"] and not isinstance(samples[0]["strokes"][0], dict):
        raise SystemExit(f"{path} holds point strokes; run 02_fit_curves.py generated {path} first")
    return samples


def make_render(theta01, S, subdiv, beta, device):
    def render(strokes, gaps, frame_times):
        tl, _ = bezier_timeline(strokes, gaps, subdiv)
        seg = db.prepare_segments(tl, device)
        with torch.no_grad():
            out = db.render_alpha(seg, theta01, S, beta=beta, want_time=True, frame_times=frame_times)
        return {"alpha": out["A"].cpu().numpy(), "tmap": out["tmap"].cpu().numpy(), "ink": 0.0,
                "frames": None if frame_times is None else (out["frames"].cpu().numpy() * 255 + 0.5).astype(np.uint8)}
    return render


def fit_demo(sample, tool, S, subdiv, beta, device, steps, args):
    gm = load_gap_model(args.gap_model)
    gaps = sample_gaps(sample, len(sample["strokes"]), gm)
    tl, _ = bezier_timeline(sample["strokes"], gaps, subdiv)
    seg = db.prepare_segments(tl, device)
    true = db.from_physical(db.TOOLS[tool], device)
    with torch.no_grad():
        target = db.render_alpha(seg, true, S, beta=beta)["A"]
    theta = torch.full((6,), 0.5, device=device, requires_grad=True)
    opt = torch.optim.Adam([theta], lr=0.03)
    for it in range(steps + 1):
        loss = ((db.render_alpha(seg, theta, S, beta=beta)["A"] - target) ** 2).mean()
        if it % max(1, steps // 8) == 0 or it == steps:
            print(f"step {it:4d} loss={loss.item():.6f}")
        if it < steps:
            opt.zero_grad()
            loss.backward()
            opt.step()
    est, ref = db.to_physical(theta.detach()), db.to_physical(true)
    print(f"{'param':12s} {'target':>9s} {'recovered':>10s}   (target tool: {tool})")
    for k in db.PARAMS:
        print(f"{k:12s} {ref[k].item():9.4f} {est[k].item():10.4f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--tool", choices=list(db.TOOLS), default="rollerball")
    for k in db.PARAMS:
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=None, help=f"physical value, overrides tool (range {db.RANGES[k]})")
    ap.add_argument("--size", type=int, default=128, help="output resolution (square)")
    ap.add_argument("--subdiv", type=int, default=1, help="sub-steps per time step along the curve")
    ap.add_argument("--beta", type=float, default=0.3, help="pressure smoothing (per time step)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--split", default=None)
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--cols", type=int, default=17)
    ap.add_argument("--out-dir", default="work/renders")
    ap.add_argument("--fit-demo", action="store_true", help="recover theta of --tool from its own render by gradient descent")
    ap.add_argument("--fit-steps", type=int, default=200)
    viz.add_time_args(ap)
    args = ap.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    phys = dict(db.TOOLS[args.tool])
    phys.update({k: getattr(args, k) for k in db.PARAMS if getattr(args, k) is not None})
    theta = db.from_physical(phys, device)
    beta = 1 - (1 - args.beta) ** (1 / args.subdiv)       # keep smoothing per time step independent of --subdiv
    os.makedirs(args.out_dir, exist_ok=True)
    for path in args.inputs:
        samples = load_bezier_samples(path)
        if args.split:
            samples = [s for s in samples if s.get("split") == args.split]
        if args.max_samples:
            samples = samples[:args.max_samples]
        if args.fit_demo:
            fit_demo(samples[0], args.tool, min(args.size, 64), args.subdiv, beta, device, args.fit_steps, args)
            continue
        stem = os.path.join(args.out_dir, f"{os.path.splitext(os.path.basename(path))[0]}_diff_{args.tool}")
        print(f"{path}: {len(samples)} glyphs, tool={args.tool}")
        viz.process(args, samples, make_render(theta, args.size, args.subdiv, beta, device), stem, args.size, args.cols)


if __name__ == "__main__":
    main()
