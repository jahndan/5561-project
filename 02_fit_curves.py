#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2.5.5", "scipy>=1.18.1"]
# ///
"""Stage 2: Bezier curve fitting. One fitting model serves both uses (see hw/bezier.py);
only the profile differs (tolerance / smoothing / stray-stroke removal).

  preprocessing  : ./02_fit_curves.py data
                   work/points.pkl -> work/beziers.pkl   (training data for the bezier models)
  postprocessing : ./02_fit_curves.py generated work/samples/<run>.pkl [...]
                   point-model samples -> work/samples/<run>_bezier.pkl (ready for the rasterizers)
                   (samples that are already bezier are skipped)
"""
import argparse
import os
import numpy as np
from hw.bezier import fit_strokes, fit_error, PROFILES
from hw.data import load_pkl, save_pkl


def summarize(tag, pairs):
    segs, mx, mn = [], [], []
    for pts, fitted in pairs:
        for p, f in zip(pts, fitted):
            segs.append(len(f["ctrl"]))
        if len(pts) == len(fitted):
            for p, f in zip(pts, fitted):
                a, b = fit_error(p, f)
                mx.append(a)
                mn.append(b)
    print(f"[{tag}] strokes={len(segs)} segments/stroke mean={np.mean(segs):.2f} max={np.max(segs)}"
          + (f" | fit error (canvas units) mean={np.mean(mn):.5f} p99-max={np.percentile(mx, 99):.5f}" if mx else ""))


def cli_overrides(args):
    return dict(sigma=args.sigma, tol=args.tol, corner_angle=args.corner_angle, corner_len=args.corner_len)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    for name in ("data", "generated"):
        sp = sub.add_parser(name)
        sp.add_argument("--sigma", type=float, help=f"smoothing sigma in steps (default {PROFILES[name]['sigma']})")
        sp.add_argument("--tol", type=float, help=f"max fit error, canvas units (default {PROFILES[name]['tol']})")
        sp.add_argument("--corner-angle", type=float)
        sp.add_argument("--corner-len", type=float)
        if name == "data":
            sp.add_argument("--input", default="work/points.pkl")
            sp.add_argument("--out", default="work/beziers.pkl")
        else:
            sp.add_argument("inputs", nargs="+")
            sp.add_argument("--work-dir", default="work")
    args = ap.parse_args()
    ov = cli_overrides(args)

    if args.mode == "data":
        data = load_pkl(args.input)
        out = {k: v for k, v in data.items() if k != "samples"}
        out["samples"], pairs = [], []
        for s in data["samples"]:
            fitted = fit_strokes(s["strokes"], "data", **ov)
            out["samples"].append({**{k: v for k, v in s.items() if k != "strokes"}, "strokes": fitted})
            pairs.append((s["strokes"], fitted))
        summarize("data", pairs)
        save_pkl(out, args.out)
        print(f"wrote {args.out}")
    else:
        for path in args.inputs:
            samples = load_pkl(path)
            if samples and samples[0]["kind"] == "bezier":
                print(f"skip {path}: already bezier")
                continue
            res, pairs = [], []
            for s in samples:
                fitted = fit_strokes(s["strokes"], "generated", **ov)
                res.append({"char": s["char"], "kind": "bezier", "strokes": fitted})
                pairs.append((s["strokes"], fitted))
            summarize(os.path.basename(path), pairs)
            out = path[:-4] + "_bezier.pkl"
            save_pkl(res, out)
            print(f"wrote {out}")


if __name__ == "__main__":
    main()
