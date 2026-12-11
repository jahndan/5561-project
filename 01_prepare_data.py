#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2.5.5", "scipy>=1.18.1"]
# ///
"""Stage 1: raw pen recordings (JSON) -> uniform-time point strokes + train/val/test split.

Each stroke is resampled to a fixed time step (default 10 ms) by linear interpolation, so
displacement per step is proportional to pen speed.  Pen-up gaps are not modelled (the pen
jumps instantly between strokes), but the pen-up duration between consecutive strokes is kept
per sample as `gaps` (in time steps) and summarised in work/gap_model.json, which the renderers use
to time generated glyphs.  Output: work/points.pkl, work/gap_model.json
"""
import argparse
import json
import os
import numpy as np
from hw.data import save_pkl
from hw.timing import summarize_gaps


def resample_stroke(pts, dt_ms):
    t = np.array([p["t_ms"] for p in pts], np.float64)
    xy = np.array([[p["x"], p["y"]] for p in pts], np.float64)
    t, idx = np.unique(t, return_index=True)  # drop repeated timestamps
    xy = xy[idx]
    if len(t) == 1:
        return xy.astype(np.float32)
    n = max(2, int(round((t[-1] - t[0]) / dt_ms)) + 1)
    g = np.linspace(t[0], t[-1], n)
    return np.stack([np.interp(g, t, xy[:, 0]), np.interp(g, t, xy[:, 1])], 1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", default="data/Nina_all.json")
    ap.add_argument("--out", default="work/points.pkl")
    ap.add_argument("--dt-ms", type=float, default=10.0)
    ap.add_argument("--val-per-char", type=int, default=2)
    ap.add_argument("--test-per-char", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.input) as f:
        raw = json.load(f)
    rng = np.random.default_rng(args.seed)
    by_char = {}
    for s in raw["samples"]:
        raw = [st["points"] for st in s["strokes"] if len(st["points"]) > 0]
        if not raw:
            continue
        strokes = [resample_stroke(p, args.dt_ms) for p in raw]
        gaps = np.array([max(0.0, b[0]["t_ms"] - a[-1]["t_ms"]) / args.dt_ms for a, b in zip(raw[:-1], raw[1:])], np.float32)
        by_char.setdefault(s["character"], []).append({"char": s["character"], "strokes": strokes, "gaps": gaps,
                                                       "duration_ms": s["duration_ms"], "src_index": s["sample_index"]})
    samples = []
    for ch in sorted(by_char):
        items = by_char[ch]
        order = rng.permutation(len(items))
        for rank, i in enumerate(order):
            split = "test" if rank < args.test_per_char else "val" if rank < args.test_per_char + args.val_per_char else "train"
            items[i]["split"] = split
        samples += items
    data = {"charset": sorted(by_char), "dt_ms": args.dt_ms, "samples": samples}
    save_pkl(data, args.out)
    allgaps = np.concatenate([x["gaps"] for x in samples if len(x["gaps"])])
    gm = summarize_gaps(allgaps, args.dt_ms)
    gm_path = os.path.join(os.path.dirname(os.path.abspath(args.out)), "gap_model.json")
    with open(gm_path, "w") as f:
        json.dump(gm, f, indent=1)
    print(f"pen-up gaps: n={gm['n']} median={gm['median_steps'] * args.dt_ms:.0f} ms "
          f"(p10 {gm['p10_steps'] * args.dt_ms:.0f}, p90 {gm['p90_steps'] * args.dt_ms:.0f}) -> {gm_path}")

    ntok = np.array([sum(len(s) for s in x["strokes"]) for x in samples])
    nstr = np.array([len(x["strokes"]) for x in samples])
    print(f"samples={len(samples)} chars={len(data['charset'])} "
          f"train/val/test={[sum(x['split'] == k for x in samples) for k in ('train', 'val', 'test')]}")
    print(f"points/sample percentiles 0/50/90/99/100: {np.percentile(ntok, [0, 50, 90, 99, 100]).astype(int).tolist()}")
    print(f"strokes/sample percentiles 0/50/90/100: {np.percentile(nstr, [0, 50, 90, 100]).astype(int).tolist()}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
