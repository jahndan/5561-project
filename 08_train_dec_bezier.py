#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2.5.5", "scipy>=1.18.1", "torch>=2.14.0"]
# ///
"""Decoder-only autoregressive transformer (text prefix + ink tokens) with MDN output, trained on / generating bezier strokes (control points + segment durations).

Needs work/beziers.pkl.  Writes work/models/dec_bezier.pt and work/samples/dec_bezier.pkl.
Use --sample-only to regenerate samples from the saved checkpoint.
"""
from hw.runner import run

if __name__ == "__main__":
    run("dec", "bezier", __doc__,
        defaults=dict(epochs=200, batch_size=32, lr=5e-4, grad_clip=1.0, ema=0.999),
        model_args=dict(d=256, layers=6, heads=8, K=20, dropout=0.1),
        gen_args=dict(bias=(float, 0.5, "sampling bias: higher = less random")))
