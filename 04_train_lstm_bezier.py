#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2.5.5", "scipy>=1.18.1", "torch>=2.14.0"]
# ///
"""Graves-style LSTM + soft window attention + MDN, trained on / generating bezier strokes (control points + segment durations).

Needs work/beziers.pkl.  Writes work/models/lstm_bezier.pt and work/samples/lstm_bezier.pkl.
Use --sample-only to regenerate samples from the saved checkpoint.
"""
from hw.runner import run

if __name__ == "__main__":
    run("lstm", "bezier", __doc__,
        defaults=dict(epochs=150, batch_size=32, lr=1e-3, grad_clip=5.0, ema=0.0),
        model_args=dict(hidden=256, layers=3, K=20, Kw=5, emb=64),
        gen_args=dict(bias=(float, 0.5, "sampling bias: higher = less random")))
