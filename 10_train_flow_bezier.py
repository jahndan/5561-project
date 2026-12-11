#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2.5.5", "scipy>=1.18.1", "torch>=2.14.0"]
# ///
"""Conditional flow-matching model (DiT-style transformer, classifier-free guidance) on padded glyph sequences, trained on / generating bezier strokes (control points + segment durations).

Needs work/beziers.pkl.  Writes work/models/flow_bezier.pt and work/samples/flow_bezier.pkl.
Use --sample-only to regenerate samples from the saved checkpoint.
"""
from hw.runner import run

if __name__ == "__main__":
    run("flow", "bezier", __doc__,
        defaults=dict(epochs=400, batch_size=32, lr=3e-4, grad_clip=1.0, ema=0.999),
        model_args=dict(d=256, layers=8, heads=8, p_uncond=0.1),
        gen_args=dict(steps=(int, 50, "Euler integration steps"), cfg=(float, 1.5, "classifier-free guidance scale")))
