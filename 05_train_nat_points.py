#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.14"
# dependencies = ["numpy>=2.5.5", "scipy>=1.18.1", "torch>=2.14.0"]
# ///
"""Non-autoregressive transformer + CTC alignment / duration predictor (+ VAE latent for diversity), trained on / generating raw data points.

Needs work/points.pkl.  Writes work/models/nat_points.pt and work/samples/nat_points.pkl.
Use --sample-only to regenerate samples from the saved checkpoint.
"""
from hw.runner import run

if __name__ == "__main__":
    run("nat", "points", __doc__,
        defaults=dict(epochs=300, batch_size=32, lr=5e-4, grad_clip=1.0, ema=0.999),
        model_args=dict(d=256, enc_layers=3, dec_layers=4, heads=4, zdim=16, dropout=0.1, kl_weight=0.05),
        gen_args=dict(temperature=(float, 1.0, "std of the sampled latent z")),
        extra_args=dict(align_epochs=(int, 30, "epochs for the CTC aligner that produces duration targets")))
