# Online handwriting generation: points vs. bezier strokes

All scripts are `uv` scripts (`./script.py` or `uv run script.py`); run them
from this directory. Shared code is in `hw/` (data/tokenization, bezier fitting,
models, training driver). Everything intermediate is written to `./work` so
stages can be re-run independently.

## Pipeline

| # | script | input | output |
|---|--------|-------|--------|
| 1 | `01_prepare_data.py` | `data/Nina_all.json` | `work/points.pkl` (uniform-time point strokes, train/val/test split) |
| 2 | `02_fit_curves.py data` | `work/points.pkl` | `work/beziers.pkl` (bezier segments + durations) |
| 3a | `03_train_lstm_points.py` / `04_train_lstm_bezier.py` | points / beziers | `work/models/*.pt`, `work/samples/*.pkl` |
| 3b | `05_train_nat_points.py` / `06_train_nat_bezier.py` | " | " |
| 3c | `07_train_dec_points.py` / `08_train_dec_bezier.py` | " | " |
| 3d | `09_train_flow_points.py` / `10_train_flow_bezier.py` | " | " |
| 4 | `02_fit_curves.py generated work/samples/<run>.pkl` | point-model samples | `work/samples/<run>_bezier.pkl` |
| 5a | `11_render_brush.py <bezier samples>` | bezier samples | `work/renders/*.npz`, contact-sheet `.png`, optional time map / animation |
| 5b | `12_render_diffbrush.py <bezier samples>` | bezier samples | same outputs, using the paper's differentiable renderer |

```text
./01_prepare_data.py
./02_fit_curves.py data
./03_train_lstm_points.py          # likewise 04..10; each trains, then generates samples
./02_fit_curves.py generated work/samples/lstm_points.pkl     # point models only
./11_render_brush.py work/samples/lstm_points_bezier.pkl work/samples/lstm_bezier.pkl
```

Sanity checks on ground truth:
`./11_render_brush.py work/beziers.pkl --split test`,
`./12_render_diffbrush.py work/beziers.pkl --split test --fit-demo` (recovers
brush parameters by gradient descent).

Both renderers share the time options (see `--help`):

```text
./12_render_diffbrush.py work/samples/lstm_bezier.pkl --tool marker --time-map --animate webp mp4 --anim-color time
```

- `--time-map`: viridis-by-time still with colorbar (`*_time.png`);
  `--time-norm relative|absolute`.
- `--animate webp mp4`: grid animation of the first `--viz-max` glyphs
  (`--fps --speed --hold-ms --anim-scale`).
- `--time-axis clock|writing`: whether pen-up gaps count as time.

Every training script has
`--epochs --batch-size --lr --ema --device --samples-per-char --sample-only`
plus architecture hyper-parameters (see `--help`). Per-epoch train/val losses
are printed and saved to `work/models/<run>_history.npz`. `--sample-only`
regenerates samples from the saved best-val checkpoint.

## Design notes

**Data.** Strokes are resampled to a 10 ms grid, so displacement per step is
proportional to pen speed. Pressure/tilt are not used. Pen-up gaps between
strokes are kept per sample (`gaps`, in steps) and summarised in
`work/gap_model.json`; the models do not generate them, so generated glyphs use
the dataset median gap (gap length correlates only weakly with jump distance,
r~0.17). Dataset is single characters (68 classes x 20 samples); code is
text-length-general but only trained on 1 character.

**Representations.**

- points: token = (dx, dy) + pen state.
- bezier: token = one cubic segment = (jump-from-previous-stroke, c1, c2, c3
  relative to segment start, log duration in steps) + pen state. Jump is only
  defined/trained on the first segment of a stroke (masked otherwise).
- Pen state (Sketch-RNN style): continue / stroke ends / glyph ends. The flow
  model uses absolute coordinates instead of offsets (avoids drift) and a 4th
  "pad" class for fixed-length padding.

**Curve fitting (pre- and post-processing share one model).** Smoothing ->
corner detection (corners stay sharp) -> recursive least-squares cubic fit
(Schneider-style, G1 tangents at splits) on the time parametrisation, so segment
durations keep the speed profile. Pre- and postprocessing differ only in profile
(`data`: tight tolerance; `generated`: stronger smoothing, looser tolerance,
removal of stray specks), so a single script/model is used with two modes.

**Models.**

- LSTM: Graves 3-layer LSTM, soft Gaussian window over the text, MDN (bivariate
  Gaussians per coordinate pair) + pen-state head.
- NAR transformer: text encoder -> duration predictor -> length regulator ->
  parallel decoder. Durations come from Viterbi CTC forced alignment using a
  small ink->text CTC recogniser trained first (`--align-epochs`). A global VAE
  latent supplies sample diversity (a deterministic parallel decoder would
  otherwise output the mean glyph). With 1-character text the alignment is
  trivial (duration = sequence length); it generalises to multi-character text.
- Decoder-only transformer: `[text tokens][ink tokens]`, causal, MDN + pen-state
  heads. Sampled without a KV cache.
- Flow matching: DiT-style transformer with adaLN, text tokens as in-context
  prefix, classifier-free guidance, Euler sampling.
- Augmentation: random small affine transform (rotation/scale/aspect/shift) on
  strokes; `--no-augment` to disable.

**Rasterizers.** `11_render_brush.py`: dab-stamping brush engine (size,
hardness, flow, opacity, spacing, speed->size dynamics, taper), presets
`pen|marker|pencil|airbrush`, settings via `--brush-*`. `12_render_diffbrush.py`
/ `hw/diffbrush.py`: the paper's renderer (equations in the module docstring),
tool presets `pencil|rollerball|marker|brushpen`, parameters via `--w-base` etc.
Paper details I had to choose: speed normalisation (v / max v per stroke),
smoothing beta=0.3, the physical ranges behind theta in [0,1]^6, and the tool
presets. gamma_min=2, lambda=8 are from the appendix.

**Not included:** multi-glyph layout/stitching (text -> several glyphs), the
paper's observer/enhancer modules.

## Notes

- Written for Python >= 3.14 / the versions in `pyproject.toml`; only
  smoke-tested (1 epoch) locally.
- Point-model flow generation and the decoder-only sampler are the slowest
  generators (many forward passes).
- MP4 output needs `ffmpeg` on PATH or the `imageio-ffmpeg` package (declared in
  the script header); WebP uses Pillow.
- Training defaults are guesses sized for ~1k samples; tune epochs/lr yourself.
