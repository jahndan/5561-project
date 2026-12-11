"""Shared output stage for the two rasterizers: contact sheets, time-colormapped stills (viridis),
animations (WebP / MP4) and the CLI flags that control them.

A renderer supplies `render(strokes, gaps, frame_times) -> dict` with
  alpha  (S,S) float   ink coverage in [0,1]
  tmap   (S,S) float   time (in steps) of the ink at each pixel, NaN where there is none
  frames (F,S,S) uint8 ink coverage at each frame time (only when frame_times is given)
  ink    float         ink grey level (0 = black); paper is white
"""
import os
import shutil
import subprocess
import numpy as np
from PIL import Image
from .timing import load_gap_model, sample_gaps, bezier_timeline


def add_time_args(ap):
    g = ap.add_argument_group("timing / animation / time colormap")
    g.add_argument("--dt-ms", type=float, default=10.0, help="data time step in ms (work/points.pkl: dt_ms)")
    g.add_argument("--gap-model", default="work/gap_model.json", help="pen-up gap summary used for generated samples")
    g.add_argument("--time-axis", choices=["clock", "writing"], default="clock",
                   help="clock: pen-up gaps count as time; writing: only pen-down time")
    g.add_argument("--time-map", action="store_true", help="also write a viridis time-colormapped still (+ colorbar)")
    g.add_argument("--time-norm", choices=["relative", "absolute"], default="relative",
                   help="relative: each glyph spans 0..1; absolute: shared scale in ms")
    g.add_argument("--animate", nargs="+", choices=["webp", "mp4"], default=[], help="write animation(s)")
    g.add_argument("--anim-color", choices=["gray", "time"], default="gray", help="colour animation frames by time (viridis)")
    g.add_argument("--fps", type=float, default=50.0)
    g.add_argument("--speed", type=float, default=1.0, help="playback speed relative to recorded time")
    g.add_argument("--hold-ms", type=float, default=1000.0, help="hold the final frame this long")
    g.add_argument("--anim-scale", type=int, default=1, help="integer upscaling of animation frames")
    g.add_argument("--viz-max", type=int, default=34, help="glyphs shown in animations / time-map figure")


def viridis(x):
    import matplotlib
    return matplotlib.colormaps["viridis"](np.clip(x, 0, 1))[..., :3]


def colorize(alpha, tmap, vmin, vmax):
    """Ink coloured by time (viridis) over white paper -> float RGB (S,S,3)."""
    norm = np.nan_to_num((tmap - vmin) / max(vmax - vmin, 1e-9))
    a = alpha[..., None]
    return (1 - a) + a * viridis(norm)


def to_gray(alpha, ink):
    return np.clip((1 - alpha * (1 - ink)) * 255 + 0.5, 0, 255).astype(np.uint8)


def contact_sheet(imgs, cols, lines=True):
    imgs = np.asarray(imgs)
    N, S = imgs.shape[0], imgs.shape[1]
    rows = (N + cols - 1) // cols
    shape = (rows * S, cols * S) + imgs.shape[3:]
    sheet = np.full(shape, 255, imgs.dtype)
    for i in range(N):
        r, c = divmod(i, cols)
        sheet[r * S:(r + 1) * S, c * S:(c + 1) * S] = imgs[i]
        if lines:
            sheet[r * S, c * S:(c + 1) * S] = 200
            sheet[r * S:(r + 1) * S, c * S] = 200
    return sheet


def _ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        raise SystemExit("mp4 output needs ffmpeg on PATH (or the imageio-ffmpeg package)")


def write_animation(frames, path_base, fmts, fps, scale=1):
    """frames: (F,H,W) uint8 gray or (F,H,W,3) uint8 RGB."""
    if scale > 1:
        frames = frames.repeat(scale, axis=1).repeat(scale, axis=2)
    written = []
    if "webp" in fmts:
        ims = [Image.fromarray(f if f.ndim == 3 else np.stack([f] * 3, -1)) for f in frames]
        p = path_base + ".webp"
        ims[0].save(p, save_all=True, append_images=ims[1:], duration=int(round(1000 / fps)), loop=0, lossless=True)
        written.append(p)
    if "mp4" in fmts:
        F, H, W = frames.shape[:3]
        p = path_base + ".mp4"
        cmd = [_ffmpeg(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24" if frames.ndim == 4 else "gray",
               "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2:color=white",
               "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", p]
        subprocess.run(cmd, input=np.ascontiguousarray(frames).tobytes(), check=True)
        written.append(p)
    return written


def report_figure(sheet_rgb, path, label, ticks, tick_labels, title=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    h, w = sheet_rgb.shape[:2]
    fig, ax = plt.subplots(figsize=(min(18, w / 100 + 1.2), max(2.0, h / 100 + 0.4)), dpi=200)
    ax.imshow(sheet_rgb, interpolation="nearest")
    ax.axis("off")
    if title:
        ax.set_title(title, fontsize=9)
    cb = fig.colorbar(ScalarMappable(Normalize(0, 1), "viridis"), ax=ax, fraction=0.025, pad=0.01)
    cb.set_ticks(ticks)
    cb.set_ticklabels(tick_labels)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def process(args, samples, render, stem, size, cols):
    """Run `render` over samples and write npz / png / time-map / animation outputs."""
    gm = load_gap_model(args.gap_model)
    gaps = [sample_gaps(s, len(s["strokes"]), gm, args.time_axis) for s in samples]
    totals = np.array([bezier_timeline(s["strokes"], g, 1)[1] for s, g in zip(samples, gaps)])
    nviz = min(args.viz_max, len(samples))
    frame_times = None
    if args.animate:
        step = args.speed * 1000.0 / args.fps / args.dt_ms
        frame_times = np.arange(0, totals[:nviz].max() + step, step)
    res = [render(s["strokes"], g, frame_times if i < nviz else None) for i, (s, g) in enumerate(zip(samples, gaps))]
    ink = res[0]["ink"]
    alphas = np.stack([r["alpha"] for r in res])
    gray = np.stack([to_gray(a, ink) for a in alphas])
    np.savez_compressed(stem + ".npz", images=gray, chars=np.array([s["char"] for s in samples]),
                        time_maps=np.stack([r["tmap"] for r in res]).astype(np.float32),
                        total_steps=totals, dt_ms=args.dt_ms, time_axis=args.time_axis)
    Image.fromarray(contact_sheet(gray, cols)).save(stem + ".png")
    out = [stem + ".npz", stem + ".png"]

    vmaxs = totals if args.time_norm == "relative" else np.full(len(samples), totals[:nviz].max())
    if args.time_map:
        rgb = [colorize(res[i]["alpha"], res[i]["tmap"], 0, vmaxs[i]) for i in range(nviz)]
        sheet = contact_sheet((np.stack(rgb) * 255 + 0.5).astype(np.uint8), cols)
        if args.time_norm == "relative":
            label, ticks, tl = f"progress through glyph ({args.time_axis} time)", [0, 0.5, 1], ["start", "", "end"]
        else:
            tmax_ms = totals[:nviz].max() * args.dt_ms
            label, ticks = f"time since first pen-down, ms ({args.time_axis} time)", np.linspace(0, 1, 5)
            tl = [f"{t * tmax_ms:.0f}" for t in ticks]
        report_figure(sheet, stem + "_time.png", label, ticks, tl)
        out.append(stem + "_time.png")
    if args.animate:
        per = []
        for i in range(nviz):
            fr = res[i]["frames"]
            if args.anim_color == "time":
                a = fr.astype(np.float32) / 255
                f = np.stack([(colorize(a[k], res[i]["tmap"], 0, vmaxs[i]) * 255 + 0.5).astype(np.uint8) for k in range(len(fr))])
            else:
                f = np.stack([to_gray(x.astype(np.float32) / 255, ink) for x in fr])
            per.append(f)
        per = np.stack(per)  # (N,F,S,S[,3])
        frames = np.stack([contact_sheet(per[:, k], cols) for k in range(per.shape[1])])
        hold = int(round(args.hold_ms * args.fps / 1000))
        frames = np.concatenate([frames, np.repeat(frames[-1:], hold, 0)]) if hold else frames
        out += write_animation(frames, stem + "_anim" + ("_time" if args.anim_color == "time" else ""),
                               args.animate, args.fps, args.anim_scale)
    for p in out:
        print("  wrote", p)
    return res
