"""Pen timeline: stroke durations come from the data, pen-up gaps from the sample (`gaps`, in time
steps) or, for generated samples, from the dataset-wide gap summary (work/gap_model.json).
In the recorded data the gap length correlates only weakly with jump distance (r ~ 0.17), so the
gap model is simply the median gap."""
import json
import os
import numpy as np
from .bezier import sample_bezier

DEFAULT_GAP_STEPS = 15.0


def summarize_gaps(gaps, dt_ms):
    g = np.asarray(gaps, np.float64)
    return {"dt_ms": float(dt_ms), "n": int(len(g)), "median_steps": float(np.median(g)),
            "p10_steps": float(np.percentile(g, 10)), "p90_steps": float(np.percentile(g, 90))}


def load_gap_model(path):
    if path and os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def sample_gaps(sample, n_strokes, gap_model=None, axis="clock"):
    """Gaps (steps) after each stroke but the last. axis='writing' removes pen-up time."""
    if axis == "writing":
        return np.zeros(max(n_strokes - 1, 0))
    g = sample.get("gaps")
    if g is not None and len(g) == n_strokes - 1:
        return np.asarray(g, np.float64)
    med = gap_model["median_steps"] if gap_model else DEFAULT_GAP_STEPS
    return np.full(max(n_strokes - 1, 0), med)


def bezier_timeline(strokes, gaps, subdiv=1):
    """-> list of (points (n,2), time (n,) in steps), total time (steps)."""
    out, cur = [], 0.0
    for i, st in enumerate(strokes):
        pts = sample_bezier(st, subdiv=subdiv)
        t = cur + np.arange(len(pts)) / subdiv
        out.append((pts, t))
        cur = t[-1] + (gaps[i] if i < len(gaps) else 0.0)
    return out, float(out[-1][1][-1]) if out else 0.0
