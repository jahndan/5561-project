"""Datasets, token representations and decoders shared by all model scripts.

Two stroke representations
  points : stroke = (n,2) polyline sampled at uniform time steps
  bezier : stroke = {"ctrl": (m,4,2), "dur": (m,)}  cubic segments + duration in time steps

Two token views
  offset (AR / NAR models): relative tokens, stroke-5 style pen state
      points : [dx dy]                               (1 group of 2)
      bezier : [start(2) c1(2) c2(2) c3(2) logdur]   (c* relative to segment start P0;
               `start` = jump from previous stroke end, only valid on a stroke's first segment)
  abs (flow model): absolute coordinates
      points : [x y]            bezier : [P0 P1 P2 P3 logdur]
Pen state per token: 0 = pen stays down (next token continues the stroke),
                     1 = stroke ends after this token (next token starts a new stroke),
                     2 = end of glyph.
"""
import pickle
import numpy as np
import torch

CLS_DRAW, CLS_LIFT, CLS_END = 0, 1, 2
ORIGIN = np.array([0.5, 0.5], np.float32)
ABS_SCALE = 0.3


class Repr:
    def __init__(self, name, groups, start_group, abs_dim):
        self.name, self.groups, self.start_group, self.abs_dim = name, groups, start_group, abs_dim
        self.D = sum(groups)
        self.G = len(groups)
        self.has_dur = name == "bezier"

    def group_slices(self):
        o, out = 0, []
        for g in self.groups:
            out.append(slice(o, o + g))
            o += g
        return out


POINTS = Repr("points", [2], None, 2)
BEZIER = Repr("bezier", [2, 2, 2, 2, 1], 0, 9)
REPRS = {"points": POINTS, "bezier": BEZIER}


def load_pkl(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def save_pkl(obj, path):
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


# ----------------------------------------------------------------------------- tokenization
def tokenize_offset(repr_, strokes):
    xs, cl, gm = [], [], []
    prev = ORIGIN.copy()
    for si, s in enumerate(strokes):
        last_stroke = si == len(strokes) - 1
        if repr_.name == "points":
            s = np.asarray(s, np.float32)
            off = np.diff(np.vstack([prev[None], s]), axis=0)
            c = np.zeros(len(s), np.int64)
            c[-1] = CLS_END if last_stroke else CLS_LIFT
            xs.append(off)
            cl.append(c)
            gm.append(np.ones((len(s), 1), np.float32))
            prev = s[-1]
        else:
            ctrl, dur = s["ctrl"].astype(np.float32), s["dur"].astype(np.float32)
            m = len(ctrl)
            x = np.zeros((m, 9), np.float32)
            g = np.ones((m, 5), np.float32)
            g[:, 0] = 0
            g[0, 0] = 1
            x[0, 0:2] = ctrl[0, 0] - prev
            p0 = ctrl[:, 0]
            x[:, 2:4] = ctrl[:, 1] - p0
            x[:, 4:6] = ctrl[:, 2] - p0
            x[:, 6:8] = ctrl[:, 3] - p0
            x[:, 8] = np.log(np.maximum(dur, 1.0))
            c = np.zeros(m, np.int64)
            c[-1] = CLS_END if last_stroke else CLS_LIFT
            xs.append(x)
            cl.append(c)
            gm.append(g)
            prev = ctrl[-1, 3]
    return np.concatenate(xs), np.concatenate(cl), np.concatenate(gm)


def tokenize_abs(repr_, strokes):
    """Absolute view -> raw (T, abs_dim) (logdur raw, coords unscaled), cls."""
    xs, cl = [], []
    for si, s in enumerate(strokes):
        last_stroke = si == len(strokes) - 1
        if repr_.name == "points":
            s = np.asarray(s, np.float32)
            c = np.zeros(len(s), np.int64)
            c[-1] = CLS_END if last_stroke else CLS_LIFT
            xs.append(s)
            cl.append(c)
        else:
            ctrl, dur = s["ctrl"].astype(np.float32), s["dur"].astype(np.float32)
            m = len(ctrl)
            x = np.concatenate([ctrl.reshape(m, 8), np.log(np.maximum(dur, 1.0))[:, None]], 1)
            c = np.zeros(m, np.int64)
            c[-1] = CLS_END if last_stroke else CLS_LIFT
            xs.append(x)
            cl.append(c)
    return np.concatenate(xs), np.concatenate(cl)


# ----------------------------------------------------------------------------- normalisation
class Normalizer:
    """Per-group scalar scaling (zero mean except for log-duration)."""

    def __init__(self, repr_, std, dur_mean=0.0):
        self.repr, self.std, self.dur_mean = repr_, np.asarray(std, np.float32), float(dur_mean)

    @classmethod
    def fit(cls, repr_, token_sets):
        sq = [[] for _ in repr_.groups]
        durs = []
        for x, _, gm in token_sets:
            for g, sl in enumerate(repr_.group_slices()):
                v = x[gm[:, g] > 0][:, sl]
                if repr_.has_dur and g == repr_.G - 1:
                    durs.append(v.reshape(-1))
                else:
                    sq[g].append((v ** 2).reshape(-1))
        dur_mean = float(np.concatenate(durs).mean()) if durs else 0.0
        std = []
        for g in range(repr_.G):
            if repr_.has_dur and g == repr_.G - 1:
                std.append(float(np.concatenate(durs).std()) + 1e-6)
            else:
                std.append(float(np.sqrt(np.concatenate(sq[g]).mean())) + 1e-6)
        return cls(repr_, std, dur_mean)

    def _vec(self):
        mean = np.zeros(self.repr.D, np.float32)
        std = np.zeros(self.repr.D, np.float32)
        for g, sl in enumerate(self.repr.group_slices()):
            std[sl] = self.std[g]
            if self.repr.has_dur and g == self.repr.G - 1:
                mean[sl] = self.dur_mean
        return mean, std

    def norm(self, x, gm):
        mean, std = self._vec()
        gx = np.repeat(gm, self.repr.groups, axis=1)
        return ((x - mean) / std * gx).astype(np.float32)

    def denorm(self, x):
        mean, std = self._vec()
        return x * std + mean

    def state(self):
        return dict(std=self.std.tolist(), dur_mean=self.dur_mean)

    @classmethod
    def from_state(cls, repr_, st):
        return cls(repr_, st["std"], st["dur_mean"])


def abs_normalize(repr_, x, norm):
    x = x.copy()
    if repr_.name == "points":
        return ((x - ORIGIN) / ABS_SCALE).astype(np.float32)
    x[:, :8] = (x[:, :8].reshape(-1, 4, 2) - ORIGIN).reshape(-1, 8) / ABS_SCALE
    x[:, 8] = (x[:, 8] - norm.dur_mean) / norm.std[-1]
    return x.astype(np.float32)


def abs_denormalize(repr_, x, norm):
    x = np.asarray(x, np.float32).copy()
    if repr_.name == "points":
        return x * ABS_SCALE + ORIGIN
    x[:, :8] = (x[:, :8].reshape(-1, 4, 2) * ABS_SCALE + ORIGIN).reshape(-1, 8)
    x[:, 8] = x[:, 8] * norm.std[-1] + norm.dur_mean
    return x


# ----------------------------------------------------------------------------- decoding
def decode_offset(repr_, x, cls):
    """x: denormalised offset tokens (T,D), cls (T,) -> list of strokes."""
    strokes, T = [], len(x)
    if repr_.name == "points":
        pos, cur = ORIGIN.copy(), []
        for t in range(T):
            pos = pos + x[t, :2]
            cur.append(pos.copy())
            if cls[t] in (CLS_LIFT, CLS_END):
                strokes.append(np.array(cur, np.float32))
                cur = []
                if cls[t] == CLS_END:
                    break
        if cur:
            strokes.append(np.array(cur, np.float32))
        return strokes
    prev, first, ctrls, durs, p3 = ORIGIN.copy(), True, [], [], None
    for t in range(T):
        p0 = prev + x[t, 0:2] if first else p3
        p1, p2, p3 = p0 + x[t, 2:4], p0 + x[t, 4:6], p0 + x[t, 6:8]
        ctrls.append(np.stack([p0, p1, p2, p3]))
        durs.append(max(1.0, float(np.exp(np.clip(x[t, 8], -2, 6)))))
        first = False
        if cls[t] in (CLS_LIFT, CLS_END):
            strokes.append({"ctrl": np.array(ctrls, np.float32), "dur": np.array(durs, np.float32)})
            ctrls, durs, first, prev = [], [], True, p3
            if cls[t] == CLS_END:
                break
    if ctrls:
        strokes.append({"ctrl": np.array(ctrls, np.float32), "dur": np.array(durs, np.float32)})
    return strokes


def decode_abs(repr_, x, cls):
    """x: denormalised absolute tokens (T, abs_dim), cls (T,) -> list of strokes."""
    strokes, T = [], len(x)
    if repr_.name == "points":
        cur = []
        for t in range(T):
            cur.append(x[t, :2])
            if cls[t] in (CLS_LIFT, CLS_END):
                strokes.append(np.array(cur, np.float32))
                cur = []
                if cls[t] == CLS_END:
                    break
        if cur:
            strokes.append(np.array(cur, np.float32))
        return strokes
    ctrls, durs = [], []
    for t in range(T):
        c = x[t, :8].reshape(4, 2).copy()
        if ctrls:
            c[0] = ctrls[-1][3]
        ctrls.append(c)
        durs.append(max(1.0, float(np.exp(np.clip(x[t, 8], -2, 6)))))
        if cls[t] in (CLS_LIFT, CLS_END):
            strokes.append({"ctrl": np.array(ctrls, np.float32), "dur": np.array(durs, np.float32)})
            ctrls, durs = [], []
            if cls[t] == CLS_END:
                break
    if ctrls:
        strokes.append({"ctrl": np.array(ctrls, np.float32), "dur": np.array(durs, np.float32)})
    return strokes


# ----------------------------------------------------------------------------- augmentation
def random_affine(rng, rot_deg=4.0, scale=0.1, aspect=0.05, shift=0.02):
    th = np.radians(rng.uniform(-rot_deg, rot_deg))
    s = rng.uniform(1 - scale, 1 + scale)
    a = rng.uniform(1 - aspect, 1 + aspect)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A = (R @ np.diag([s * a, s / a])).astype(np.float32)
    b = rng.uniform(-shift, shift, 2).astype(np.float32)
    return A, b


def affine_strokes(repr_, strokes, A, b):
    f = lambda p: (np.asarray(p, np.float32) - ORIGIN) @ A.T + ORIGIN + b
    if repr_.name == "points":
        return [f(s) for s in strokes]
    return [{"ctrl": f(s["ctrl"].reshape(-1, 2)).reshape(-1, 4, 2), "dur": s["dur"]} for s in strokes]


# ----------------------------------------------------------------------------- dataset
class GlyphDataset(torch.utils.data.Dataset):
    def __init__(self, data, repr_, split, vocab, norm=None, view="offset", augment=False,
                 max_tokens=None, extra=None, seed=0):
        self.repr, self.view, self.norm, self.augment = repr_, view, norm, augment
        self.c2i = {c: i for i, c in enumerate(vocab)}
        self.items = [(i, s) for i, s in enumerate(data["samples"])
                      if split is None or s["split"] == split or (isinstance(split, (list, tuple)) and s["split"] in split)]
        self.extra = extra or {}
        self.rng = np.random.default_rng(seed)
        if max_tokens is not None:
            keep = [(i, s) for i, s in self.items if self._len(s) <= max_tokens]
            self.dropped = len(self.items) - len(keep)
            self.items = keep
        else:
            self.dropped = 0

    def _len(self, s):
        return sum(len(st) if self.repr.name == "points" else len(st["ctrl"]) for st in s["strokes"])

    def __len__(self):
        return len(self.items)

    def raw_tokens(self):
        return [tokenize_offset(self.repr, s["strokes"]) for _, s in self.items]

    def __getitem__(self, k):
        sid, s = self.items[k]
        strokes = s["strokes"]
        if self.augment:
            A, b = random_affine(self.rng)
            strokes = affine_strokes(self.repr, strokes, A, b)
        out = {"sid": sid, "chars": torch.tensor([self.c2i[c] for c in s["char"]], dtype=torch.long)}
        if self.view == "offset":
            x, c, gm = tokenize_offset(self.repr, strokes)
            out.update(x=torch.from_numpy(self.norm.norm(x, gm)), cls=torch.from_numpy(c), gm=torch.from_numpy(gm))
        else:
            x, c = tokenize_abs(self.repr, strokes)
            out.update(x=torch.from_numpy(abs_normalize(self.repr, x, self.norm)), cls=torch.from_numpy(c))
        if "dur" in self.extra:
            out["dur"] = torch.from_numpy(self.extra["dur"][sid])
        return out


def collate(batch, pad_to=None, cls_pad=0):
    B = len(batch)
    lens = torch.tensor([len(b["x"]) for b in batch])
    T = pad_to or int(lens.max())
    D = batch[0]["x"].shape[1]
    x = torch.zeros(B, T, D)
    cls = torch.full((B, T), cls_pad, dtype=torch.long)
    U = max(len(b["chars"]) for b in batch)
    chars = torch.zeros(B, U, dtype=torch.long)
    out = {"lens": lens, "chars": chars, "sid": torch.tensor([b["sid"] for b in batch])}
    if "gm" in batch[0]:
        gm = torch.zeros(B, T, batch[0]["gm"].shape[1])
        out["gm"] = gm
    if "dur" in batch[0]:
        out["dur"] = torch.ones(B, U, dtype=torch.long)
    for i, b in enumerate(batch):
        n = len(b["x"])
        x[i, :n] = b["x"]
        cls[i, :n] = b["cls"]
        chars[i, :len(b["chars"])] = b["chars"]
        if "gm" in b:
            out["gm"][i, :n] = b["gm"]
        if "dur" in b:
            out["dur"][i, :len(b["dur"])] = b["dur"]
    out.update(x=x, cls=cls)
    return out
