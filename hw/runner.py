"""Shared train / sample driver used by the 8 model scripts."""
import os
import numpy as np
import torch
from torch.utils.data import DataLoader
from . import data as D
from .train import base_parser, get_device, seed_all, fit
from .models_ar import GravesLSTM, DecoderAR
from .models_nat import NATTransformer, compute_alignments
from .models_flow import FlowTransformer


def build_model(arch, cfg):
    if arch == "lstm":
        return GravesLSTM(**cfg)
    if arch == "dec":
        return DecoderAR(**cfg)
    if arch == "nat":
        return NATTransformer(**cfg)
    if arch == "flow":
        return FlowTransformer(**cfg)
    raise ValueError(arch)


def run(arch, repr_name, desc, defaults, model_args, gen_args, extra_args=None, argv=None):
    """model_args: dict of architecture hyper-parameters (becomes constructor kwargs);
    gen_args: {flag_name: (type, default, help)} sampling options forwarded to model.generate."""
    ap = base_parser(desc, defaults)
    for k, v in model_args.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    for k, (t, dflt, h) in gen_args.items():
        ap.add_argument("--" + k.replace("_", "-"), type=t, default=dflt, help=h)
    for k, (t, dflt, h) in (extra_args or {}).items():
        ap.add_argument("--" + k.replace("_", "-"), type=t, default=dflt, help=h)
    args = ap.parse_args(argv)
    seed_all(args.seed)
    device = get_device(args.device)
    repr_ = D.REPRS[repr_name]
    name = args.name or f"{arch}_{repr_name}"
    wd = args.work_dir
    for sub in ("models", "samples"):
        os.makedirs(os.path.join(wd, sub), exist_ok=True)
    ckpt_path = os.path.join(wd, "models", f"{name}.pt")
    data_path = os.path.join(wd, "points.pkl" if repr_name == "points" else "beziers.pkl")
    if not os.path.exists(data_path):
        raise SystemExit(f"missing {data_path}: run 01_prepare_data.py" + ("" if repr_name == "points" else " and `02_fit_curves.py data`"))
    data = D.load_pkl(data_path)
    vocab = ["<pad>"] + data["charset"]
    view = "abs" if arch == "flow" else "offset"
    print(f"[{name}] device={device} repr={repr_name} view={view}")

    if not args.sample_only:
        tr_raw = D.GlyphDataset(data, repr_, "train", vocab)
        norm = D.Normalizer.fit(repr_, tr_raw.raw_tokens())
        max_tokens, extra = None, None
        lens_all = np.array([len(t[0]) for t in tr_raw.raw_tokens()])
        if arch == "flow":
            Tmax = int(np.ceil(np.percentile(lens_all, 99.5) / 8) * 8)
            max_tokens = Tmax
        else:
            Tmax = int(lens_all.max())
        if arch == "nat":
            ds_a = lambda split: D.GlyphDataset(data, repr_, split, vocab, norm=norm, view="offset")
            durs = compute_alignments(ds_a(None), ds_a("train"), ds_a("val"), len(vocab), args, device)
            extra = {"dur": durs}
        mk = lambda split, aug: D.GlyphDataset(data, repr_, split, vocab, norm=norm, view=view, augment=aug,
                                               max_tokens=max_tokens, extra=extra, seed=args.seed)
        train_ds, val_ds = mk("train", not args.no_augment), mk("val", False)
        if train_ds.dropped:
            print(f"dropped {train_ds.dropped} train samples longer than {max_tokens} tokens")
        col = lambda b: D.collate(b, pad_to=Tmax if arch == "flow" else None, cls_pad=3 if arch == "flow" else 0)
        tl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=col, drop_last=len(train_ds) > args.batch_size)
        vl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=col)
        cfg = {k: getattr(args, k) for k in model_args}
        cfg.update(vocab=len(vocab))
        if arch == "flow":
            cfg.update(cont_dim=repr_.abs_dim, Tmax=Tmax)
        else:
            cfg.update(groups=repr_.groups, start_group=repr_.start_group)
        if arch in ("dec", "nat"):
            cfg["max_len"] = max(1024, Tmax + 64)
        model = build_model(arch, cfg).to(device)
        print(f"parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M | train={len(train_ds)} val={len(val_ds)} Tmax={Tmax}")
        make_ckpt = lambda m: {"arch": arch, "repr": repr_name, "cfg": cfg, "state": m.state_dict(),
                               "norm": norm.state(), "vocab": vocab, "Tmax": Tmax}
        hist = fit(model, tl, vl, args, device, ckpt_path, make_ckpt)
        np.savez(os.path.join(wd, "models", f"{name}_history.npz"),
                 **{k: np.array([h.get(k, np.nan) for h in hist]) for k in hist[0]})

    # ---- generation
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(ck["arch"], ck["cfg"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    norm = D.Normalizer.from_state(repr_, ck["norm"])
    vocab, Tmax = ck["vocab"], ck["Tmax"]
    chars = [c for c in vocab[1:] for _ in range(args.samples_per_char)]
    max_len = Tmax + 16
    gkw = {k: getattr(args, k) for k in gen_args}
    out = []
    for i in range(0, len(chars), 64):
        chunk = chars[i:i + 64]
        ids = torch.tensor([[vocab.index(c)] for c in chunk], device=device)
        res = model.generate(ids, max_len, **gkw)
        x, cls, lens = res["x"].cpu().numpy(), res["cls"].cpu().numpy(), res["lens"].cpu().numpy()
        for j, c in enumerate(chunk):
            n = int(lens[j])
            if arch == "flow":
                strokes = D.decode_abs(repr_, D.abs_denormalize(repr_, x[j, :n], norm), cls[j, :n])
            else:
                strokes = D.decode_offset(repr_, norm.denorm(x[j, :n]), cls[j, :n])
            out.append({"char": c, "kind": repr_name, "strokes": strokes})
    path = os.path.join(wd, "samples", f"{name}.pkl")
    D.save_pkl(out, path)
    print(f"wrote {len(out)} samples -> {path}")
    return out
