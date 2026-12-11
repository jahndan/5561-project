import argparse
import copy
import json
import math
import os
import time
import numpy as np
import torch


def get_device(name=None):
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.shadow.parameters(), model.parameters()):
            e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)
        for e, b in zip(self.shadow.buffers(), model.buffers()):
            e.copy_(b)


def base_parser(desc, defaults):
    ap = argparse.ArgumentParser(description=desc, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--work-dir", default="work")
    ap.add_argument("--name", default=None, help="run name (default: script-defined)")
    ap.add_argument("--epochs", type=int, default=defaults["epochs"])
    ap.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    ap.add_argument("--lr", type=float, default=defaults["lr"])
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=defaults.get("grad_clip", 1.0))
    ap.add_argument("--ema", type=float, default=defaults.get("ema", 0.0), help="EMA decay, 0 = off")
    ap.add_argument("--warmup-epochs", type=int, default=3)
    ap.add_argument("--no-augment", action="store_true", help="disable random affine augmentation")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--samples-per-char", type=int, default=4, help="generated samples per character")
    ap.add_argument("--sample-only", action="store_true", help="skip training, load checkpoint and generate")
    ap.add_argument("--eval-every", type=int, default=1)
    return ap


def lr_at(step, total, warm, base):
    if step < warm:
        return base * (step + 1) / warm
    return base * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm))) * 0.99 + base * 0.01


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    tot, n, parts = 0.0, 0, {}
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        loss, logs = model.loss(b)
        bs = len(b["x"])
        tot += loss.item() * bs
        n += bs
        for k, v in logs.items():
            parts[k] = parts.get(k, 0.0) + v * bs
    return tot / max(n, 1), {k: v / max(n, 1) for k, v in parts.items()}


def fit(model, train_loader, val_loader, args, device, ckpt_path, make_ckpt):
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    ema = EMA(model, args.ema) if args.ema > 0 else None
    total = args.epochs * len(train_loader)
    warm = args.warmup_epochs * len(train_loader)
    step, best, hist = 0, float("inf"), []
    t0 = time.time()
    for ep in range(args.epochs):
        if hasattr(model, "on_epoch"):
            model.on_epoch(ep, args.epochs)
        model.train()
        tr, n = 0.0, 0
        for b in train_loader:
            b = {k: v.to(device) for k, v in b.items()}
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, warm, args.lr)
            loss, logs = model.loss(b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            if ema:
                ema.update(model)
            tr += loss.item() * len(b["x"])
            n += len(b["x"])
            step += 1
        row = {"epoch": ep + 1, "train": tr / n}
        if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
            m = ema.shadow if ema else model
            val, parts = evaluate(m, val_loader, device)
            row.update(val=val, **{f"val_{k}": v for k, v in parts.items()})
            if val < best:
                best = val
                torch.save(make_ckpt(m), ckpt_path)
        hist.append(row)
        print(f"epoch {ep + 1:4d}/{args.epochs} " + " ".join(f"{k}={v:.4f}" for k, v in row.items() if k != "epoch")
              + f" | {time.time() - t0:.0f}s", flush=True)
    return hist
