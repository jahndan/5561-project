"""Non-autoregressive transformer with duration predictor / length regulator and a CTC aligner.

Alignment: a small ink->text CTC recogniser is trained on the training glyphs; Viterbi forced alignment
gives per-character durations (number of tokens per character) used as duration-predictor targets.
Generation: text encoder -> duration predictor -> length regulator -> parallel transformer decoder.
A global latent z (VAE, trained with a KL term) supplies the diversity a deterministic parallel
decoder would otherwise lack; at inference z ~ N(0, I).
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from .data import CLS_END, CLS_LIFT, collate
from .nn import Block, length_mask


# ----------------------------------------------------------------------------- CTC aligner
class InkCTC(nn.Module):
    def __init__(self, vocab, in_dim, d=128):
        super().__init__()
        self.proj = nn.Linear(in_dim, d)
        self.gru = nn.GRU(d, d, 2, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * d, vocab)

    def forward(self, x, cls):
        f = torch.cat([x, F.one_hot(cls.clamp(0, 2), 3).float()], -1)
        return self.out(self.gru(F.gelu(self.proj(f)))[0])

    def loss(self, batch):
        logits = self(batch["x"], batch["cls"])
        lp = F.log_softmax(logits, -1).transpose(0, 1)
        tl = (batch["chars"] > 0).sum(1)
        l = F.ctc_loss(lp, batch["chars"], batch["lens"], tl, blank=0, zero_infinity=True)
        return l, {"ctc": l.item()}


def ctc_forced_align(logp, target):
    """Viterbi alignment. logp (T,V) log-probs (blank=0), target list[int] -> per-char durations (sums to T)."""
    T, U = len(logp), len(target)
    if U == 1:
        return np.array([T])
    S = 2 * U + 1
    ext = [0] * S
    ext[1::2] = target
    NEG = -1e30
    dp = np.full((T, S), NEG)
    bp = np.zeros((T, S), np.int64)
    dp[0, 0], dp[0, 1] = logp[0, 0], logp[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            best, arg = dp[t - 1, s], s
            if s >= 1 and dp[t - 1, s - 1] > best:
                best, arg = dp[t - 1, s - 1], s - 1
            if s >= 2 and ext[s] != 0 and ext[s] != ext[s - 2] and dp[t - 1, s - 2] > best:
                best, arg = dp[t - 1, s - 2], s - 2
            dp[t, s] = best + logp[t, ext[s]]
            bp[t, s] = arg
    if max(dp[T - 1, S - 1], dp[T - 1, S - 2]) <= NEG / 2:  # target too long for T frames
        return np.diff(np.round(np.linspace(0, T, U + 1)).astype(int))
    s = S - 1 if dp[T - 1, S - 1] >= dp[T - 1, S - 2] else S - 2
    path = np.zeros(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = s
        s = bp[t, s]
    starts = []
    for u in range(U):
        w = np.nonzero(path == 2 * u + 1)[0]
        if len(w) == 0:
            return np.diff(np.round(np.linspace(0, T, U + 1)).astype(int))
        starts.append(int(w[0]))
    starts[0] = 0
    ends = starts[1:] + [T]
    return np.maximum(np.array(ends) - np.array(starts), 1)


def compute_alignments(dataset_for_align, train_ds, val_ds, vocab, args, device, log=print):
    """Train the CTC recogniser, then return {sample_id: durations(int64 array)} for every sample in the dataset."""
    from torch.utils.data import DataLoader
    in_dim = dataset_for_align.repr.D + 3
    model = InkCTC(vocab, in_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3)
    mk = lambda ds, sh: DataLoader(ds, batch_size=64, shuffle=sh, collate_fn=collate)
    tr = mk(train_ds, True)
    for ep in range(args.align_epochs):
        model.train()
        tot = 0.0
        for b in tr:
            b = {k: v.to(device) for k, v in b.items()}
            loss, _ = model.loss(b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += loss.item()
        if (ep + 1) % 5 == 0 or ep + 1 == args.align_epochs:
            log(f"[aligner] epoch {ep + 1}/{args.align_epochs} ctc={tot / len(tr):.4f}")
    model.eval()
    durs = {}
    with torch.no_grad():
        for b in mk(dataset_for_align, False):
            b = {k: v.to(device) for k, v in b.items()}
            lp = F.log_softmax(model(b["x"], b["cls"]), -1).cpu().numpy()
            for i in range(len(lp)):
                T = int(b["lens"][i])
                tgt = [int(c) for c in b["chars"][i].cpu() if c > 0]
                durs[int(b["sid"][i])] = ctc_forced_align(lp[i, :T], tgt).astype(np.int64)
    return durs


# ----------------------------------------------------------------------------- NAR model
class NATTransformer(nn.Module):
    def __init__(self, vocab, groups, start_group, d=256, enc_layers=3, dec_layers=4, heads=4, zdim=16,
                 max_len=1024, dropout=0.1, kl_weight=0.05):
        super().__init__()
        self.groups, self.start_group, self.zdim, self.kl_max, self.kl_w = list(groups), start_group, zdim, kl_weight, 0.0
        D = sum(groups)
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.pos_e = nn.Embedding(64, d)
        self.enc = nn.ModuleList([Block(d, heads, 4, dropout) for _ in range(enc_layers)])
        self.post_in = nn.Linear(D + 3, d)
        self.pos_p = nn.Embedding(max_len, d)
        self.post = nn.ModuleList([Block(d, heads, 4, dropout) for _ in range(2)])
        self.mu, self.lv = nn.Linear(d, zdim), nn.Linear(d, zdim)
        self.zp = nn.Linear(zdim, d)
        self.dur = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 1))
        self.fr = nn.Linear(2, d)
        self.pos_d = nn.Embedding(max_len, d)
        self.dec = nn.ModuleList([Block(d, heads, 4, dropout) for _ in range(dec_layers)])
        self.ln = nn.LayerNorm(d)
        self.out, self.cls = nn.Linear(d, D), nn.Linear(d, 3)

    def on_epoch(self, ep, total):
        self.kl_w = self.kl_max * min(1.0, ep / max(1, 0.3 * total))

    def encode_text(self, chars):
        e = self.tok(chars) + self.pos_e(torch.arange(chars.shape[1], device=chars.device))[None]
        m = (chars > 0)[:, None, None, :]
        m = m | torch.eye(chars.shape[1], dtype=torch.bool, device=chars.device)[None, None]
        for b in self.enc:
            e = b(e, m)
        return e

    def posterior(self, x, cls, lens):
        T = x.shape[1]
        h = self.post_in(torch.cat([x, F.one_hot(cls.clamp(0, 2), 3).float()], -1)) + self.pos_p(torch.arange(T, device=x.device))[None]
        valid = length_mask(lens, T)
        m = valid[:, None, None, :]
        for b in self.post:
            h = b(h, m)
        pooled = (h * valid[..., None]).sum(1) / valid.sum(1, keepdim=True)
        return self.mu(pooled), self.lv(pooled).clamp(-8, 4)

    def regulate(self, e, durs):
        """Repeat each char state durs[b,u] times -> (B,T,d), phase feats (B,T,2), lens."""
        B, U, d = e.shape
        lens = durs.sum(1)
        T = int(lens.max())
        out = e.new_zeros(B, T, d)
        ph = e.new_zeros(B, T, 2)
        for b in range(B):
            idx = torch.repeat_interleave(torch.arange(U, device=e.device), durs[b])
            n = len(idx)
            out[b, :n] = e[b, idx]
            dd = durs[b][idx].float()
            start = torch.cumsum(durs[b], 0) - durs[b]
            pos = torch.arange(n, device=e.device) - start[idx]
            ph[b, :n, 0] = pos.float() / dd
            ph[b, :n, 1] = 1.0 / dd
        return out, ph, lens

    def decode(self, e, z, durs):
        zp = self.zp(z)[:, None]
        fr, ph, lens = self.regulate(e + zp, durs)
        T = fr.shape[1]
        h = fr + self.fr(ph) + self.pos_d(torch.arange(T, device=e.device))[None]
        valid = length_mask(lens, T)
        m = valid[:, None, None, :] | torch.eye(T, dtype=torch.bool, device=e.device)[None, None]
        for b in self.dec:
            h = b(h, m)
        h = self.ln(h)
        return self.out(h), self.cls(h), lens

    def loss(self, batch):
        x, cls, gm, lens, chars, durs = batch["x"], batch["cls"], batch["gm"], batch["lens"], batch["chars"], batch["dur"]
        cmask = chars > 0
        durs = durs * cmask
        e = self.encode_text(chars)
        mu, lv = self.posterior(x, cls, lens)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * lv)
        logd = self.dur(torch.cat([e, self.zp(z)[:, None].expand_as(e)], -1))[..., 0]
        dur_loss = (((logd - torch.log(durs.clamp(min=1).float())) ** 2) * cmask).sum() / cmask.sum()
        xh, ch, dl = self.decode(e, z, durs)
        assert (dl == lens).all(), "alignment durations must sum to the sequence length"
        T = x.shape[1]
        valid = length_mask(lens, T).float()
        dm = torch.repeat_interleave(gm, torch.tensor(self.groups, device=x.device), dim=-1) * valid[..., None]
        rec = ((xh - x).abs() * dm).sum() / dm.sum()
        ce = (F.cross_entropy(ch.transpose(1, 2), cls, reduction="none") * valid).sum() / valid.sum()
        kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(-1)).mean()
        loss = rec + ce + dur_loss + self.kl_w * kl
        return loss, {"rec": rec.item(), "ce": ce.item(), "dur": dur_loss.item(), "kl": kl.item()}

    @torch.no_grad()
    def generate(self, chars, max_len, temperature=1.0):
        B, dev = chars.shape[0], chars.device
        cmask = chars > 0
        e = self.encode_text(chars)
        z = torch.randn(B, self.zdim, device=dev) * temperature
        logd = self.dur(torch.cat([e, self.zp(z)[:, None].expand_as(e)], -1))[..., 0]
        durs = torch.exp(logd).round().clamp(min=1).long() * cmask
        for b in range(B):  # cap total length
            tot = int(durs[b].sum())
            if tot > max_len:
                durs[b] = (durs[b].float() * max_len / tot).floor().clamp(min=1).long() * cmask[b]
        xh, ch, lens = self.decode(e, z, durs)
        cl = ch.argmax(-1)
        T = xh.shape[1]
        cl = torch.where(cl == CLS_END, torch.full_like(cl, CLS_LIFT), cl)
        cl[torch.arange(B, device=dev), lens - 1] = CLS_END
        return {"x": xh, "cls": cl, "lens": lens}
