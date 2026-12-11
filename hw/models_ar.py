"""Autoregressive models: Graves-style LSTM + soft window + MDN, and decoder-only transformer + MDN."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .data import CLS_END, CLS_LIFT
from .nn import MDNHead, Block, length_mask


def _prev_inputs(x, cls):
    """Teacher-forcing inputs: previous token features (+ one-hot pen state), zeros at t=0."""
    oh = F.one_hot(cls.clamp(0, 2), 3).float()
    cur = torch.cat([x, oh], -1)
    return torch.cat([torch.zeros_like(cur[:, :1]), cur[:, :-1]], 1)


def _gm_vec(groups, start_group, first):
    """(B,D) multiplier that zeros the start-offset group unless the token begins a stroke."""
    B = first.shape[0]
    m = torch.ones(B, sum(groups), device=first.device)
    if start_group is not None:
        o = sum(groups[:start_group])
        m[:, o:o + groups[start_group]] = first.float()[:, None]
    return m


def _finish(xs, cs, lens, max_len):
    x, c = torch.stack(xs, 1), torch.stack(cs, 1)
    for i in range(len(lens)):
        if lens[i] == 0:  # never produced END
            lens[i] = max_len
            c[i, max_len - 1] = CLS_END
    return {"x": x, "cls": c, "lens": lens}


class GravesLSTM(nn.Module):
    """LSTM(1) -> soft Gaussian window over the text -> LSTM(2..n) with skip connections -> MDN + pen-state head."""

    def __init__(self, vocab, groups, start_group, hidden=256, layers=3, K=20, Kw=5, emb=64):
        super().__init__()
        self.groups, self.start_group, self.Kw, self.H, self.E = list(groups), start_group, Kw, hidden, emb
        D = sum(groups)
        self.Din = D + 3
        self.emb = nn.Embedding(vocab, emb, padding_idx=0)
        self.l1 = nn.LSTMCell(self.Din + emb, hidden)
        self.win = nn.Linear(hidden, 3 * Kw)
        self.rnns = nn.ModuleList([nn.LSTM(self.Din + hidden + emb, hidden, batch_first=True) for _ in range(layers - 1)])
        self.mdn = MDNHead(hidden * layers, K, groups)
        self.cls = nn.Linear(hidden * layers, 3)

    def _window(self, h, kappa, c, cmask):
        a, b, k = self.win(h).clamp(-6, 4).chunk(3, -1)
        a, b = a.exp(), b.exp()
        kappa = kappa + 0.1 * k.exp()
        u = torch.arange(c.shape[1], device=c.device).float()
        phi = (a[:, :, None] * torch.exp(-b[:, :, None] * (kappa[:, :, None] - u) ** 2)).sum(1) * cmask
        return kappa, (phi[:, :, None] * c).sum(1)

    def loss(self, batch):
        x, cls, gm, lens, chars = batch["x"], batch["cls"], batch["gm"], batch["lens"], batch["chars"]
        B, T, _ = x.shape
        xin = _prev_inputs(x, cls)
        c, cmask = self.emb(chars), (chars > 0).float()
        h = cc = torch.zeros(B, self.H, device=x.device)
        kappa, w = torch.zeros(B, self.Kw, device=x.device), torch.zeros(B, self.E, device=x.device)
        H1, W = [], []
        for t in range(T):
            h, cc = self.l1(torch.cat([xin[:, t], w], -1), (h, cc))
            kappa, w = self._window(h, kappa, c, cmask)
            H1.append(h)
            W.append(w)
        H1, W = torch.stack(H1, 1), torch.stack(W, 1)
        outs, inp = [H1], H1
        for rnn in self.rnns:
            inp, _ = rnn(torch.cat([xin, inp, W], -1))
            outs.append(inp)
        feat = torch.cat(outs, -1)
        valid = length_mask(lens, T).float()
        nll = (self.mdn.nll(feat, x, gm) * valid).sum() / valid.sum()
        ce = (F.cross_entropy(self.cls(feat).transpose(1, 2), cls, reduction="none") * valid).sum() / valid.sum()
        return nll + ce, {"nll": nll.item(), "ce": ce.item()}

    @torch.no_grad()
    def generate(self, chars, max_len, bias=0.0):
        B, dev = chars.shape[0], chars.device
        c, cmask = self.emb(chars), (chars > 0).float()
        h = cc = torch.zeros(B, self.H, device=dev)
        kappa, w = torch.zeros(B, self.Kw, device=dev), torch.zeros(B, self.E, device=dev)
        states = [None] * len(self.rnns)
        xin = torch.zeros(B, self.Din, device=dev)
        first = torch.ones(B, dtype=torch.bool, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        lens = torch.zeros(B, dtype=torch.long, device=dev)
        xs, cs = [], []
        for t in range(max_len):
            h, cc = self.l1(torch.cat([xin, w], -1), (h, cc))
            kappa, w = self._window(h, kappa, c, cmask)
            outs, inp = [h], h
            for i, rnn in enumerate(self.rnns):
                o, states[i] = rnn(torch.cat([xin, inp, w], -1)[:, None], states[i])
                inp = o[:, 0]
                outs.append(inp)
            feat = torch.cat(outs, -1)
            x = self.mdn.sample(feat, bias) * _gm_vec(self.groups, self.start_group, first)
            cl = torch.multinomial(F.softmax(self.cls(feat) * (1 + bias), -1), 1)[:, 0]
            xs.append(x * (~done)[:, None])
            cs.append(cl)
            newly = (cl == CLS_END) & ~done
            lens[newly] = t + 1
            done |= newly
            first = cl == CLS_LIFT
            xin = torch.cat([x, F.one_hot(cl, 3).float()], -1)
            if done.all():
                break
        return _finish(xs, cs, lens, len(xs))


class DecoderAR(nn.Module):
    """Decoder-only transformer. Sequence = [text tokens][ink tokens]; MDN + pen-state heads on ink positions."""

    def __init__(self, vocab, groups, start_group, d=256, layers=6, heads=8, K=20, max_len=1024, dropout=0.1):
        super().__init__()
        self.groups, self.start_group = list(groups), start_group
        D = sum(groups)
        self.tok = nn.Embedding(vocab, d, padding_idx=0)
        self.inp = nn.Linear(D + 3, d)
        self.start = nn.Parameter(torch.randn(d) * 0.02)
        self.pos = nn.Embedding(max_len, d)
        self.blocks = nn.ModuleList([Block(d, heads, 4, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.mdn = MDNHead(d, K, groups)
        self.cls = nn.Linear(d, 3)

    def hidden(self, chars, prev):
        B, U = chars.shape
        T = prev.shape[1]
        ink = torch.cat([self.start.expand(B, 1, -1), self.inp(prev[:, 1:])], 1)
        seq = torch.cat([self.tok(chars), ink], 1)
        L = U + T
        seq = seq + self.pos(torch.arange(L, device=seq.device))[None]
        keyvalid = torch.cat([chars > 0, torch.ones(B, T, dtype=torch.bool, device=chars.device)], 1)
        causal = torch.tril(torch.ones(L, L, dtype=torch.bool, device=seq.device))
        mask = (causal[None] & keyvalid[:, None, :]) | torch.eye(L, dtype=torch.bool, device=seq.device)[None]
        mask = mask[:, None]
        for blk in self.blocks:
            seq = blk(seq, mask)
        return self.ln(seq)[:, U:]

    def loss(self, batch):
        x, cls, gm, lens, chars = batch["x"], batch["cls"], batch["gm"], batch["lens"], batch["chars"]
        T = x.shape[1]
        feat = self.hidden(chars, _prev_inputs(x, cls))
        valid = length_mask(lens, T).float()
        nll = (self.mdn.nll(feat, x, gm) * valid).sum() / valid.sum()
        ce = (F.cross_entropy(self.cls(feat).transpose(1, 2), cls, reduction="none") * valid).sum() / valid.sum()
        return nll + ce, {"nll": nll.item(), "ce": ce.item()}

    @torch.no_grad()
    def generate(self, chars, max_len, bias=0.0):
        B, dev = chars.shape[0], chars.device
        D = sum(self.groups)
        prev = torch.zeros(B, max_len, D + 3, device=dev)
        first = torch.ones(B, dtype=torch.bool, device=dev)
        done = torch.zeros(B, dtype=torch.bool, device=dev)
        lens = torch.zeros(B, dtype=torch.long, device=dev)
        xs, cs = [], []
        for t in range(max_len):
            feat = self.hidden(chars, prev[:, :t + 1])[:, -1]
            x = self.mdn.sample(feat, bias) * _gm_vec(self.groups, self.start_group, first)
            cl = torch.multinomial(F.softmax(self.cls(feat) * (1 + bias), -1), 1)[:, 0]
            xs.append(x * (~done)[:, None])
            cs.append(cl)
            newly = (cl == CLS_END) & ~done
            lens[newly] = t + 1
            done |= newly
            first = cl == CLS_LIFT
            if t + 1 < max_len:
                prev[:, t + 1] = torch.cat([x, F.one_hot(cl, 3).float()], -1)
            if done.all():
                break
        return _finish(xs, cs, lens, len(xs))
