"""Unified-action controller. ONE categorical head over ACTS = [reason_more, call, ask, result] at every
decision (no separate halt gate). Each decision runs one learned workspace update h <- step(h, history, context);
reason_more emits nothing external and returns to the same action choice with the updated h."""
import torch, torch.nn as nn
from common import *
LR_, LD, LH = 44, 27, 14
ACTS = ["reason_more", "call", "ask", "result"]
SPECIAL = ["<pad>", "<sep>", "<none>", "call", "ask", "->", "q0", "q1"] + [f"slot{k}" for k in range(K)] + REFS
def build_vocab(texts):
    w = set()
    for t in texts: w |= set(t.split())
    return SPECIAL + sorted(w - set(SPECIAL))
class Ctl(nn.Module):
    def __init__(s, nvoc, d=64):
        super().__init__()
        s.tok = nn.Embedding(nvoc, d); s.pos = nn.Embedding(LR_, d); s.seg = nn.Embedding(K + 2, d)
        s.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 128, 0.0, batch_first=True), 2, enable_nested_tensor=False)
        s.delib = nn.TransformerDecoderLayer(d, 4, 128, 0.0, batch_first=True); s.gru = nn.GRUCell(d, d)
        s.h0 = nn.Parameter(torch.zeros(d)); s.hpos = nn.Embedding(LH + 1, d)
        s.act = nn.Linear(d, len(ACTS))  # the single shared action softmax
        s.clause = nn.Linear(d, 2); s.res = nn.Linear(d, len(REFS))
        s.slotq = nn.Linear(d, d); s.argm = nn.Sequential(nn.Linear(2 * d, d), nn.ReLU(), nn.Linear(d, 2 * len(REFS)))
        s.register_buffer("pi", torch.tensor(list(range(LR_)) + list(range(LD)) * K))
        s.register_buffer("si", torch.tensor([0] * LR_ + sum([[k + 1] * LD for k in range(K)], [])))
        s.register_buffer("seps", torch.tensor([LR_ + k * LD for k in range(K)]))
    def context(s, x):
        m = x == 0; return s.enc(s.tok(x) + s.pos(s.pi) + s.seg(s.si), src_key_padding_mask=m), m
    def step(s, h, hist, c, m):
        q = torch.cat([h[:, None], s.tok(hist) + s.seg.weight[K + 1]], 1) + s.hpos.weight[None, :hist.shape[1] + 1]
        qm = torch.cat([torch.zeros_like(hist[:, :1], dtype=torch.bool), hist == 0], 1)
        return s.gru(s.delib(q, c, tgt_key_padding_mask=qm, memory_key_padding_mask=m)[:, 0], h)
    def heads(s, h, c, slot=None):
        sl = torch.einsum("bd,bkd->bk", s.slotq(h), c[:, s.seps])
        if slot is None: slot = sl.argmax(1)
        a = s.argm(torch.cat([h, c[:, s.seps][torch.arange(len(h)), slot]], 1)).view(-1, 2, len(REFS))
        return dict(act=s.act(h), slot=sl, x=a[:, 0], y=a[:, 1], clause=s.clause(h), res=s.res(h), slot_used=slot)
