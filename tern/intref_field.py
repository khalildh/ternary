"""Single-stream CPU reference for examples/hybrid_int_field.tern."""
import numpy as np

from . import intref_hybrid as H
from .intref_hybrid_decode import Decoder


class Field:
    def __init__(self, cfg, par, frame, anchor, wells):
        recent = frame - anchor - wells
        if min(anchor, wells) < 0 or recent < 1:
            raise ValueError("invalid field budget")
        d = self.decoder = Decoder(cfg, par, tmax=frame, window=cfg.window, qlevels=cfg.qlevels)
        if d.win and (anchor < d.win[1] or recent < d.win[0].max()):
            raise ValueError("field must preserve local windows and sinks")
        self.anchor, self.wells = anchor, wells
        self.raw = np.zeros((cfg.NL, frame, 2 * cfg.D), np.int32)
        self.sums = np.zeros((cfg.NL, wells, 2 * cfg.D), np.int64)
        self.mass = np.ones((cfg.NL, wells), np.int64)
        self.bias = np.zeros((cfg.NL, frame), np.int64)
        d.cache_adapter = self

    def capture(self, layer, pos, kv):
        self.raw[layer, pos] = kv[0]

    def compact(self, record):
        d, a, b = self.decoder, self.anchor, self.anchor + self.wells
        cfg = d.cfg
        for l, x in enumerate(self.raw):
            if self.wells:
                delta = x[a:b, :cfg.D].astype(np.int64) - x[b, :cfg.D]
                j = np.argmin((delta ** 2).sum(axis=1))
                m = int(self.mass[l, j])
                if m >= 2**32:
                    raise OverflowError("field mass limit")
                total = self.sums[l, j]
                if m == 1:
                    total[:] = x[a + j]
                total += x[b]
                m += 1
                self.mass[l, j] = m
                x[a + j] = np.sign(total) * ((np.abs(total) + m // 2) // m)
                self.bias[l, a + j] = min(4, m.bit_length() - 1) * 45426
            x[b:-1] = x[b + 1:]
            # Rebuild all live slots including the fixed prefix independently.
            pos = np.arange(d.tmax - 1)
            if len(pos):
                read = x[:-1].astype(np.int64)
                if record is not None:
                    read[b - record.shape[1]:b] = record[l]
                k, v = np.split(read, 2, axis=1)
                k = d.rope_rows(k, pos, l=l)
                for z, levels, scales in ((k, d.KT, d.KS), (v, d.VT, d.VS)):
                    q = H.kv_quant(z, cfg).reshape(len(pos), 1, cfg.H, cfg.DH)
                    levels[l, :-1], scales[l, :-1] = d.scale_levels(q)
        d.pos -= 1

    def step(self, token, record=None):
        d = self.decoder
        if not 0 <= token < d.cfg.V:
            raise ValueError("invalid token id")
        if record is not None:
            if (d.pos != d.tmax or record.ndim != 3 or record.shape[0] != d.cfg.NL
                    or not 0 < record.shape[1] <= self.wells or record.shape[2] != 2 * d.cfg.D):
                raise ValueError("invalid field recall")
        if d.pos == d.tmax:
            self.compact(record)
        bias = self.bias
        if record is not None:
            self.bias = bias.copy()
            b = self.anchor + self.wells
            self.bias[:, b - record.shape[1]:b] = 0
        try:
            return d.step([token])
        finally:
            self.bias = bias
