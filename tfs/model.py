"""The merged model (tfs/merge.py's checkpoint): the integer hybrid's decoder (tern/intref_hybrid_decode.py) and the
filesystem net's (tfs/net.py) side by side, one token per step, the logits summed at the head (docs/tfs.md).

    m = FSModel(step)
    d = m.decoder(mount=None)           # mount: a disk image (tfs/disk.py), its stubs fed first
    logits = d.step(tok)                # Q16 (V,), V = V0 + 139
    d.last                              # (base logits, fire, output code) of that step
"""

from pathlib import Path

import numpy as np

from tern import intref as R
from tern import intref_hybrid_decode as HD

from . import disk as DK
from . import net as N

I64 = np.int64


class FSModel:
    def __init__(self, step, net=None):
        self.step_dir = str(step)
        self.cfg, self.par = HD.load_params(self.step_dir)
        self.net = net or N.Net(Path(step) / "tfs")
        self.lay = self.net.lay
        assert self.cfg.V == self.lay.V, f"model V {self.cfg.V}, net V {self.lay.V}: not a merged checkpoint"
        self.qlevels = HD.qlevels_of(self.step_dir)
        self.window = HD.window_of(self.step_dir)

    def decoder(self, mount=None, tmax=None):
        return FSDecoder(self, mount, tmax)


class FSDecoder:
    def __init__(self, model, mount=None, tmax=None):
        self.m, self.net = model, model.net
        self.base = HD.Decoder(model.cfg, model.par, qlevels=model.qlevels, window=model.window, tmax=tmax)
        self.fs = self.net.decoder()
        self.mount = DK.Mount(mount, self.net) if mount is not None and not isinstance(mount, DK.Mount) else mount
        self.last = None
        self.paged = []                            # (position, file) of every page-in

    @property
    def pos(self):
        return self.base.pos

    def step(self, tok):
        base = self.base.step([int(tok)])[0]
        code, fire, notfire = self.fs.step(int(tok))
        if self.mount is not None:
            k = self.mount.after(self.fs, code, fire)
            if k is not None:
                self.paged.append((self.fs.pos - 1, k))
        self.last = (base, fire, code)
        return R.sat(base + self.net.bump(code, notfire), 32)

    def feed(self, toks):
        lg = None
        for t in toks:
            lg = self.step(t)
        return lg

    def files(self):
        """The filesystem as the net's state holds it: [(path ids, text ids)] of the live files."""
        return DK.files_of(self.net, self.fs, self.mount)

    def entries(self):
        """The live files with their indices: [(k, path ids, text ids)]."""
        return DK.entries_of(self.net, self.fs, self.mount)
