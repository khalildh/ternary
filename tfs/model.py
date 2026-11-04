"""The merged model (tfs/merge.py's checkpoint): the integer hybrid's decoder (tern/intref_hybrid_decode.py) and the
compiled tools' nets (the filesystem, tfs/net.py; the calculator and other toolnet.tern tools, tfs/circuit.py) side by
side, one token per step, the logits summed at the head through the tools' arbiter and readout (tfs/tools.py,
docs/tfs.md, docs/tfs_tools.md).

    m = FSModel(step)                   # = ToolModel
    d = m.decoder(mount=None)           # mount: a disk image (tfs/disk.py), its stubs fed first
    d = m.decoder(mount=img, io=IO(DiskRead(img)))   # in-forward I/O ops instead of paging (tfs/io_ops.py,
                                        # docs/tfs_io_ops.md); io=None (the default): token-level I/O
    logits = d.step(tok)                # Q16 (V,)
    d.last                              # (base logits, fire, output code) of that step: the filesystem's
    d.outs                              # {kind: (code, fire)} of every tool at that step
    d.masks                             # {kind: (deny, active)} of every masking tool at that step (docs/tfs_json.md)
"""

import numpy as np

from tern import intref_hybrid_decode as HD

from . import disk as DK
from . import tools as TL

I64 = np.int64


class ToolModel:
    def __init__(self, step, net=None):
        self.step_dir = str(step)
        self.cfg, self.par = HD.load_params(self.step_dir)
        self.tools = TL.Toolset.load(step)
        fs = self.tools.get("fs")
        if net is not None:
            fs.net = net
        self.net = fs.net if fs else None           # the filesystem's (None: a model without it)
        self.lay = fs.lay if fs else None
        assert self.cfg.V == self.tools.V, f"model V {self.cfg.V}, tools V {self.tools.V}: not a merged checkpoint"
        self.qlevels = HD.qlevels_of(self.step_dir)
        self.window = HD.window_of(self.step_dir)

    def decoder(self, mount=None, tmax=None, io=None):
        return FSDecoder(self, mount, tmax, io)


FSModel = ToolModel


class FSDecoder:
    def __init__(self, model, mount=None, tmax=None, io=None):
        self.m, self.net = model, model.net
        self.base = HD.Decoder(model.cfg, model.par, qlevels=model.qlevels, window=model.window, tmax=tmax)
        self.decs = [t.net.decoder() for t in model.tools.tools]
        self.fs = next((d for d, t in zip(self.decs, model.tools.tools) if t.kind == "fs"), None)
        if mount is not None and not isinstance(mount, DK.Mount):
            mount = DK.Mount(mount, self.net)
        self.mount = mount
        self.last = None
        self.outs = {}
        self.masks = {}
        self.paged = []                            # (position, file) of every page-in
        self.fetch = None                          # the fetch tool's runtime (tfs/fetch_rt.py Pager), if enabled
        self.fetched = []                          # every fetch it made: {pos, url, status, tokens, sha256, ...}
        self.ask = None                            # the self-call tool's runtime (tfs/ask_rt.py Pager), if any
        self.asked = []                            # every call it answered: {pos, depth, prompt, answer, tokens, ...}
        self.msg = None                            # the messaging runtime (tfs/msg_rt.py Pager), if any
        self.msgs = []                             # every message it delivered: {pos, to, kind, page, sha256, ...}
        self.io, self.ports = io, {}               # in-forward I/O (tfs/io_ops.py): its capabilities / log, ports
        if io is not None:
            from . import io_ops
            self.ports = io_ops.attach(self, io)

    @property
    def pos(self):
        return self.base.pos

    def dec(self, kind):
        return next((d for d, t in zip(self.decs, self.m.tools.tools) if t.kind == kind), None)

    def step(self, tok):
        base = self.base.step([int(tok)])[0]
        outs = []
        for d in self.decs:
            code, fire, _ = d.step(int(tok))
            if d is self.fs and self.mount is not None and "fs" not in self.ports:
                k = self.mount.after(self.fs, code, fire)
                if k is not None:
                    self.paged.append((self.fs.pos - 1, k))
            outs.append((code, fire))
        if self.fetch is not None:                 # an allowed fetch call: the page fetched and paged in
            self.fetch.after(self, outs)
        if self.ask is not None:                   # a valid self-call: the model run on its prompt, the answer paged in
            self.ask.after(self, outs)
        if self.msg is not None:                   # an allowed message: delivered, the reply paged in
            self.msg.after(self, outs)
        ts = self.m.tools
        self.outs = {t.kind: o for t, o in zip(ts.tools, outs)}
        masks = ts.masks_of([d.cols[-1] for d in self.decs]) if ts.Mk else None
        self.masks = {t.kind: mk for t, mk in zip(ts.tools, masks or []) if mk is not None}
        fs = self.outs.get("fs")
        self.last = (base, fs[1], fs[0]) if fs else (base, sum(f for _, f in outs), None)
        return ts.logits(base, outs, masks)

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
