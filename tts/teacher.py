"""PiVo-1.4M as a teacher: phone ids -> durations and vocoder features, and features -> audio.

Python because it runs PiVo's ONNX graphs (onnxruntime); everything we train and run ourselves is tern
(examples/tts_*.tern, docs/tts.md). This is our own driver for the four graphs of
https://huggingface.co/empero-ai/PiVo-1.4M (Apache-2.0; the FARGAN-derived vocoder is BSD, Xiph/Opus), following
the release's reference runtime (pivo/runtime.py): durations from the encoder's log-durations, the within-phone
phase features, the decoder in 16-frame chunks with its attention cache, and the vocoder four 40-sample subframes
per 10 ms frame with a one-frame lookahead. We never import the release's Python package.

    uv run python -m tts.fetch                                        # data/pivo (the ONNX graphs, cmudict)
    uv run --with onnxruntime python -m tts.teacher distill IDS OUT [--voices 0,1] [--limit N]
    uv run --with onnxruntime python -m tts.teacher vocode FEATS.npy OUT.wav [--q 8]     # or DIR OUTDIR
    uv run --with onnxruntime python -m tts.teacher say "ID ID ..." OUT.wav [--voice 0]

Formats (docs/tts.md): an ids file has one utterance per line, its PiVo symbol ids separated by spaces (<bos> ...
<eos>), as examples/tts_frontend.tern writes them. Features are the 20 vocoder features per 10 ms frame
(18 cepstral coefficients, pitch, pitch correlation); stored as int16 in Q8 (value * 256, rounded).
"""
import argparse
import json
import math
import sys
import time
import wave
from pathlib import Path

import numpy as np

from ternary.paths import DATA

MODEL = DATA / "pivo"
SPECIAL = 10          # ids below this are <pad> <bos> <eos> <space> and punctuation
Q = 8                 # feature fixed point: int16 value / 2^Q
CACHE = ["key0", "value0", "key1", "value1"]
STATE = [("memory", 256), ("gru1", 160), ("gru2", 128), ("gru3", 128), ("frame_state", 164)]


class Teacher:
    def __init__(self, model=MODEL, threads=1):
        import onnxruntime as ort
        d = Path(model) / "onnx"
        self.meta = json.loads((d / "metadata.json").read_text())
        if self.meta["format"] != "pivo-onnx-v1":
            raise ValueError("unsupported PiVo export")
        self.cfg = self.meta["config"]
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = threads
        opt.inter_op_num_threads = 1
        self.s = {n: ort.InferenceSession(str(d / f"{n}.onnx"), sess_options=opt, providers=["CPUExecutionProvider"])
                  for n in ("encoder", "decoder", "conditioning", "vocoder_step")}

    def encode(self, ids, voice):
        """(encoded (T, 96), log_durations (T,), durations (T,) int64)"""
        tok = np.asarray(ids, dtype=np.int64)[None]
        enc, logd = self.s["encoder"].run(None, {"tokens": tok, "voice": np.array([voice], np.int64),
                                                 "lengths": np.array([tok.shape[1]], np.int64)})
        return enc[0], logd[0], self.durations(logd[0], tok[0])

    def durations(self, logd, tok, speed=1.0):
        mx = self.cfg["max_token_frames"]
        d = np.rint(np.expm1(np.clip(logd, 0, math.log1p(mx))) / speed).clip(0, mx).astype(np.int64)
        d = np.maximum(d, (tok >= SPECIAL).astype(np.int64))
        d[tok <= 2] = 0
        return d

    def decode(self, enc, dur, chunk=16):
        """features (frames, 20) float32 for the encoder states repeated by the durations"""
        x = np.repeat(enc, dur, axis=0)
        x = np.concatenate((x, phase(dur, self.cfg["max_token_frames"])), axis=-1)[None].astype(np.float32)
        kv = self.cfg["kv_heads"]
        hd = self.cfg["width"] // self.cfg["heads"]
        cache = {n: np.zeros((1, kv, 0, hd), np.float32) for n in CACHE}
        out = []
        for p in range(0, x.shape[1], chunk):
            r = self.s["decoder"].run(None, {"expanded": x[:, p:p + chunk], "position": np.array(p, np.int64), **cache})
            cache = dict(zip(CACHE, r[1:]))
            out.append(r[0][0])
        return np.concatenate(out) if out else np.zeros((0, 20), np.float32)

    def vocode(self, feats):
        """float32 PCM at 16 kHz for (frames, 20) features"""
        feats = np.asarray(feats, np.float32)
        state = {n: np.zeros((1, w), np.float32) for n, w in STATE}
        pcm = []
        em = 0.0
        for i in range(len(feats)):
            ctx = np.stack((feats[max(i - 1, 0)], feats[i], feats[min(i + 1, len(feats) - 1)]))[None]
            per = periods(ctx)
            cond = self.s["conditioning"].run(None, {"features": ctx, "periods": per})[0]
            frame = []
            for k in range(4):
                r = self.s["vocoder_step"].run(None, {"conditioning": cond[:, 0, 80 * k:80 * (k + 1)],
                                                      "period": per[:, 1], **state})
                state = dict(zip([n for n, _ in STATE], r[1:]))
                frame.append(r[0][0])
            f, em = deemphasis(np.concatenate(frame), em)
            pcm.append(f)
        return np.concatenate(pcm) if pcm else np.zeros(0, np.float32)


def phase(dur, mx):
    """the within-phone timing features (frames, 4): 2f - 1, sin(pi f), cos(pi f), log1p(n) / log1p(mx)"""
    n = np.repeat(dur, dur).astype(np.float32)
    start = np.repeat(np.cumsum(dur) - dur, dur)
    f = (np.arange(len(n), dtype=np.float32) - start.astype(np.float32) + 0.5) / np.maximum(n, 1)
    return np.stack((2 * f - 1, np.sin(math.pi * f), np.cos(math.pi * f), np.log1p(n) / math.log1p(mx)), -1)


def periods(f):
    """pitch period in samples from feature 18 (log2(256 / period) - 1.5)"""
    return np.rint(256 / np.power(2.0, np.clip(f[..., 18], -10, 10) + 1.5)).clip(32, 255).astype(np.int64)


def deemphasis(x, state, c=0.85):
    out = np.empty_like(x)
    for i, v in enumerate(x):
        state = float(v) + c * state
        out[i] = state
    return out, state


def write_wav(path, audio, rate=16000):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((np.clip(audio, -1, 1) * 32767).round().astype("<i2").tobytes())


def read_wav(path):
    with wave.open(str(path), "rb") as w:
        return np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768


def to_q(f):
    return np.clip(np.rint(np.asarray(f) * (1 << Q)), -32768, 32767).astype(np.int16)


def from_q(f, q=Q):
    return np.asarray(f, np.float32) / (1 << q)


def read_ids(path, limit=0):
    rows = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            rows.append([int(t) for t in line.split()])
            if limit and len(rows) >= limit:
                break
    return rows


def distill(ids_path, out, voices=(0, 1), limit=0, threads=1):
    """For every utterance and voice: tok (T, int64: ids), voi (1 per utterance), dur (T, int64: teacher frames),
    logd (T, int16 Q8: the encoder's log1p durations, the duration model's target), feat (frames x 20, int16 Q8),
    plus offsets utok (U + 1) and ufr (U + 1) into tok/dur and feat rows. Written as .npy into OUT."""
    t = Teacher(threads=threads)
    rows = read_ids(ids_path, limit)
    tok, voi, dur, logd, feat, utok, ufr = [], [], [], [], [], [0], [0]
    t0 = time.time()
    nf = 0
    for i, ids in enumerate(rows):
        for v in voices:
            enc, ld, d = t.encode(ids, v)
            if d.sum() == 0 or d.sum() > t.cfg["max_utterance_frames"]:
                continue
            f = t.decode(enc, d)
            tok.append(np.asarray(ids, np.int64))
            voi.append(v)
            dur.append(d)
            logd.append(to_q(ld))
            feat.append(to_q(f))
            utok.append(utok[-1] + len(ids))
            ufr.append(ufr[-1] + len(f))
            nf += len(f)
        if (i + 1) % 200 == 0:
            print(f"{i + 1}/{len(rows)} utterances, {nf} frames, {time.time() - t0:.0f} s", flush=True)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "tok.npy", np.concatenate(tok))
    np.save(out / "voi.npy", np.asarray(voi, np.int64))
    np.save(out / "dur.npy", np.concatenate(dur))
    np.save(out / "logd.npy", np.concatenate(logd))
    np.save(out / "feat.npy", np.concatenate(feat))
    np.save(out / "utok.npy", np.asarray(utok, np.int64))
    np.save(out / "ufr.npy", np.asarray(ufr, np.int64))
    print(f"{len(voi)} utterances, {nf} frames ({nf / 100 / 3600:.2f} h) -> {out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="tts.teacher")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("distill")
    d.add_argument("ids")
    d.add_argument("out")
    d.add_argument("--voices", default="0,1")
    d.add_argument("--limit", type=int, default=0)
    d.add_argument("--threads", type=int, default=1)
    v = sub.add_parser("vocode")
    v.add_argument("feats", help=".npy (frames, 20) int16 in Q --q, or float; or a directory of them (-> .wav beside)")
    v.add_argument("out")
    v.add_argument("--q", type=int, default=Q)
    s = sub.add_parser("say")
    s.add_argument("ids")
    s.add_argument("out")
    s.add_argument("--voice", type=int, default=0)
    a = p.parse_args(argv)
    if a.cmd == "distill":
        distill(a.ids, a.out, tuple(int(x) for x in a.voices.split(",")), a.limit, a.threads)
    elif a.cmd == "vocode":
        t = Teacher()
        src = Path(a.feats)
        pairs = [(src, Path(a.out))]
        if src.is_dir():
            pairs = [(f, Path(a.out) / (f.stem + ".wav")) for f in sorted(src.glob("*.npy"))]
        for f_in, f_out in pairs:
            f = np.load(f_in)
            if f.dtype.kind in "iu":
                f = from_q(f, a.q)
            write_wav(f_out, t.vocode(f.reshape(-1, 20)))
        print(f"{len(pairs)} file(s) vocoded")
    else:
        t = Teacher()
        ids = [int(x) for x in a.ids.split()]
        enc, _, d = t.encode(ids, a.voice)
        write_wav(a.out, t.vocode(t.decode(enc, d)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
