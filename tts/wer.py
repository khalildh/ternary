"""Intelligibility of synthesized speech: Whisper small.en transcripts of a directory of u{k}.wav against the
reference sentences, as PiVo's evaluation (its README: Whisper small.en word error rate). Python because Whisper is
(faster-whisper, CTranslate2; no torch). docs/tts.md.

    uv run --no-project --with faster-whisper python tts/wer.py WAVDIR TEXTS.txt [--limit N] [--show 5]

TEXTS.txt has one reference sentence per line; line k is u{k}.wav's (for a distilled corpus with both voices, the
utterances alternate voices: --stride 2 maps u{k} to line k // 2).
"""
import argparse
import re
import sys
import wave
from pathlib import Path

import numpy as np

ONES = "zero one two three four five six seven eight nine".split()


def words(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"\d", lambda m: " " + ONES[int(m[0])] + " ", s)
    return re.findall(r"[a-z]+(?:'[a-z]+)*", s)


def edits(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (x != y))
    return d[len(b)]


def read(path):
    with wave.open(str(path)) as w:
        return np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(np.float32) / 32768


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("wavs")
    p.add_argument("texts")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--show", type=int, default=5)
    p.add_argument("--model", default="small.en")
    a = p.parse_args(argv)
    from faster_whisper import WhisperModel
    m = WhisperModel(a.model, device="cpu", compute_type="int8")
    refs = Path(a.texts).read_text().splitlines()
    files = sorted(Path(a.wavs).glob("u*.wav"), key=lambda f: int(f.stem[1:]))
    if a.limit:
        files = files[:a.limit]
    err = n = 0
    shown = 0
    for f in files:
        ref = words(refs[int(f.stem[1:]) // a.stride])
        segs, _ = m.transcribe(read(f), beam_size=5, language="en")
        hyp = words(" ".join(s.text for s in segs))
        e = edits(ref, hyp)
        err += e
        n += len(ref)
        if e and shown < a.show:
            print(f"{f.name}: {' '.join(ref)!r} -> {' '.join(hyp)!r}")
            shown += 1
    print(f"WER {100 * err / max(n, 1):.2f}% ({err} errors / {n} words, {len(files)} utterances)")


if __name__ == "__main__":
    sys.exit(main())
