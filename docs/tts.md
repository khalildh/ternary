# A ternary voice

Text-to-speech in which the acoustic model, the part that turns phones into sound features, has **ternary weights
and integer arithmetic only**. It is trained with the latent-free trit update (docs/integer_update.md) by distillation
from [PiVo-1.4M](https://huggingface.co/empero-ai/PiVo-1.4M), a 1.4M-parameter English TTS model (Empero
Research, Apache-2.0; its vocoder is FARGAN-derived, BSD). PiVo is the teacher, and its vocoder still makes the audio.

| stage | what | where |
|---|---|---|
| text → phones | normalization (numbers, money, ordinals, abbreviations, initialisms), the CMU dictionary | tern: `examples/tts_text.tern`, CLI `examples/tts_frontend.tern` |
| phones → durations | **ternary duration net** | tern: `examples/tts_model.tern`, `tts_data.tern`, `tts_train.tern`, `tts_say.tern` |
| phones + durations → 20 vocoder features per 10 ms | **ternary frame net** | the same |
| features → 16 kHz audio | PiVo's FARGAN vocoder (float, ONNX) | Python: `tts/teacher.py vocode` |
| teacher (distillation targets) | PiVo's encoder and decoder (float, ONNX) | Python: `tts/teacher.py distill` |
| intelligibility | Whisper small.en word error rate, as PiVo's own evaluation | Python: `tts/wer.py` (faster-whisper) |

Python only where tern can't do the job: the ONNX graphs (onnxruntime), Whisper, and the Hugging Face download.
`tts/teacher.py` is our own driver for PiVo's four graphs. It follows the release's reference runtime and
reproduces the release's `samples/pi.wav` to within int16 rounding (max |difference| 3.5e-5). The release's Python
package is never imported or run.

## Pipeline

```sh
uv run python -m tts.fetch                                     # data/pivo: ONNX graphs, metadata, cmudict (hash-checked)
curl -L -o data/tts/TinyStories-valid.txt \
    https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStories-valid.txt
# sentences -> phone ids (the first 24,000 distinct sentences that phonemize, at most 160 ids): 3 s
uv run python -m tern.compiler examples/tts_frontend.tern --run -- in=data/tts/TinyStories-valid.txt split=1 \
    limit=24000 max=160 out=data/tts/ids.txt text_out=data/tts/sentences.txt
head -n 23700 data/tts/ids.txt > data/tts/train.ids; tail -n 300 data/tts/ids.txt > data/tts/test.ids
tail -n 300 data/tts/sentences.txt > data/tts/test.txt
# the teacher, both voices (Pi = 0, Vo = 1): 47,400 utterances, 12.9M frames (35.8 h) in ~4 min on 1 core
uv run --with onnxruntime python -m tts.teacher distill data/tts/train.ids data/tts/train
uv run --with onnxruntime python -m tts.teacher distill data/tts/test.ids data/tts/test
# the student (compiled tern; x86-64 Linux here: 4 cores)
uv run python -m tern.compiler examples/tts_train.tern --run -- model=frame out=runs/tts/frame      # the defaults: H=512, 24k steps, eta 8000, frac=5, wd=70
uv run python -m tern.compiler examples/tts_train.tern --run -- model=dur steps=10000 H=256 wd=20 out=runs/tts/dur
# speak: text -> ids -> features (tern) -> audio (the vocoder)
uv run python -m tern.compiler examples/tts_frontend.tern --run -- in=lines.txt out=lines.ids
uv run python -m tern.compiler examples/tts_say.tern --run -- ids=lines.ids voice=0 out=runs/tts/say
uv run --with onnxruntime python -m tts.teacher vocode runs/tts/say runs/tts/say      # u0.wav, u1.wav, ...
uv run --no-project --with faster-whisper python tts/wer.py runs/tts/say lines.txt
```

`tts_say corpus=data/tts/test limit=40` instead of `ids=` gives the frame net's features on the teacher's own timing,
which is what the feature errors below and the "teacher timing" WER measure.

## Formats

- **ids**: one utterance per line, PiVo's symbol ids separated by spaces: `<bos>`, then each word's phones with
  `<space>` between words, punctuation `. , ? ! ; :` as its own symbol, `<eos>`. 80 symbols: 10 special, 24
  consonants, 15 vowels × 3 stresses.
- **corpus** (a directory, `tts.teacher distill`): `tok` / `dur` / `logd` per token (ids, the teacher's frames,
  its log1p duration in Q8), `voi` per utterance, `feat` (frames × 20, int16, Q8), `utok` / `ufr` (the utterances'
  offsets into tokens / frames).
- **features**: PiVo's 20 per 10 ms frame (Opus FARGAN's): 18 cepstral coefficients, pitch (feature 18 is
  log2(256 / period) − 1.5, so its units are octaves), pitch correlation. Q8: value × 256 as int16.

## The front end

A port of PiVo's `pivo/text.py` rules. Curly quotes and dashes are mapped to ASCII. Numbers become words: cardinals,
decimals ("two point five"), negatives ("minus"), and thousands grouping (1,000). Money in `$`, `£` and `€` becomes
dollars and cents, pounds and pence, euros. Ordinals (21st), the abbreviations Mr. Mrs. Dr. Prof. St. vs. etc., and
all-caps words of 2–5 letters are spelled out ("CPU" is three letters, "NASA" is a word). `%`, `&` and `+` become
words, and a word gets its first CMU pronunciation. As in PiVo, a slash between digits, a non-ASCII letter or (with
`strict=1`) an out-of-vocabulary word is an error. `strict=0` spells unknown words letter by letter. Not ported: ISO
dates (2026-11-02 is read as numbers). The dictionary loads in about 1 s compiled (135k entries), and TinyStories
phonemizes at about 100k sentences/s. tests/test_tts.py checks the rules on a small dictionary, in both
implementations.

## The student

Classic DNN parametric synthesis (Zen, Senior & Schuster, ICASSP 2013): a feed-forward net per frame, conditioned
on the phones around it and the frame's position in its phone, with a separate net for durations. PiVo instead uses
attention, dilated convolutions and a causal decoder. Here every weight is a trit.

Both nets have one shape (`examples/tts_model.tern`):

- **First layer as lookups.** Each input is a *slot*: the 7 symbols at token offsets −3..3, the voice, and buckets
  (phase in the phone, phone length, utterance progress). Each slot selects one row of a trit table T, and the
  first layer is `take_wsum(T, idx, 64) + F @ Wd^T`. F holds 8 dense int8 features: PiVo's four timing signals
  (2·phase − 1, sin πφ, cos πφ, log1p(n)/log1p(200)), sin 2πφ, cos 2πφ, progress, and a constant. The sin/cos/log
  tables are made once, with floats, as inputs. Training and inference are integer.
- **Hidden layers.** `a = clamp(floor(p · 48 / rms(p)), 0, 127)` per row, an int8 ReLU of the RMS-normalized
  pre-activation, then `a @ W^T` with W a trit matrix. There are L = 3 layers in all (the table layer and two H × H).
- **Output.** `o = a @ Wo^T` (Wo trit), mapped to the target's units by a per-output running least-squares fit
  `pred = my + g (o − mo) / 2^16` (integers: EMA means, covariance and variance with weight 2⁻⁶, gain g in Q16).
- **Loss and gradient.** The normalized MSE: each output's squared error is divided by that output's variance, so the
  18 cepstra, pitch and pitch correlation count equally. The output gradient is `e · g / var`. The backward pass is
  straight-through the clamps (the per-row 1/rms is left out, as in evo_boost_deep's baseline), every gradient is cut
  to its top 24–30 bits, and the weight gradients are `transpose(dp) @ a` (the table's by `scatter_wadd`).
- **Update.** `U.update` on every trit tensor (examples/trit_update.tern). `frac=5`, the finer accumulator (5
  fractional bits, docs/research_q1_fine_accumulator.md), is the single biggest setting (below).
- **Synthesis.** `tts_say` runs the duration net and then the frame net. Durations follow PiVo's rule:
  round(expm1(log1p frames)), clipped to 0..200, at least 1 for a phone, 0 for `<bos>` / `<eos>`; expm1 is an
  integer table. The features are smoothed over time by [1, 2, 1]/4 in integers (`smooth=0` turns it off: it took
  the 3k-step H=256 net from 0.377 to 0.362, but the final H=512 net only from 0.1145 to 0.1141), then vocoded by
  PiVo's vocoder.

Interpreted and compiled runs give identical losses, weights and features (tests/test_tts.py, on a synthetic corpus).

## Results

Data: 23,700 TinyStories sentences in both voices for training, 300 held-out sentences (600 utterances, 128,774
frames) for testing. Batch 512 frames (or tokens), linear warmdown to eta/10 over the last 20 %.

**Feature error** on the test set, teacher timing. nmse is the mean over outputs of MSE / variance, so 1 is the
mean predictor. RMSEs are in feature units (cepstrum: per coefficient; pitch: octaves).

| frame net | steps | trits | nmse | cepstrum RMSE | pitch RMSE (semitones) |
|---|---|---|---|---|---|
| H=256, frac=0, eta 1000 / 3000 / 8000 / 20000 | 3k | 380k | 0.424 / 0.384 / **0.364** / 0.440 | 0.83–0.91 | 2.3–2.5 |
| H=256, frac=5, eta 3000 / 8000 / 20000 / 50000 | 3k | 380k | 0.264 / **0.218** / 0.235 / 0.99 (diverged) | 0.60 | 2.1 |
| H=512, frac=5, eta 8000 | 3k | 1.02M | **0.161** | 0.52 | 2.0 |
| H=256, frac=5, eta 8000, warmdown 20 % | 30k | 380k | 0.194 | 0.59 | 2.2 |
| **H=512, frac=5, eta 8000, warmdown 70 %** | 24k | 1.02M | **0.113** | **0.43** | **2.0** |

frac=0 at constant eta stalls (0.42 at 5k–10k steps of a 30k run). Its gains come only in the warmdown, which
reads as update noise: the accumulator's whole levels flip trits too coarsely. The finer accumulator removes most of
that. At frac=5 a constant eta of 8000 still plateaus: H=256 sits at 0.24 from 5k to 24k steps and gains only in its
20 % warmdown (0.194). A 70 % warmdown is better. The H=512 run went 0.171 (8k), 0.138 (16k), 0.113 (24k), with a
training loss of 0.118 at the end, so there is little overfitting. Wider is clearly better: 0.161 vs 0.218 at 3k
steps, 0.113 vs 0.194 at the end.

**Duration net** (H=256, 375k trits; test tokens): frac=0, 10k steps: nmse 0.068, log-duration RMSE 0.24, mean
|frames error| 1.17 per token. frac=5, 3k steps: 0.049, 0.20, 0.87. frac=5, 10k steps: **0.046, 0.20, 0.86** (8.6 ms
per phone).

**Intelligibility** (Whisper small.en WER; the first 20 test sentences, both voices on teacher timing = 40
utterances, 286 words; end to end = the student's durations too, voice Pi, 20 utterances, 143 words):

| speech | WER |
|---|---|
| PiVo (teacher features, teacher timing) | 2.8 % (8 errors, 6 of them "Sara" → "Sarah") |
| student H=256 frac=0 3k steps, teacher timing | 15.7 % |
| student H=256 frac=5 3k steps, teacher timing | 7.7 % |
| student H=256 frac=5 3k steps, end to end (student durations) | 8.4 % |
| student H=256 frac=5 30k steps, teacher timing / end to end (Pi) | 5.9 % / 4.2 % |
| **student H=512 frac=5 24k steps, teacher timing** | **4.5 %** (13 errors) |
| **student H=512, end to end, Pi / Vo** | **2.1 % / 4.2 %** (9 errors in 286 words: 3.1 %) |

PiVo's own report is 0.5–0.9 % WER on its held-out set. On these TinyStories sentences its "errors" are mostly the
spelling of names.

On four demo lines with numbers, money and punctuation (runs/tts/demo, not from TinyStories), Whisper's transcripts
of the student were word-for-word correct for Pi and had one error for Vo ("a" heard as "the").

**Training cost** (x86-64 Linux, 4 cores, compiled tern; timings noisy, runs shared the cores): H=256 15–30 ms per
step of 512 frames, H=512 40–70 ms. The final frame net took 16 min, the duration net 7 min.

**Size.** The student's acoustic stage is ~1.4M trits (frame net H=512 1.02M + duration net 375k), ~0.27 MB at 1.6
bits per trit. PiVo's acoustic model is 585k float32 parameters (2.3 MB). Of T's 946 rows, about 600 are ever used
(80 symbols × 7 slots plus the buckets). The vocoder (817k float parameters) is still PiVo's.

## What is next

- **A ternary vocoder.** FARGAN is a small recurrent net (GRUs, a pitch-period lookup) run at 4 × 40 samples per
  frame. Distil it the same way, from features to excitation. The risk is audio quality: sample-level generation is
  more sensitive to precision than features.
- **Context.** The frame net sees ±3 phones and no previous output. A causal conv or the hybrid's attention over the
  phone sequence (as PiVo's encoder) should take the pitch error, the largest one left, below 2 semitones.
- **The chat harness.** chat/ streams the hybrid's text, so the voice can read replies as they arrive
  (`iter_audio`-style, 10 ms frames).
- **More data, a held-out source.** Training and test sentences both come from TinyStories, and the teacher is the
  one voice. A different source (web text, `ternary/corpus.py`) would test generalization; the front end rejects
  about 2 % of TinyStories sentences for out-of-vocabulary words.
