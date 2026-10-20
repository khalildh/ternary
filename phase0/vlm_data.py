"""Image post-training data for the integer hybrid (a vision-language model, LLaVA-style; docs/vlm.md): COCO images
encoded once by a frozen SigLIP 2 vision tower, their patch features pooled to 64 rows per image and cached, and data
dirs for examples/hybrid_int_train.tern with an image placeholder token whose rows the trainer replaces by projected
features.

Stages (each reuses the previous ones' output under --root, default data/vlm; run them in order, or `all`):

  fetch     COCO 2017 caption annotations (annotations_trainval2017.zip, the two captions_*.json kept),
            LLaVA-Instruct-150K (llava_instruct_150k.json), and a seeded subset of the images: --images COCO
            train2017 images that LLaVA-Instruct uses (default 60000; all of them: 81479) and --val-images of val2017
            (default 1000), into ROOT/images/{train2017,val2017}/ (resumable: present files are skipped)
  encoder   the vision tower's weights (google/siglip2-base-patch16-256, Apache-2.0) into ROOT/encoder/
  feats     the images through the vision tower (phase0/siglip_mlx.py, MLX on the GPU, --batch images at a time),
            256 patch rows of 768 per image, average-pooled 2 x 2 to 8 x 8 = 64 rows, float16, in resumable shards
            ROOT/feats/f16_NNNNN.npy (n, 64, 768) + names_NNNNN.txt; then the trainer's int8 store (below)
  build     the trainer's data dirs ROOT/stage1 (captions) and ROOT/stage2 (instructions), below
  replay    (not in `all`) ROOT/stage2-mix: stage 2's documents + text replay against forgetting: --replay-chat
            tokens of whole documents of --replay-sft (data/sft-mix: chat + pretraining, their masks) and
            --replay-pretrain tokens of fresh pretraining documents of --replay-bin (data/mix/train.bin, all
            trained), shuffled together; valid, tokenizer and feature links as stage 2's (docs/modelbench.md: 10M +
            10M keeps the text skills that stage 2 alone loses)
  caption   (not in `all`) greedy replies of a checkpoint with a projector (--ckpt RUN/step_NNNNN) to the first --n
            valid images of --stage-dir, computed by the spec tern/intref_hybrid.py (numpy: slow; --noimg: blind)

The trainer's feature store (ROOT/feats/): rows.i8 (R x 768 int8: each row's features divided by its RMS, then absmax
int8, real = q a / 2^24), rows.unit (R int32: the row's unit a, Q24), rows.npy = [R, 768] (int64), images.txt (the
image of rows 64 i .. 64 i + 63: line i). A data dir (stage1, stage2) holds, besides train.bin / valid.bin (uint16
tokens) and train.mask.bin / valid.mask.bin (1 = a trained target, as phase0/sft_data.py):

    train.img.bin, valid.img.bin   int32 per token: the feature row that replaces the token's embedding input (its
                                   <|image|> placeholder, id 7 = <|reserved_0|>), -1 for every other token
    feats.i8, feats.unit, feats.npy  symlinks to the store's rows.i8, rows.unit, rows.npy
    tokenizer.json, meta.json

Documents (each ending with <|endoftext|>; shuffled and concatenated, so the trainer draws windows as in pretraining):

    stage 1   <|user|><|image|> x 64 + one of a few short caption requests<|end|><|assistant|>CAPTION<|end|>
              <|endoftext|>
              (every COCO caption of the train images: 5 per image); mask 1 on the caption through its <|end|>;
              valid: the val2017 images' captions
    stage 2   LLaVA-Instruct-150K's conversations of the train images in the chat template, the 64 placeholders where
              the human turn has <image>; mask 1 on the assistant turns (phase0/sft_data.py chat_mask); --text-frac of
              text-only conversations (data/mix/text/chat.train.txt) against forgetting; valid: the conversations of
              --heldout train images that neither stage trains on

    uv run python -m phase0.vlm_data all                     # fetch, encoder, feats, build (60k images)
    uv run python -m phase0.vlm_data fetch --images 81479    # every LLaVA-Instruct image (then feats, build again)

Licenses: COCO annotations CC BY 4.0, the images Flickr's under their own licenses (COCO terms of use; the license id
of every image is in the annotations, --licenses keeps only some, e.g. 4,5,7,8 for the commercial-use ones);
LLaVA-Instruct-150K CC BY 4.0 (generated with GPT-4: OpenAI's terms apply to the text); SigLIP 2 Apache-2.0.
"""

import argparse
import json
import os
import threading
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ternary.corpus import DATA_DIR

ROOT = DATA_DIR / "vlm"
COCO_ANN = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG = "http://images.cocodataset.org/{split}/{name}"
LLAVA = "https://huggingface.co/datasets/liuhaotian/LLaVA-Instruct-150K/resolve/main/llava_instruct_150k.json"
ENCODER = "google/siglip2-base-patch16-256"
ROWS = 64           # feature rows per image (16 x 16 patches pooled 2 x 2)
DIM = 768           # the vision tower's width
IMAGE_ID = 7        # <|reserved_0|> as <|image|>


def get(url, path, retries=4):
    """url into path (via path.part, renamed when complete)."""
    path = Path(path)
    tmp = path.with_name(path.name + ".part")
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.rename(path)
            return path
        except Exception:
            if k == retries - 1:
                raise
            time.sleep(2 * (k + 1))


# ---------------------------------------------------------------- fetch

def coco_captions(root, split):
    """{file name: (image id, license, [captions])} of a COCO 2017 split."""
    d = json.loads((Path(root) / "raw" / f"captions_{split}2017.json").read_text())
    out = {im["file_name"]: (im["id"], im["license"], []) for im in d["images"]}
    by_id = {v[0]: k for k, v in out.items()}
    for a in d["annotations"]:
        out[by_id[a["image_id"]]][2].append(a["caption"].strip())
    return out


def llava_images(root):
    return sorted({c["image"] for c in json.loads((Path(root) / "raw" / "llava_instruct_150k.json").read_text())
                   if "image" in c})


def pick_images(root, n_train, n_val, seed=0, licenses=None):
    """The seeded subsets: (train2017 names, val2017 names); train from LLaVA-Instruct's images (all COCO train2017)."""
    cap_t, cap_v = coco_captions(root, "train"), coco_captions(root, "val")
    keep = (lambda n, c: True) if not licenses else (lambda n, c: c[n][1] in licenses)
    names = [n for n in llava_images(root) if n in cap_t and keep(n, cap_t)]
    rng = np.random.default_rng(seed)
    train = sorted(rng.permutation(names)[:n_train].tolist())
    vnames = sorted(n for n in cap_v if keep(n, cap_v))
    val = sorted(np.random.default_rng(seed + 1).permutation(vnames)[:n_val].tolist())
    return train, val


def fetch(a):
    root = Path(a.root)
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if not (raw / "captions_val2017.json").exists():
        z = raw / "annotations_trainval2017.zip"
        if not z.exists():
            print(f"fetch: {COCO_ANN}", flush=True)
            get(COCO_ANN, z)
        with zipfile.ZipFile(z) as f:
            for s in ("train", "val"):
                (raw / f"captions_{s}2017.json").write_bytes(f.read(f"annotations/captions_{s}2017.json"))
        z.unlink()
    if not (raw / "llava_instruct_150k.json").exists():
        print(f"fetch: {LLAVA}", flush=True)
        get(LLAVA, raw / "llava_instruct_150k.json")
    train, val = pick_images(root, a.images, a.val_images, a.seed, licenses_of(a))
    (root / "images.json").write_text(json.dumps(dict(train=train, val=val, seed=a.seed, licenses=licenses_of(a))))
    todo = []
    for split, names in (("train2017", train), ("val2017", val)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        todo += [(split, n) for n in names if not (root / "images" / split / n).exists()]
    print(f"fetch: {len(train)} train + {len(val)} val images, {len(todo)} to download", flush=True)
    done, lock, t0 = [0], threading.Lock(), time.time()

    def one(job):
        split, n = job
        get(COCO_IMG.format(split=split, name=n), root / "images" / split / n)
        with lock:
            done[0] += 1
            if done[0] % 2000 == 0 or done[0] == len(todo):
                print(f"fetch: {done[0]} / {len(todo)} images, {done[0] / (time.time() - t0):.0f}/s", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))


def licenses_of(a):
    return sorted(int(x) for x in a.licenses.split(",")) if getattr(a, "licenses", "") else None


# ---------------------------------------------------------------- encoder, features

def encoder(a):
    from huggingface_hub import hf_hub_download
    out = Path(a.root) / "encoder"
    for f in ("config.json", "preprocessor_config.json", "model.safetensors"):
        hf_hub_download(ENCODER, f, local_dir=out)
    print(f"encoder: {ENCODER} in {out}")


def image_list(root):
    """Every image of the subset in the store's order (train2017 then val2017), as split/name."""
    j = json.loads((Path(root) / "images.json").read_text())
    return [f"train2017/{n}" for n in j["train"]] + [f"val2017/{n}" for n in j["val"]]


def int8_rows(f):
    """Feature rows (.., DIM) float -> (int8 rows, int32 Q24 units): each row divided by its RMS (so the projector sees
    rows of RMS 1), then absmax int8: q = round(127 g / max|g|), unit a = round(max|g| 2^24 / 127)
    (real = q a / 2^24)."""
    g = np.asarray(f, np.float64)
    g = g / np.sqrt(np.maximum((g * g).mean(axis=-1, keepdims=True), 1e-12))
    m = np.maximum(np.abs(g).max(axis=-1, keepdims=True), 1e-12)
    return np.round(g * (127.0 / m)).astype(np.int8), np.round(m[..., 0] * (2.0 ** 24 / 127)).astype(np.int32)


def feats(a):
    """The images through the vision tower in shards of --shard images (present shards are kept: resumable), then the
    trainer's int8 store."""
    import mlx.core as mx

    from . import siglip_mlx as S
    root = Path(a.root)
    out = root / "feats"
    out.mkdir(parents=True, exist_ok=True)
    names = image_list(root)
    m = S.load(root / "encoder")
    n_sh = (len(names) + a.shard - 1) // a.shard
    t0, done = time.time(), 0
    with ThreadPoolExecutor(8) as ex:
        for k in range(n_sh):
            path = out / f"f16_{k:05d}.npy"
            sub = names[k * a.shard:(k + 1) * a.shard]
            if path.exists() and (out / f"names_{k:05d}.txt").read_text().split() == sub:
                continue
            res = []
            for b in range(0, len(sub), a.batch):
                x = np.stack(list(ex.map(lambda n: S.pixels(root / "images" / n, m), sub[b:b + a.batch])))
                f = S.pool(m(mx.array(x)))
                res.append(np.array(f.astype(mx.float16)))
            np.save(out / f"f16_{k:05d}.tmp.npy", np.concatenate(res))
            (out / f"f16_{k:05d}.tmp.npy").rename(path)
            (out / f"names_{k:05d}.txt").write_text("\n".join(sub) + "\n")
            done += len(sub)
            el = time.time() - t0
            print(f"feats: shard {k + 1} / {n_sh}, {done / el:.1f} images/s, {el / 60:.1f} min", flush=True)
    store(root, n_sh)


def store(root, n_sh):
    """The f16 shards as the trainer's int8 store: rows.i8, rows.unit, rows.npy, images.txt."""
    out = Path(root) / "feats"
    names = []
    with open(out / "rows.i8.tmp", "wb") as fq, open(out / "rows.unit.tmp", "wb") as fu:
        for k in range(n_sh):
            f = np.load(out / f"f16_{k:05d}.npy")
            q, u = int8_rows(f.reshape(-1, f.shape[-1]))
            fq.write(q.tobytes())
            fu.write(u.astype("<i4").tobytes())
            names += (out / f"names_{k:05d}.txt").read_text().split()
    (out / "rows.i8.tmp").rename(out / "rows.i8")
    (out / "rows.unit.tmp").rename(out / "rows.unit")
    np.save(out / "rows.npy", np.array([len(names) * ROWS, DIM], np.int64))
    (out / "images.txt").write_text("\n".join(names) + "\n")
    print(f"feats: store of {len(names)} images = {len(names) * ROWS} rows in {out}")


# ---------------------------------------------------------------- build

CAPTION_PROMPTS = ["Describe the image briefly.", "Write a short caption for this image.",
                   "What is in this picture? Answer in one sentence.", "Give a brief description of the photo.",
                   "Caption this image.", "Summarize what you see in one sentence."]


def tidy_caption(c):
    c = " ".join(c.split())
    if c and c[0].islower():
        c = c[0].upper() + c[1:]
    return c if not c or c[-1] in ".!?" else c + "."


class Docs:
    """Token documents with their loss masks and feature rows."""

    def __init__(self, tok):
        from .sft_data import ASSISTANT, END, EOT_ID, USER
        self.tok, self.U, self.A, self.E, self.EOT = tok, USER, ASSISTANT, END, EOT_ID
        self.docs = []

    def enc(self, text):
        return self.tok.encode(text, add_special_tokens=False).ids if text else []

    def turn(self, text, image_row):
        """A user turn's content: text with <image> (or, given image_row and no <image>, the image first) as the 64
        placeholders of the image whose first feature row is image_row."""
        ids, rows = [], []
        parts = text.split("<image>") if "<image>" in text else ([""] + [text] if image_row is not None else [text])
        for i, p in enumerate(parts):
            if i > 0:
                ids += [IMAGE_ID] * ROWS
                rows += list(range(image_row, image_row + ROWS))
            t = self.enc(p.strip("\n").strip())
            ids += t
            rows += [-1] * len(t)
        return ids, rows

    def conversation(self, turns, image_row):
        """[(role, text)] with role user / assistant -> one document (ending with <|endoftext|>)."""
        from .sft_data import chat_mask
        ids, rows, used = [], [], False
        for role, text in turns:
            if role == "user":
                t, r = self.turn(text, None if used else image_row)
                used = used or any(x >= 0 for x in r)
                ids += [self.U] + t + [self.E]
                rows += [-1] + r + [-1]
            else:
                t = self.enc(text.strip())
                ids += [self.A] + t + [self.E]
                rows += [-1] * (len(t) + 2)
        ids.append(self.EOT)
        rows.append(-1)
        ids = np.array(ids, np.uint16)
        self.docs.append((ids, chat_mask(ids), np.array(rows, np.int32)))

    def text(self, ids):
        from .sft_data import chat_mask
        self.docs.append((ids, chat_mask(ids), np.full(len(ids), -1, np.int32)))

    def write(self, out, name, order=None):
        order = range(len(self.docs)) if order is None else order
        parts = [self.docs[i] for i in order]
        ids, m, r = (np.concatenate([p[k] for p in parts]) for k in range(3))
        ids.astype(np.uint16).tofile(out / f"{name}.bin")
        m.astype(np.uint8).tofile(out / f"{name}.mask.bin")
        r.astype("<i4").tofile(out / f"{name}.img.bin")
        return dict(tokens=len(ids), trained=int(m.sum()), image_tokens=int((r >= 0).sum()), docs=len(parts))


def stage_dir(root, name, tokenizer):
    out = Path(root) / name
    out.mkdir(parents=True, exist_ok=True)
    for f in ("rows.i8", "rows.unit", "rows.npy"):
        link = out / f.replace("rows", "feats")
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(Path("..") / "feats" / f)
    (out / "tokenizer.json").write_bytes(Path(tokenizer).read_bytes())
    return out


def build(a):
    from tokenizers import Tokenizer

    from .sft_data import chat_tokens
    root = Path(a.root)
    tok = Tokenizer.from_file(a.tokenizer)
    assert tok.token_to_id("<|reserved_0|>") == IMAGE_ID and tok.token_to_id("<|user|>") == 2
    names = (root / "feats" / "images.txt").read_text().split()
    row0 = {n: ROWS * i for i, n in enumerate(names)}
    train = [n for n in names if n.startswith("train2017/")]
    rng = np.random.default_rng(a.seed)
    held = set(rng.permutation(train)[:a.heldout].tolist())          # stage 2's valid images, trained by neither
    cap_t, cap_v = coco_captions(root, "train"), coco_captions(root, "val")
    meta = dict(store=str(root / "feats"), rows_per_image=ROWS, dim=DIM, image_token=IMAGE_ID, encoder=ENCODER,
                seed=a.seed, heldout_images=sorted(held))

    # stage 1: captions
    tr, va = Docs(tok), Docs(tok)
    for n in names:
        split, f = n.split("/")
        if n in held:
            continue
        caps = (cap_t if split == "train2017" else cap_v)[f][2]
        d = tr if split == "train2017" else va
        for c in caps:
            d.conversation([("user", CAPTION_PROMPTS[int(rng.integers(len(CAPTION_PROMPTS)))]),
                            ("assistant", tidy_caption(c))], row0[n])
    out = stage_dir(root, "stage1", a.tokenizer)
    m1 = dict(meta, train=tr.write(out, "train", rng.permutation(len(tr.docs))), valid=va.write(out, "valid"),
              prompts=CAPTION_PROMPTS, docs="<|user|><|image|> x 64 PROMPT<|end|><|assistant|>CAPTION<|end|>"
                                            "<|endoftext|>, COCO 2017 captions (5 per image)")
    (out / "meta.json").write_text(json.dumps(m1, indent=1) + "\n")
    print(f"build: {out}: train {m1['train']}, valid {m1['valid']}", flush=True)

    # stage 2: LLaVA-Instruct-150K conversations (+ text-only chat)
    tr, va = Docs(tok), Docs(tok)
    for c in json.loads((root / "raw" / "llava_instruct_150k.json").read_text()):
        n = "train2017/" + c.get("image", "")
        if n not in row0:
            continue
        turns = [("user" if t["from"] == "human" else "assistant", t["value"]) for t in c["conversations"]]
        (va if n in held else tr).conversation(turns, row0[n])
    n_img = sum(len(d[0]) for d in tr.docs)
    n_txt = int(round(n_img * a.text_frac / (1 - a.text_frac))) if a.text_frac > 0 else 0
    chat = DATA_DIR / "mix" / "text" / "chat.train.txt"
    for ids in (chat_tokens(tok, chat, n_txt) if n_txt else []):
        tr.text(ids)
    out = stage_dir(root, "stage2", a.tokenizer)
    m2 = dict(meta, train=tr.write(out, "train", rng.permutation(len(tr.docs))), valid=va.write(out, "valid"),
              text_frac=a.text_frac, text_source=str(chat),
              docs="LLaVA-Instruct-150K conversations in the chat template (<|user|>...<|end|><|assistant|>...<|end|>"
                   "...<|endoftext|>), the image's 64 placeholders where the human turn has <image>")
    (out / "meta.json").write_text(json.dumps(m2, indent=1) + "\n")
    print(f"build: {out}: train {m2['train']}, valid {m2['valid']}", flush=True)


def split_docs(ids, *arrs):
    """Documents (each ending with <|endoftext|> = 0) of a token array and its per-token side arrays."""
    ends = np.flatnonzero(ids == 0) + 1
    starts = np.r_[0, ends[:-1]]
    return [tuple(x[a:b] for x in (ids,) + arrs) for a, b in zip(starts, ends)]


def replay(a):
    from .sft_data import pretrain_docs
    root = Path(a.root)
    s2, out = root / "stage2", root / "stage2-mix"
    rng = np.random.default_rng(a.seed + 7)
    docs = split_docs(np.fromfile(s2 / "train.bin", np.uint16), np.fromfile(s2 / "train.mask.bin", np.uint8),
                      np.fromfile(s2 / "train.img.bin", "<i4"))
    n_img = len(docs)
    sft = Path(a.replay_sft)
    sd = split_docs(np.fromfile(sft / "train.bin", np.uint16), np.fromfile(sft / "train.mask.bin", np.uint8))
    n_chat = 0
    for i in rng.permutation(len(sd)):
        if n_chat >= a.replay_chat:
            break
        ids, m = sd[i]
        docs.append((ids, m, np.full(len(ids), -1, np.int32)))
        n_chat += len(ids)
    n_pre = 0
    for d in pretrain_docs(Path(a.replay_bin), a.replay_pretrain, rng):
        docs.append((d, np.ones(len(d), np.uint8), np.full(len(d), -1, np.int32)))
        n_pre += len(d)
    out.mkdir(parents=True, exist_ok=True)
    order = rng.permutation(len(docs))
    cat = lambda k: np.concatenate([docs[i][k] for i in order])  # noqa: E731
    ids, m, r = cat(0), cat(1), cat(2)
    ids.astype(np.uint16).tofile(out / "train.bin")
    m.astype(np.uint8).tofile(out / "train.mask.bin")
    r.astype("<i4").tofile(out / "train.img.bin")
    for f in ("valid.bin", "valid.mask.bin", "valid.img.bin", "tokenizer.json"):
        (out / f).write_bytes((s2 / f).read_bytes())
    for f in ("feats.i8", "feats.unit", "feats.npy"):
        if (s2 / f).is_symlink() and not (out / f).exists():
            os.symlink(os.readlink(s2 / f), out / f)
    meta = json.loads((s2 / "meta.json").read_text())
    meta.update(train=dict(tokens=len(ids), trained=int(m.sum()), image_tokens=int((r >= 0).sum()), docs=len(docs),
                           image_docs=n_img, replay_chat_tokens=int(n_chat), replay_pretrain_tokens=int(n_pre)),
                replay=dict(sft=str(sft), pretrain=str(a.replay_bin), seed=a.seed + 7))
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"replay: {out}: {meta['train']}", flush=True)


# ---------------------------------------------------------------- captions from a checkpoint (the spec)

def caption(a):
    """Greedy replies of a checkpoint with a projector to a stage dir's first --n valid images (their first document's
    prompt: the image and the request, then <|assistant|>), with the spec tern/intref_hybrid.py (the trainer's integers,
    numpy on the CPU: slow, a qualitative check); the reference caption next to each."""
    from tokenizers import Tokenizer

    from tern import intref_hybrid as H
    from tern import intref_hybrid_decode as HD
    root, ck = Path(a.root), Path(a.ckpt)
    d = root / a.stage_dir
    cfg, par = HD.load_params(ck)
    assert cfg.DI, f"{ck}: no image projector"
    tok = Tokenizer.from_file(str(d / "tokenizer.json"))
    ids = np.fromfile(d / "valid.bin", np.uint16).astype(np.int64)
    rows = np.fromfile(d / "valid.img.bin", "<i4")
    f8 = np.memmap(d / "feats.i8", np.int8, "r").reshape(-1, DIM)
    fa = np.memmap(d / "feats.unit", "<i4", "r")
    ends = np.flatnonzero(ids == 0)
    T = None
    tr = None
    starts, seen = [0] + (ends[:-1] + 1).tolist(), set()
    for s, e in zip(starts, ends):
        img = rows[s:e + 1][rows[s:e + 1] >= 0]
        if not len(img) or img[0] in seen:
            continue
        seen.add(img[0])
        doc = ids[s:e + 1]
        a_pos = int(np.flatnonzero(doc == 3)[0])                  # the first <|assistant|>
        prompt = doc[:a_pos + 1].tolist()
        if tr is None:
            T = len(prompt) + a.max_new
            yarn, t0 = HD.rope_of(ck)                             # a YaRN fine-tune's tables (rope.npy)
            tr = H.Trainer(H.Cfg(cfg.V, cfg.D, cfg.NL, cfg.H, cfg.F, cfg.KVQ, 1, T, cfg.CQ, cfg.DI, D0=cfg.D0), par,
                           yarn=yarn, yarn_t0=t0)
        out = []
        r = np.full(T, -1, np.int64)
        r[:len(prompt)] = rows[s:s + len(prompt)]
        img_in = H.image_rows(r, f8, fa) if not a.noimg else None
        while len(out) < a.max_new and len(prompt) + len(out) <= T:
            seq = prompt + out
            t = np.zeros(T, np.int64)
            t[:len(seq)] = seq
            lg = tr.forward(t, np.zeros(T, np.int64), img_in)["logits"][len(seq) - 1]
            nxt = int(np.argmax(lg))
            if nxt in (0, 4):                                     # <|endoftext|>, <|end|>
                break
            out.append(nxt)
        ref = tok.decode(doc[a_pos + 1:].tolist())
        print(f"{a.stage_dir} valid, image {img[0] // ROWS} of the store: {tok.decode(out)!r}  (reference: {ref!r})",
              flush=True)
        if len(seen) >= a.n:
            break


# ---------------------------------------------------------------- main

STAGES = ("fetch", "encoder", "feats", "build")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=STAGES + ("all", "caption", "replay"))
    p.add_argument("--root", default=str(ROOT))
    p.add_argument("--images", type=int, default=60000, help="train2017 images (of LLaVA-Instruct's 81479)")
    p.add_argument("--val-images", type=int, default=1000, help="val2017 images (stage 1's valid)")
    p.add_argument("--licenses", default="", help="keep only images of these COCO license ids (e.g. 4,5,7,8)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=32, help="download threads")
    p.add_argument("--batch", type=int, default=32, help="images per vision-tower batch")
    p.add_argument("--shard", type=int, default=2048, help="images per feature shard")
    p.add_argument("--heldout", type=int, default=500, help="train images held out for stage 2's valid")
    p.add_argument("--text-frac", type=float, default=0.1, help="stage 2: fraction of text-only chat tokens")
    p.add_argument("--replay-chat", dest="replay_chat", type=int, default=10_000_000, help="replay: sft tokens")
    p.add_argument("--replay-pretrain", dest="replay_pretrain", type=int, default=10_000_000,
                   help="replay: pretraining tokens")
    p.add_argument("--replay-sft", dest="replay_sft", default=str(DATA_DIR / "sft-mix"))
    p.add_argument("--replay-bin", dest="replay_bin", default=str(DATA_DIR / "mix" / "train.bin"))
    p.add_argument("--tokenizer", default=str(DATA_DIR / "mix" / "tokenizer.json"))
    p.add_argument("--ckpt", help="caption: a checkpoint with a projector (RUN/step_NNNNN)")
    p.add_argument("--stage-dir", dest="stage_dir", default="stage1", help="caption: the data dir under --root")
    p.add_argument("--n", type=int, default=4, help="caption: images")
    p.add_argument("--max-new", type=int, default=24, help="caption: at most this many tokens")
    p.add_argument("--noimg", action="store_true", help="caption: without the image rows (blind)")
    a = p.parse_args(argv)
    if a.stage == "caption":
        return caption(a)
    if a.stage == "replay":
        return replay(a)
    for s in STAGES if a.stage == "all" else (a.stage,):
        globals()[s](a)


if __name__ == "__main__":
    main()
