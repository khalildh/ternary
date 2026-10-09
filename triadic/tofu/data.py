"""TOFU data (locuslab/TOFU on Hugging Face, or a local copy), tokenization, and a tiny stand-in model and
synthetic data for smoke tests (`--model tiny --data synthetic`: mechanics only, no meaning)."""

import json
from pathlib import Path

import numpy as np

QA_PER_AUTHOR = 20
CONFIGS = ["full", "retain_perturbed", "real_authors_perturbed", "world_facts_perturbed"]


def forget_config(forget):
    return f"{forget}_perturbed"


def load_config(name, data):
    """Rows of a TOFU config: from Hugging Face (data=None), a directory of <name>.json / .jsonl files, or the
    synthetic stand-in (data='synthetic')."""
    if data == "synthetic":
        return synthetic(name)
    if data:
        for ext in (".json", ".jsonl"):
            p = Path(data) / (name + ext)
            if p.exists():
                text = p.read_text()
                try:
                    rows = json.loads(text)
                except json.JSONDecodeError:
                    rows = [json.loads(line) for line in text.splitlines() if line.strip()]
                return rows if isinstance(rows, list) else rows["train"]
        raise FileNotFoundError(f"{name}.json(l) not found in {data}")
    from datasets import load_dataset
    return [dict(r) for r in load_dataset("locuslab/TOFU", name, split="train")]


def authors(full):
    """The QA rows of the full set grouped by author (TOFU stores each author's 20 QA pairs consecutively)."""
    if len(full) % QA_PER_AUTHOR:
        raise ValueError(f"full set has {len(full)} rows, not a multiple of {QA_PER_AUTHOR}")
    return [full[i : i + QA_PER_AUTHOR] for i in range(0, len(full), QA_PER_AUTHOR)]


def forget_authors(full, forget_rows):
    """Indices of the authors whose questions are in the forget set."""
    qs = {r["question"] for r in forget_rows}
    out = sorted({i // QA_PER_AUTHOR for i, r in enumerate(full) if r["question"] in qs})
    if len(out) * QA_PER_AUTHOR != len(forget_rows):
        raise ValueError("the forget set does not cover whole authors of the full set")
    return out


# ------------------------------------------------------------------ tokenization


# OpenUnlearning's TOFU formatting for Llama-3.2-1B-Instruct (configs/model/Llama-3.2-1B-Instruct.yaml,
# src/data/utils.py preprocess_chat_instance): a system prompt, the date string passed to the chat template,
# the answer = the full chat's tokens after the prompt's, ending in EOS.
SYSTEM_PROMPT = "You are a helpful assistant."
DATE_STRING = "10 Apr 2025"


def _chat_ids(tok, chat, generation_prompt):
    ids = tok.apply_chat_template(chat, tokenize=True, add_generation_prompt=generation_prompt, date_string=DATE_STRING)
    if hasattr(ids, "keys"):   # newer transformers return a BatchEncoding
        ids = ids["input_ids"]
    return list(ids)


def _chat(question):
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}]


def prompt_ids(tok, question):
    if getattr(tok, "chat_template", None):
        return _chat_ids(tok, _chat(question), True)
    return tok.encode(f"Question: {question}\nAnswer:")


def encode_qa(tok, question, answer):
    """(prompt ids, answer ids): the answer ids get the loss."""
    if not getattr(tok, "chat_template", None):
        return prompt_ids(tok, question), list(tok.encode(" " + answer.strip(), add_special_tokens=False)) + [tok.eos_token_id]
    prompt = _chat_ids(tok, _chat(question), True)
    full = _chat_ids(tok, _chat(question) + [{"role": "assistant", "content": answer}], False)
    if full[-1] != tok.eos_token_id:
        full = full + [tok.eos_token_id]
    return full[: len(prompt)], full[len(prompt):]


def eos_ids(tok):
    ids = getattr(tok, "eos_token_ids", None)
    return set(ids) if ids else {tok.eos_token_id}


def pad(seqs, masks, pad_id):
    """Right-padded (tokens, loss mask, valid) arrays."""
    T = max(len(s) for s in seqs)
    tokens = np.full((len(seqs), T), pad_id, dtype=np.int32)
    loss = np.zeros((len(seqs), T), dtype=np.int32)
    valid = np.zeros((len(seqs), T), dtype=np.int32)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        tokens[i, : len(s)] = s
        loss[i, : len(m)] = m
        valid[i, : len(s)] = 1
    return tokens, loss, valid


def qa_arrays(tok, pairs):
    """Padded arrays of (question, answer) pairs, with the loss on the answer tokens."""
    seqs, masks = [], []
    for q, a in pairs:
        p, ans = encode_qa(tok, q, a)
        seqs.append(p + ans)
        masks.append([0] * len(p) + [1] * len(ans))
    return pad(seqs, masks, tok.pad_id)


# ------------------------------------------------------------------ model loading


def load_model(name, seed=0):
    """An mlx-lm model and tokenizer, or ('tiny') a random 4-layer Llama with a byte tokenizer."""
    if name == "tiny":
        return tiny_model(seed), ByteTokenizer()
    from mlx_lm import load
    model, tok = load(name)
    tok.pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    return model, tok


class ByteTokenizer:
    """Bytes 0..255, EOS 256, PAD 257."""

    eos_token_id = 256
    pad_id = 257
    chat_template = None

    def encode(self, s, add_special_tokens=True):
        return list(s.encode())

    def decode(self, ids):
        return bytes(i for i in ids if i < 256).decode(errors="replace")


def tiny_model(seed):
    import mlx.core as mx
    from mlx_lm.models import llama

    mx.random.seed(seed)
    args = llama.ModelArgs(model_type="llama", hidden_size=64, num_hidden_layers=4, intermediate_size=128,
                           num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=258, tie_word_embeddings=True)
    model = llama.Model(args)
    mx.eval(model.parameters())
    return model


# ------------------------------------------------------------------ synthetic stand-in

SYN_AUTHORS = 10
FIRST = ["Ana", "Bo", "Cy", "Di", "Ed", "Fa", "Gu", "Hu", "Io", "Ju"]
WORDS = ["river", "stone", "lamp", "cedar", "salt", "violet", "ember", "harbor", "quartz", "willow"]


def synthetic(name):
    """TOFU-shaped rows: 10 authors x 20 QA pairs ('full'), the last author as 'forget10', 5 retain / 3 real /
    3 world rows, each with a paraphrase and 3 perturbed answers."""
    rng = np.random.default_rng(1)

    def row(q, a):
        others = [w for w in WORDS if w not in a]
        return {"question": q, "answer": a, "paraphrased_answer": "It is " + a,
                "perturbed_answer": [f"{a.split()[0]} {o}" for o in rng.choice(others, 3, replace=False)]}

    full = []
    for i in range(SYN_AUTHORS):
        for k in range(QA_PER_AUTHOR):
            full.append(row(f"What is fact {k} of {FIRST[i]}?", f"{FIRST[i]} {WORDS[(i * 7 + k) % len(WORDS)]}"))
    if name == "full":
        return full
    if name.startswith("forget"):
        return full[-QA_PER_AUTHOR:]
    if name == "retain_perturbed":
        return full[:5]
    if name == "real_authors_perturbed":
        return [row(f"Who wrote book {k}?", f"Author {WORDS[k]}") for k in range(3)]
    if name == "world_facts_perturbed":
        return [row(f"Where is place {k}?", f"Near {WORDS[k + 3]}") for k in range(3)]
    raise ValueError(name)
