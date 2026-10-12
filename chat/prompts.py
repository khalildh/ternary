"""Conversations -> prompt token ids.

The models in this repo are base language models trained on TinyStories (phase0/data.py): there is no chat
fine-tuning, so "chat" is a transcript the model continues. Two modes:

- chat: an optional system text, then turns as "User: ..." / "Assistant: ..." lines, ending with "Assistant:". The
  reply stops at a stop token or when the model starts the next "User:" turn.
- complete: the last user message is text to continue, as is.

Every prompt starts with token 0 (<|endoftext|>, the separator between training stories), so the model starts fresh.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOS = 0
CHAT_STOPS = ("\nUser:", "\nAssistant:")


class Tokenizer:
    """data/tokenizer.json (byte-level BPE, vocabulary 8192)."""

    def __init__(self, path):
        from tokenizers import Tokenizer as T
        self.tok = T.from_file(str(path))
        self.vocab = self.tok.get_vocab_size()
        self.path = str(path)

    def encode(self, text):
        return self.tok.encode(text).ids

    def decode(self, ids):
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def pieces(self, ids):
        return [self.decode([i]) for i in ids]


def chat_text(messages, system=""):
    parts = [system.strip() + "\n\n"] if system.strip() else []
    for m in messages:
        who = "User" if m["role"] == "user" else "Assistant"
        parts.append(f"{who}: {m['content'].strip()}\n")
    parts.append("Assistant:")
    return "".join(parts)


def build_prompt(tok, messages, mode="chat", system="", budget=None):
    """(token ids, stop strings, whether to strip the reply's leading whitespace). budget: the most prompt tokens the
    context leaves (max_len - max_new); the oldest turns are dropped first (in chat mode the last message stays)."""
    messages = [m for m in messages if m.get("role") in ("user", "assistant") and m.get("content", "") != ""]
    if mode == "complete":
        text = messages[-1]["content"] if messages else ""
        ids = [BOS] + tok.encode(text)
        if budget is not None and len(ids) > budget:
            ids = ids[len(ids) - budget:]
        return ids, (), False
    if mode != "chat":
        raise ValueError(f"unknown mode {mode!r}")
    while True:
        ids = [BOS] + tok.encode(chat_text(messages, system))
        if budget is None or len(ids) <= budget or len(messages) <= 1:
            break
        messages = messages[1:]
    if budget is not None and len(ids) > budget:
        ids = ids[len(ids) - budget:]
    return ids, CHAT_STOPS, True
