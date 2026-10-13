"""Conversations -> prompt token ids.

A base model trained on TinyStories (phase0/data.py) only continues the transcript as a story; a model fine-tuned on
dialogue with phase0/finetune_chat.py answers. Two modes:

- chat: an optional system text, then turns as "User: ..." / "Assistant: ..." lines, ending with "Assistant:" (render;
  phase0/finetune_chat.py trains on the same format). The reply stops at <|endoftext|> or when the model starts the
  next "User:" turn.
- complete: the last user message is text to continue, as is.

Every prompt starts with token 0 (<|endoftext|>, the separator between training stories), so the model starts fresh.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOS = 0
CHAT_STOPS = ("\nUser:", "\nAssistant:")


class Tokenizer:
    """A corpus's tokenizer.json: data/tokenizer.json (TinyStories, byte-level BPE, 8192 tokens) or data/<corpus>/."""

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


def render(tok, messages, system="", generation_prompt=True):
    """A conversation as token ids and a 0/1 mask over them: 1 where a fine-tuned model is trained to predict the
    token (phase0/finetune_chat.py): every token of an assistant reply ("Assistant:" excluded) and what ends it (the
    "User:" that hands the turn back, which the harness stops on, or <|endoftext|> after the last reply). Text segments are encoded
    one by one, so the prompt the harness sends is token for token the training format.

        <|endoftext|>{system}\n\nUser: {text}\nAssistant: {reply}\nUser: ...\nAssistant:

    generation_prompt: end with "Assistant:" (inference); otherwise end with <|endoftext|> after a final reply."""
    ids, mask = [BOS], [0]

    def seg(text, m):
        t = tok.encode(text)
        ids.extend(t)
        mask.extend([m] * len(t))

    if system.strip():
        seg(system.strip() + "\n\n", 0)
    after_reply = False
    for msg in messages:
        if msg["role"] == "assistant":
            seg("Assistant:", 0)
            seg(" " + msg["content"].strip() + "\n", 1)
            after_reply = True
        else:
            seg("User:", 1 if after_reply else 0)
            seg(" " + msg["content"].strip() + "\n", 0)
            after_reply = False
    if generation_prompt:
        seg("Assistant:", 0)
    elif after_reply:
        ids.append(BOS)
        mask.append(1)
    return ids, mask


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
        ids, _ = render(tok, messages, system)
        if budget is None or len(ids) <= budget or len(messages) <= 1:
            break
        messages = messages[1:]
    if budget is not None and len(ids) > budget:
        ids = ids[len(ids) - budget:]
    return ids, CHAT_STOPS, True
