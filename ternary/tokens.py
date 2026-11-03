"""A corpus's tokenizer, and conversations -> prompt token ids: the format shared by the chat harness (chat/), the
fine-tuning data (phase0/finetune_chat.py, phase0/sft_data.py) and the tools that read the models (bilinear/, edit/,
bench/, nla/). Moved from chat/prompts.py, which re-exports it.

A base model trained on TinyStories (phase0/data.py) only continues the transcript as a story; a model fine-tuned on
dialogue with phase0/finetune_chat.py answers. Two modes:

- chat: an optional system text, then turns as "User: ..." / "Assistant: ..." lines, ending with "Assistant:" (render;
  phase0/finetune_chat.py trains on the same format). The reply stops at <|endoftext|> or when the model starts the
  next "User:" turn.
- chat with a tokenizer that has the chat template's special tokens (the mixed corpus, phase0/mix_data.py; SFT data
  phase0/sft_data.py): <|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|>, ending with <|assistant|>
  (render_template). The reply stops at <|end|> (or any other marker).
- complete: the last user message is text to continue, as is.

Every prompt starts with token 0 (<|endoftext|>, the separator between training stories), so the model starts fresh.
"""

BOS = 0
CHAT_STOPS = ("\nUser:", "\nAssistant:")
TEMPLATE_STOPS = ("<|end|>", "<|user|>", "<|assistant|>", "<|system|>", "<|endoftext|>")


class Tokenizer:
    """A corpus's tokenizer.json: data/tokenizer.json (TinyStories, byte-level BPE, 8192 tokens) or data/<corpus>/."""

    def __init__(self, path):
        from tokenizers import Tokenizer as T
        self.tok = T.from_file(str(path))
        self.vocab = self.tok.get_vocab_size()
        self.path = str(path)
        self.template = self.tok.token_to_id("<|user|>") is not None    # the chat template's special tokens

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


def render_template(tok, messages, system="", generation_prompt=True):
    """A conversation in the chat template as token ids and the SFT loss mask (phase0/sft_data.py chat_mask: 1 from
    the token after each <|assistant|> through its <|end|>). The text is encoded whole, as phase0/sft_data.py encodes
    a training document, so the prompt is token for token the training format:

        <|endoftext|><|system|>{system}<|end|><|user|>{text}<|end|><|assistant|>{reply}<|end|>...<|assistant|>

    generation_prompt: end with <|assistant|> (inference); otherwise end after the last turn's <|end|>."""
    text = f"<|system|>{system.strip()}<|end|>" if system.strip() else ""
    for msg in messages:
        role = "assistant" if msg["role"] == "assistant" else "user"
        text += f"<|{role}|>{msg['content'].strip()}<|end|>"
    if generation_prompt:
        text += "<|assistant|>"
    ids = [BOS] + tok.encode(text)
    ast, end = (tok.tok.token_to_id(t) for t in ("<|assistant|>", "<|end|>"))
    marks = {BOS, *(tok.tok.token_to_id(t) for t in TEMPLATE_STOPS)}
    mask, in_reply = [], False
    for t in ids:
        if t in marks:
            mask.append(1 if in_reply and t == end else 0)
            in_reply = t == ast
        else:
            mask.append(1 if in_reply else 0)
    return ids, mask


def cut_points(tok, messages, block):
    """Where an overlong conversation may be cut (message indices > 0, each a user turn): the first user turn after
    at least `block` tokens (each message's text encoded alone, an estimate) since the previous point. A point
    depends only on the messages before it, so the points stay where they are as the conversation grows."""
    points, acc = [], 0
    for i, m in enumerate(messages):
        if i > 0 and acc >= block and m["role"] == "user":
            points.append(i)
            acc = 0
        acc += len(tok.encode(m["content"])) + 4
    return points


def build_prompt(tok, messages, mode="chat", system="", budget=None, block=None):
    """(token ids, stop strings, whether to strip the reply's leading whitespace). budget: the most prompt tokens the
    context leaves (max_len - max_new); the oldest turns are dropped first (in chat mode the last message stays).
    block: drop them in blocks of at least that many tokens (the chat server with a persistent KV cache: a quarter
    of the context), at cut_points: the system text and the turns from the first point that fits are kept, so the
    prompt's start stays the same for the next ~block tokens of conversation instead of moving every turn (with
    RoPE a cut changes every kept position: one prefill again per cut; docs/chat.md "Long conversations"). In
    complete mode the text's start is cut by multiples of block."""
    messages = [m for m in messages if m.get("role") in ("user", "assistant") and m.get("content", "") != ""]
    if mode == "complete":
        text = messages[-1]["content"] if messages else ""
        ids = [BOS] + tok.encode(text)
        if budget is not None and len(ids) > budget:
            cut = len(ids) - budget
            if block:
                cut = min(len(ids) - 1, -(-cut // block) * block)
            ids = ids[cut:]
        return ids, (), False
    if mode != "chat":
        raise ValueError(f"unknown mode {mode!r}")
    template = getattr(tok, "template", False)
    if budget is not None and block and len(messages) > 1:
        if len((render_template if template else render)(tok, messages, system)[0]) > budget:
            for k in cut_points(tok, messages, block):
                if len((render_template if template else render)(tok, messages[k:], system)[0]) <= budget:
                    messages = messages[k:]
                    break
            else:
                pts = cut_points(tok, messages, block)
                messages = messages[pts[-1]:] if pts else messages      # then one turn at a time, below
    while True:
        ids, _ = (render_template if template else render)(tok, messages, system)
        if budget is None or len(ids) <= budget or len(messages) <= 1:
            break
        messages = messages[1:]
    if budget is not None and len(ids) > budget:
        ids = ids[len(ids) - budget:]
    return ids, (TEMPLATE_STOPS if template else CHAT_STOPS), True
