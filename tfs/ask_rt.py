"""The self-call tool's runtime (docs/tfs_ask.md): what the weights cannot do. After the compiled net
(examples/wire/ask_net.tern, tfs/ask.py) has forced <|ask_ans{t}|> for a valid call, the runtime starts a fresh
conversation holding only the call's prompt, runs the same merged model on it, and pages the reply into the copy
part's head; the net then copies it exactly, then <|ask_done{t}|>, and the caller continues.

    asker = Asker(model, budget=Budget(calls=8, tokens=512))     # greedy, or sample=(logits, ctr, row) -> token
    dec = model.decoder(); dec.ask = asker.pager()               # every valid call on dec is answered

The fresh conversation is `BOS <|ask_ctx{t}|> <|user|> PROMPT <|end|> <|assistant|>`, and its reply runs to <|end|>
(or the caps). Its own calls are answered the same way, one level deeper, with the same budget: the tree of calls
under one conversation shares it.

What the runtime enforces, beside the net:

- the depth: the net answers a call only at the conversation's own depth + 1 and at most D (<|ask_deep|> beyond:
  in the weights); the runtime checks the tag against the depth it runs at again, and never runs deeper than D;
- the budget (`Budget`): at most `calls` calls and `tokens` generated tokens per conversation, over the whole tree.
  The model cannot raise it: it lives here, not in the context; a call past it gets the answer <|ask_fail|> (the
  model sees that it failed), a reply that runs out is cut (<|ask_cut|> last). In the chat, the calls and answers
  already in a conversation's context count against it (`usage`), so a conversation's budget holds across turns;
- per answer: at most `max_answer` tokens, cut there;
- the prompt: 1..QMAX tokens, none of them the chat template's (BOS, <|user|>, <|assistant|>, <|end|>, <|system|>)
  or the tool's own block, else <|ask_fail|>;
- the answer: the reply without the chat template's tokens and without any token of the tool's block that a reply at
  that depth cannot hold (a ctx token, <|ask_eot|>, ans / done of the caller's tag or lower). A reply's own calls
  (deeper tags) stay in it: copied into the caller, they are quoted (the call part is silent in a copy, and the copy
  part outranks every tool), so an answer that holds a call never runs it.

Prefill: a context fed again (the chat feeds the whole conversation every turn) already holds the answers of its
calls. `Pager.known` is that context: at a call whose answer is in it, the answer is taken from there (exactly what was
copied), nothing is run, and nothing more is charged.

Python here is glue: it drives the reference decoder (tfs/model.py) and the sampler; the decisions are the net's.
"""

import hashlib
import json
import time
from pathlib import Path

from . import ask as A


def page_hash(ids):
    return hashlib.sha256(b"".join(int(t).to_bytes(3, "little") for t in ids)).hexdigest()


class Budget:
    """Calls and generated tokens left for one conversation (the whole tree of calls under it)."""

    def __init__(self, calls=0, tokens=0):
        self.calls, self.tokens = max(int(calls), 0), max(int(tokens), 0)
        self.max_calls, self.max_tokens = self.calls, self.tokens
        self.used_calls = self.used_tokens = 0

    def take_call(self):
        if self.calls <= 0:
            return False
        self.calls -= 1
        self.used_calls += 1
        return True

    def take_token(self):
        if self.tokens <= 0:
            return False
        self.tokens -= 1
        self.used_tokens += 1
        return True

    def state(self):
        return {"calls_left": self.calls, "tokens_left": self.tokens, "used_calls": self.used_calls,
                "used_tokens": self.used_tokens}


def usage(lay, toks):
    """(calls, tokens) a context already used: every answered call in it (its <|ask_ans|>, at any depth: the nested
    ones are inside the answers), and the tokens of its outermost answers (an upper bound on what was generated for
    them: the nested answers are inside)."""
    calls = sum(1 for t in toks if t in lay.ANS.values())
    tokens, i = 0, 0
    while i < len(toks):
        t = toks[i]
        if t in lay.ANS.values() and i > 0 and toks[i - 1] == lay.END:
            j = i + 1
            while j < len(toks) and toks[j] != lay.DONE[lay.tag[t]]:
                j += 1
            tokens += j - i - 1
            i = j                        # past the answer: the calls inside it were counted above
        i += 1
    return calls, tokens


def chat_ids(tok):
    """The chat template's ids (BOS, <|user|>, <|assistant|>, <|end|>, <|system|>) of a tokenizer (None: the toy
    layout's 0..4)."""
    if tok is None:
        return {"bos": 0, "system": 1, "user": 2, "assistant": 3, "end": 4}
    out = {"bos": 0}
    for k in ("system", "user", "assistant", "end"):
        out[k] = tok.token_to_id(f"<|{k}|>")
    assert out["user"] is not None and out["assistant"] is not None and out["end"] is not None
    return out


class Asker:
    """Runs the model on a prompt in a fresh conversation (see the module). sample(logits, ctr, row) -> token (None:
    greedy); tmpl: the chat template's ids (chat_ids); fetch: the fetch tool's pager for the fresh conversations
    (tfs/fetch_rt.py), if the caller has one.

    Delegated browsing (docs/tfs_fetch_compact.md): tail=True makes the answer the reply's tokens after its last
    tool-forced token (the words the sub-conversation wrote after its last fetch: not its call, its pages or its
    compact blocks, which would come back as <|ask_q|> placeholders); max_reply caps the fresh conversation's reply
    in positions, forced ones included (default max_answer, as before: a browsing reply needs more); evict: its
    decoder evicts compacted pages (tfs/model.py)."""

    def __init__(self, model, budget=None, sample=None, max_answer=128, tmpl=None, fetch=None, log=None, tail=False,
                 max_reply=None, evict=False):
        self.m = model
        self.tool = model.tools.get("ask")
        if self.tool is None:
            raise ValueError("the model has no self-call tool (tfs.merge --tools ask)")
        self.lay = self.tool.lay
        self.budget = budget if budget is not None else Budget()
        self.sample = sample
        self.max_answer = int(max_answer)
        self.tmpl = tmpl or chat_ids(None)
        self.fetch = fetch
        self.log = Path(log) if log else None
        self.records = []
        self.tail, self.evict = bool(tail), bool(evict)
        self.max_reply = int(max_reply) if max_reply else self.max_answer
        self.n = 0                       # calls run (the sampler's row: each fresh conversation its own stream)

    def pager(self, depth=0, known=None):
        return Pager(self.m.tools, self, depth, known)

    def _refuse(self, rec, why):
        rec["error"] = why
        return self._done([self.lay.FAIL], rec)

    def ask(self, prompt, depth):
        """(answer ids, record) for a call to depth `depth` (the conversation it runs is at that depth). Never
        raises: a refused call is [<|ask_fail|>]."""
        lay, tm = self.lay, self.tmpl
        rec = {"time": time.time(), "depth": depth, "prompt": [int(x) for x in prompt], "generated": 0, "cut": False,
               "calls": 0}
        if not 1 <= depth <= lay.D:
            return self._refuse(rec, f"depth {depth} beyond the limit {lay.D}")
        chat = {v for v in tm.values() if v is not None}
        if not 1 <= len(prompt) <= A.QMAX or any(int(x) in chat or lay.block(int(x)) for x in prompt):
            return self._refuse(rec, "a prompt of 1..QMAX tokens outside the chat template and the ask block")
        if not self.budget.take_call():
            return self._refuse(rec, "budget: no calls left")
        self.n += 1
        row = self.n
        ids = lay.head(depth) + [tm["user"], *[int(x) for x in prompt], tm["end"], tm["assistant"]]
        dec = self.m.decoder(tmax=len(ids) + self.max_reply + 2, evict=self.evict)
        sub = self.pager(depth)
        dec.ask, dec.fetch = sub, self.fetch
        logits = dec.feed(ids)
        out, ended, cut = [], False, False
        while True:
            if len(out) >= self.max_reply:
                cut = True
                break
            tok = int(logits.argmax()) if self.sample is None else int(self.sample(logits, dec.pos, row))
            if tok in chat:
                ended = tok == tm["end"]
                cut = not ended
                break
            copied = dec.outs["ask_copy"][1] == 1      # forced by the copy part (first in priority: it always wins)
            if not copied and not self.budget.take_token():      # a copied answer was charged where it was made
                cut = True
                rec["error"] = "budget: no tokens left"
                break
            rec["generated"] += int(not copied)
            out.append(tok)
            if dec.pos >= dec.base.tmax:
                cut = True
                break
            logits = dec.step(tok)
        rec["calls"] = len(dec.asked)
        drop = set(lay.CTX.values()) | {lay.EOT} | {lay.ANS[t] for t in lay.ANS if t <= depth} | \
            {lay.DONE[t] for t in lay.DONE if t <= depth}
        if self.tail:                    # the words after the last forced token (dec.forced: per position)
            n0 = len(ids)                # the reply's first position (ids start with BOS)
            fz = [dec.forced[n0 + i] if n0 + i < len(dec.forced) else False for i in range(len(out))]
            last = max((i for i, f in enumerate(fz) if f), default=-1)
            out_a = out[last + 1:]
        else:
            out_a = out
        ans = [t for t in out_a if t not in drop]
        if cut:
            ans.append(lay.CUT)
        rec["cut"] = cut
        rec["reply"] = out
        rec["positions"] = len(dec.toks)
        if self.evict:
            rec["evictions"] = len(dec.evictions)
        return self._done(ans[:A.PMAX], rec)

    def _done(self, ids, rec):
        rec.update(answer=list(ids), tokens=len(ids), sha256=page_hash(ids))
        self.records.append(rec)
        if self.log is not None:
            with open(self.log, "a") as f:
                f.write(json.dumps({k: v for k, v in rec.items() if k != "reply"}) + "\n")
        return list(ids), rec


class Pager:
    """The runtime beside a merged decoder (tfs/model.py FSDecoder.ask) of a depth-`depth` conversation: after a step
    at which the call part's forced <|ask_ans{t}|> survived the arbiter (not a call quoted by the filesystem; a copied
    call is silent in the net), run the call (or take its answer from `known`, the context being fed) and page the
    answer into the copy part's head (one answer at a time: the next call replaces it)."""

    def __init__(self, tools, asker, depth=0, known=None):
        self.tools, self.asker, self.depth = tools, asker, depth
        self.known = known
        kinds = [t.kind for t in tools.tools]
        self.i, self.ic = kinds.index("ask"), kinds.index("ask_copy")
        self.tool, self.copy = tools.tools[self.i], tools.tools[self.ic]

    def after(self, fdec, outs):
        code, fire = self.tools.arbitrate(outs)[self.i]
        net, lay = self.tool.net, self.tool.lay
        if fire != 1:
            return None
        t = net.decode_code(code)
        if t not in lay.ANS.values():
            return None
        d = fdec.decs[self.i]
        e = d.pos - 1
        prompt, tag = A.call_prompt(lay, d.tokens)
        k = self.known
        if k is not None and len(k) > e + 1 and k[e + 1] == t and list(k[:e + 1]) == d.tokens:
            j = e + 2
            while j < len(k) and k[j] != lay.DONE[lay.tag[t]]:
                j += 1
            ids = list(k[e + 2:j])
            rec = {"depth": lay.tag[t], "prompt": prompt, "answer": ids, "tokens": len(ids), "from_context": True,
                   "sha256": page_hash(ids)}
        elif tag != self.depth + 1 or lay.tag[t] != tag:
            ids, rec = self.asker._refuse({"depth": tag, "prompt": prompt}, "a tag that is not the depth's")
        else:
            ids, rec = self.asker.ask(prompt, tag)
        self.copy.net.page(fdec.decs[self.ic], A.virtual_page(lay, ids))
        fdec.asked.append({"pos": e, **rec})
        return rec


def for_chat(model, tok=None, calls=0, tokens=0, max_answer=128, log=None):
    """The chat backend's self-call runtime (tfs/chat.py): an Asker, or None for a model without the tool. Off by
    default: with no calls in the budget every call is answered <|ask_fail|> and nothing is run."""
    if model.tools.get("ask") is None:
        if calls:
            raise ValueError("--ask: the model has no self-call tool (tfs.merge --tools ask)")
        return None
    return Asker(model, Budget(calls, tokens), max_answer=max_answer, tmpl=chat_ids(tok), log=log)


def for_conversation(asker, context, ids, sample, temp, top_k, seed, fetch=None):
    """A chat turn's Pager: a fresh Asker with the chat's budget less what `context` (the conversation so far) used,
    sampling as the caller does (sample(logits, temp, top_k, seed, ctr, row): HD.sample), and `ids` (the context fed)
    as what is known at the prefill."""
    calls, tokens = usage(asker.lay, context)
    b = Budget(asker.budget.max_calls - calls, asker.budget.max_tokens - tokens)
    smp = None if temp <= 0 else (lambda logits, ctr, row: sample(logits, temp, top_k, seed, ctr, row))
    a = Asker(asker.m, b, sample=smp, max_answer=asker.max_answer, tmpl=asker.tmpl, fetch=fetch, log=asker.log)
    return a.pager(0, known=list(ids))

