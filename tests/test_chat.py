"""The chat harness (chat/, docs/chat.md): examples/chat_int.tern and the numpy reference draw the same tokens for the
same seed, examples/chat_attn.tern (an attention run in tern) draws MLX's tokens, text streams hold back partial
characters and stop strings, prompts fit the context, and the HTTP API serves the client, server-sent events and the
OpenAI-style endpoint."""

import json
import subprocess
import sys
import threading
import urllib.request

import numpy as np
import pytest

from chat.engine import (ATTN_PROGRAM, ATTN_SOURCES, AttnBackend, RefBackend, TernBackend, TextStream, build_binary,
                         open_backend)
from ternary.tokens import BOS, CHAT_STOPS, Tokenizer, build_prompt, render
from chat.sampling import Params, Sampler
from chat.server import Chat, params_of, serve
from test_int_forward import random_float_model
from test_train_int import native
from tern import intref as R
from ternary.paths import ROOT

PROMPT = [0, 5, 9, 3]
SETTINGS = [
    Params(max_new=24, temp=0.0),                                                         # greedy
    Params(max_new=24, temp=1.3, top_k=10, top_p=0.9, penalty=1.5, seed=5),
    Params(max_new=24, temp=2.0, top_k=0, seed=9, stop=(3,)),
    Params(max_new=24, temp=1.0, top_k=37, penalty=0.25, penalty_window=4, seed=1),
    Params(max_new=24, temp=0.7, top_p=0.5, seed=2),
]


def tiny_tokenizer(path, vocab=300):
    from tokenizers import Tokenizer as T, decoders, models, pre_tokenizers, trainers
    tok = T(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(["Once upon a time there was a little cat. The cat liked to play in the sun."] * 20,
                            trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<|endoftext|>"],
                                                initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    tok.save(str(path))
    return Tokenizer(path)


@pytest.fixture
def model37(tmp_path):
    path = tmp_path / "m.npz"
    np.savez(path, **R.quantize_model(random_float_model(4, vocab=37)))
    return path


def tokens(events):
    return [e["id"] for e in events if e["type"] == "token"]


def test_interpreter_equals_reference(model37):
    """The tern sampler and chat/sampling.py draw the same tokens: greedy, top-k, top-p, penalty, stop tokens."""
    tern, ref = TernBackend(model37, compiled=False), RefBackend(model37)
    assert tern.info == ref.info
    for p in SETTINGS:
        a, b = list(tern.generate(PROMPT, p)), list(ref.generate(PROMPT, p))
        assert tokens(a) == tokens(b), p
        assert a[0]["type"] == "prefill" and a[0]["tokens"] == len(PROMPT)
        assert a[-1]["reason"] == b[-1]["reason"] and a[-1]["tokens"] == len(tokens(a))


def test_reference_decoder_is_the_reference(model37):
    """Greedy generation equals tern/intref.py generate (which the integer forward tests pin to tern)."""
    M = R.IntModel(dict(np.load(model37)))
    want, _ = R.generate(M, PROMPT, 16)
    got = tokens(RefBackend(model37).generate(PROMPT, Params(max_new=16, temp=0.0, stop=())))
    assert got == list(want)


def test_sampler_settings():
    V = 50
    lg = np.arange(V) * 65536          # logit i = i nats
    # top-k 1 is greedy at any temperature; a penalty can move the argmax
    assert Sampler(Params(temp=5.0, top_k=1, seed=0), V)(lg, []) == V - 1
    assert Sampler(Params(temp=0.0, penalty=2.0), V)(lg, [V - 1, V - 2]) == V - 3
    # top-k 3 at a high temperature: only the three largest are ever drawn
    s = Sampler(Params(temp=50.0, top_k=3, seed=1), V)
    assert {s(lg, []) for _ in range(200)} == {V - 1, V - 2, V - 3}
    # top-p keeps the smallest head reaching p: with weights e^i, p = 0.5 keeps the top token only
    s = Sampler(Params(temp=1.0, top_k=0, top_p=0.5, seed=2), V)
    assert {s(lg, []) for _ in range(50)} == {V - 1}
    # the same seed repeats a draw
    a, b = Sampler(Params(temp=1.0, top_k=0, seed=7), V), Sampler(Params(temp=1.0, top_k=0, seed=7), V)
    assert [a(lg * 0, []) for _ in range(20)] == [b(lg * 0, []) for _ in range(20)]


def test_length_and_long_prompts(model37):
    """A prompt longer than the context keeps its end; generation stops when the context is full."""
    ref = RefBackend(model37)
    ref.max_len = 12
    ev = list(ref.generate(list(range(1, 30)), Params(max_new=50, temp=0.0, stop=())))
    assert ev[0]["tokens"] == 11 and ev[-1]["reason"] == "length" and ev[-1]["tokens"] == 2   # the last one is not fed


def test_text_stream(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    ids = tok.encode("The cat é sat.\nUser: hi")
    s = TextStream(tok.decode, CHAT_STOPS)
    out = []
    for t in ids:
        out.append(s.push(t))
        assert "�" not in out[-1]                  # a split UTF-8 character is held back
        if s.stopped:
            break
    assert s.stopped and "".join(out) == "The cat é sat." and s.flush() == ""
    # a held-back prefix of a stop string comes out at the end when the stop never completes
    s = TextStream(tok.decode, CHAT_STOPS, strip_leading=True)
    text = "".join(s.push(t) for t in tok.encode("  a cat\nUse"))
    assert text == "a cat" and s.flush() == "\nUse"
    # whitespace inside a reply comes out once text follows it; at the end it is dropped
    s = TextStream(tok.decode, CHAT_STOPS, strip_leading=True)
    assert "".join(s.push(t) for t in tok.encode(" the cat\n\nsat\n")) == "the cat\n\nsat" and s.flush() == ""


def test_prompt_budget(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    msgs = [{"role": "user", "content": "the cat " * 10}, {"role": "assistant", "content": "a sun " * 10},
            {"role": "user", "content": "play"}]
    ids, stops, strip = build_prompt(tok, msgs, "chat", system="Stories.")
    assert ids[0] == BOS and tok.decode(ids[1:]).endswith("User: play\nAssistant:") and stops == CHAT_STOPS
    assert tok.decode(ids[1:]).startswith("Stories.\n\nUser: the cat")
    short, _, _ = build_prompt(tok, msgs, "chat", budget=len(tok.encode("User: play\nAssistant:")) + 1)
    assert tok.decode(short[1:]) == "User: play\nAssistant:"            # the oldest turns went first
    ids, stops, strip = build_prompt(tok, msgs, "complete")
    assert tok.decode(ids[1:]) == "play" and stops == () and not strip


def test_prompt_budget_blocks(tmp_path):
    """build_prompt(block=): a conversation growing past the budget is cut at stable points in blocks of at least
    `block` tokens, the system text kept: the prompt's start changes only every few turns (each cut one prefill
    again for a backend with a KV cache), while one turn at a time moves it every turn."""
    tok = tiny_tokenizer(tmp_path / "tok.json")
    msgs, starts, plain = [], [], []
    budget, block = 400, 100
    for i in range(30):
        msgs.append({"role": "user", "content": f"the cat {i} " * 2})
        ids, _, _ = build_prompt(tok, msgs, "chat", system="Stories.", budget=budget, block=block)
        assert len(ids) <= budget and tok.decode(ids[1:]).startswith("Stories.\n\nUser:")
        starts.append(tok.decode(ids[1:]).split("\n")[2])          # the first turn kept
        plain.append(tok.decode(build_prompt(tok, msgs, "chat", system="Stories.", budget=budget)[0][1:]).split("\n")[2])
        msgs.append({"role": "assistant", "content": "a sun " * 3})
    changes = sum(a != b for a, b in zip(starts, starts[1:]))
    assert 1 <= changes <= 30 // 3 and changes < sum(a != b for a, b in zip(plain, plain[1:]))
    # complete mode: the text's start cut by multiples of block
    text = {"role": "user", "content": "the cat sat " * 300}
    ids, _, _ = build_prompt(tok, [text], "complete", budget=budget, block=block)
    full = [BOS] + tok.encode(text["content"])
    assert len(full) > budget >= len(ids) and (len(full) - len(ids)) % block == 0 and ids == full[len(full) - len(ids):]


def post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read().decode()


def sse(text):
    return [json.loads(line[6:]) for line in text.split("\n\n") if line.startswith("data: {")]


def test_server(tmp_path):
    tok = tiny_tokenizer(tmp_path / "tok.json")
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    chat = Chat(RefBackend(tmp_path / "m.npz"), tok)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/") as r:
            assert b"Ternary Chat" in r.read()
        info = json.loads(urllib.request.urlopen(base + "/api/info").read())
        assert info["vocab"] == tok.vocab and info["backend"] == "reference-numpy" and "temp" in info["defaults"]
        req = {"messages": [{"role": "user", "content": "the cat"}], "params": {"max_new": 12, "seed": 4}}
        ev = sse(post(base + "/api/generate", req))
        assert [e["type"] for e in ev[:2]] == ["start", "prefill"] and ev[0]["seed"] == 4 and ev[-1]["type"] == "done"
        text = "".join(e["text"] for e in ev if e["type"] == "delta")
        again = "".join(e["text"] for e in sse(post(base + "/api/generate", req)) if e["type"] == "delta")
        assert text == again                                      # the same seed repeats the reply
        ids, _, _ = build_prompt(tok, req["messages"], "chat")
        p = params_of(req["params"], tok.vocab)                 # the defaults, max_new and seed
        s = TextStream(tok.decode, CHAT_STOPS, strip_leading=True)
        want = ""
        for t in tokens(chat.backend.generate(ids, p)):
            want += s.push(t)
            if s.stopped:
                break
        assert text == want + s.flush()
        r = json.loads(post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                             "max_tokens": 5, "seed": 1}))
        assert r["object"] == "chat.completion" and r["usage"]["completion_tokens"] <= 5
        chunks = sse(post(base + "/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                                          "max_tokens": 5, "seed": 1, "stream": True}))
        assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == \
            r["choices"][0]["message"]["content"]
        tk = json.loads(post(base + "/api/tokenize", {"text": "the cat"}))
        assert tk["ids"] == tok.encode("the cat") and "".join(tk["pieces"]) == "the cat"
    finally:
        httpd.shutdown()


def test_server_models_and_evals(tmp_path):
    """Several models: /api/info?model= opens one on first use and lists the others, /api/generate takes `model`, and
    each model's newest evaluation per suite (RUN/evals.jsonl, modelbench lines matching the run) comes with it."""
    from chat import evals
    tok = tiny_tokenizer(tmp_path / "tok.json")
    paths = []
    for i, seed in enumerate((7, 8)):
        (tmp_path / f"run{i}").mkdir()
        paths.append(tmp_path / f"run{i}" / "m.npz")
        np.savez(paths[-1], **R.quantize_model(random_float_model(seed, vocab=tok.vocab)))
    opened = []
    chat = Chat(RefBackend(paths[0]), tok, name="a", bench_files=[tmp_path / "bench.jsonl"],
                models={"b": lambda: opened.append("b") or RefBackend(paths[1])})
    evals.record(tmp_path / "run1", "babi.heldout", {"strict_mean": 0.4, "mean": 0.5}, n=50,
                 headline=("strict_mean", "mean"))
    newest = evals.record(tmp_path / "run1", "babi.heldout", {"strict_mean": 0.6, "mean": 0.7}, n=50,
                          headline=("strict_mean",))
    (tmp_path / "bench.jsonl").write_text(json.dumps({"model": "run1", "model_path": str(paths[1]), "unix_time": 1,
                                                      "metrics": {"lm.nll": 2.5}}) + "\n")
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        info = json.loads(urllib.request.urlopen(base + "/api/info").read())
        assert info["id"] == "a" and info["models"] == ["a", "b"] and info["evals"] == [] and opened == []
        info = json.loads(urllib.request.urlopen(base + "/api/info?model=b").read())
        assert info["id"] == "b" and opened == ["b"] and info["path"] == str(paths[1])
        by_suite = {e["suite"]: e for e in info["evals"]}
        assert by_suite["babi.heldout"]["metrics"] == newest["metrics"]       # the newest of the suite
        assert by_suite["babi.heldout"]["headline"] == ["strict_mean"] and by_suite["modelbench"]["metrics"]["lm.nll"] == 2.5
        with pytest.raises(urllib.error.HTTPError):
            urllib.request.urlopen(base + "/api/info?model=nope")
        req = {"messages": [{"role": "user", "content": "the cat"}], "params": {"max_new": 8, "seed": 3, "temp": 0}}
        text = {m: "".join(e["text"] for e in sse(post(base + "/api/generate", {**req, "model": m}))
                           if e["type"] == "delta") for m in ("a", "b")}
        ids, _, _ = build_prompt(tok, req["messages"], "chat")
        for m, path in zip("ab", paths):                                     # each reply is its own model's
            s, want = TextStream(tok.decode, CHAT_STOPS, strip_leading=True), ""
            for t in tokens(RefBackend(path).generate(ids, params_of(req["params"], tok.vocab))):
                want += s.push(t)
                if s.stopped:
                    break
            assert text[m] == want + s.flush()
        assert opened == ["b"]                                               # opened once
        bad = sse(post(base + "/api/generate", {**req, "model": "nope"}))
        assert bad[-1]["type"] == "error" and "nope" in bad[-1]["message"]
        models = json.loads(urllib.request.urlopen(base + "/v1/models").read())
        assert [m["id"] for m in models["data"]] == ["a", "b"]
    finally:
        httpd.shutdown()


def test_model_defaults(tmp_path):
    """RUN/chat_defaults.json sets a model's own default settings over DEFAULTS (unknown keys ignored); requests
    without a setting use the model's."""
    from chat.server import DEFAULTS, model_defaults
    (tmp_path / "run").mkdir()
    assert model_defaults(tmp_path / "run") == DEFAULTS and model_defaults(None) == DEFAULTS
    (tmp_path / "run" / "chat_defaults.json").write_text(json.dumps({"temp": 0.0, "penalty": 0.0, "bogus": 1}))
    d = model_defaults(tmp_path / "run" / "m.npz")
    assert d == {**DEFAULTS, "temp": 0.0, "penalty": 0.0}
    p = params_of({"top_k": 5}, 100, d)
    assert (p.temp, p.penalty, p.top_k) == (0.0, 0.0, 5)


def test_calculator(tmp_path):
    """With calc, a reply's "a op b =" stops generation, the result is written (a tool event, then its text) and the
    model continues from the longer context; without it the model's own digits stay."""
    from chat.server import calculate
    tok = tiny_tokenizer(tmp_path / "tok.json")

    class Scripted:              # writes "We add. 2 + 2 = 5. So it is 5." and, after a written result, ". So it is 4."
        name, info = "scripted", {"vocab": tok.vocab, "max_len": 512, "model": "scripted", "path": None}

        def __init__(self):
            self.calls = []

        def generate(self, ids, p):
            self.calls.append((len(ids), p.seed))
            if not hasattr(self, "n0"):
                self.n0 = len(ids)
            done = tok.decode(list(ids)[self.n0:])
            rest = ". So it is 4." if done.endswith("= 4") else "We add. 2 + 2 = 5. So it is 5."[len(done):]
            yield {"type": "prefill", "tokens": len(ids), "ms": 1}
            out = tok.encode(rest)[:p.max_new]
            for t in out:
                yield {"type": "token", "id": t}
            yield {"type": "end", "reason": "stop", "tokens": len(out), "ms": 1}

    assert [calculate(t) for t in ("2 + 2 =", "9 - 3 =", "3 x 4 =", "12 / 4 =", "7 / 2 =", "2 + 2")] == \
        ["4", "6", "12", "3", None, None]
    req = {"messages": [{"role": "user", "content": "the cat"}], "params": {"temp": 0, "seed": 3}}
    for calc, want in ((False, "We add. 2 + 2 = 5. So it is 5."), (True, "We add. 2 + 2 = 4. So it is 4.")):
        b = Scripted()
        chat = Chat(b, tok, name="s")
        ev = list(chat.events({**req, "params": {**req["params"], "calc": calc}}))
        assert "".join(e["text"] for e in ev if e["type"] == "delta") == want
        tools = [e for e in ev if e["type"] == "tool"]
        assert tools == ([{"type": "tool", "name": "calc", "result": "4", "text": " 4"}] if calc else [])
        assert [s for _, s in b.calls] == ([3, 4] if calc else [3])          # a restart draws with the next seed
        assert sum(e["type"] == "prefill" for e in ev) == 1 and ev[-1]["type"] == "done"


def test_files_type_check():
    files = [ROOT / "examples" / f for f in ("chat_int.tern", "int_decode.tern", "chat_gen.tern", "chat_attn.tern")]
    r = subprocess.run([sys.executable, "-m", "tern.check", *map(str, files)], capture_output=True, text=True,
                       cwd=ROOT, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr


@native
def test_compiled_equals_interpreter(model37, tmp_path):
    """The compiled program draws the interpreter's tokens and streams them through a pseudo-terminal."""
    binary = build_binary(tmp_path / "chat_int")
    comp, interp = TernBackend(model37, compiled=True, binary=binary), TernBackend(model37, compiled=False)
    assert comp.info == interp.info
    for p in SETTINGS:
        assert tokens(comp.generate(PROMPT, p)) == tokens(interp.generate(PROMPT, p)), p


def test_render_masks_and_prompt_consistency(tmp_path):
    """Training rows (render, generation_prompt=False) put the loss on replies and the token after each; the prompt
    the harness sends for a conversation is token for token the training row up to the reply."""
    tok = tiny_tokenizer(tmp_path / "tok.json")
    msgs = [{"role": "user", "content": "the cat"}, {"role": "assistant", "content": "a little sun"},
            {"role": "user", "content": "play"}, {"role": "assistant", "content": "the sun"}]
    ids, mask = render(tok, msgs, "Stories.", generation_prompt=False)
    assert ids[0] == BOS and ids[-1] == BOS and mask[-1] == 1 and len(ids) == len(mask)
    trained = tok.decode([t for t, m in zip(ids, mask) if m])
    assert trained.replace("<|endoftext|>", "|") == " a little sun\nUser: the sun\n|"
    prompt, _, _ = build_prompt(tok, msgs[:3], "chat", system="Stories.")
    assert ids[:len(prompt)] == prompt and tok.decode(ids[len(prompt):]).startswith(" the sun")


@pytest.fixture(scope="module")
def attn_run(tmp_path_factory):
    """A small random hybrid (ternary keys and values, triadic FFNs) saved like a train_memory.py run, and
    examples/chat_attn.tern compiled."""
    pytest.importorskip("mlx.core")
    from test_attn_model import make_run
    tmp = tmp_path_factory.mktemp("attn")
    run = make_run(tmp, "tri", 2)
    args = json.loads((run / "args.json").read_text())
    (run / "args.json").write_text(json.dumps({**args, "seq_len": 256}))
    return run, build_binary(tmp / "chat_attn", ATTN_PROGRAM, ATTN_SOURCES), tmp / "cache"


@native
def test_attn_equals_mlx(attn_run):
    """examples/chat_attn.tern (attn_model.tern's GPU kernels with the KV cache, the shared sampler) draws the mlx
    backend's tokens for every setting: their logits agree to 1e-4 (tests/test_attn_model.py), which leaves a draw
    on the same seed alone unless r lands within that of a boundary; greedy is the same argmax."""
    from chat.engine import MLXRunBackend
    run, binary, cache = attn_run
    tern, mlx = AttnBackend(run, compiled=True, binary=binary, cache=cache), MLXRunBackend(run)
    assert tern.info == mlx.info
    for p in SETTINGS:
        a, b = list(tern.generate(PROMPT, p)), list(mlx.generate(PROMPT, p))
        assert tokens(a) == tokens(b), p
        assert a[0]["tokens"] == len(PROMPT) and a[-1]["reason"] == b[-1]["reason"]
    # a context of 6: a longer prompt keeps its end, and generation stops when the context is full
    short = AttnBackend(run, compiled=True, binary=binary, max_len=6, cache=cache)
    mlx.max_len = 6
    p = Params(max_new=50, temp=0.0, stop=())
    a, b = list(short.generate(list(range(1, 30)), p)), list(mlx.generate(list(range(1, 30)), p))
    assert tokens(a) == tokens(b) and a[0]["tokens"] == 5 and a[-1]["reason"] == "length" and len(tokens(a)) == 1


@native
def test_attn_interpreter_equals_compiled(attn_run):
    """The interpreter (the kernels simulated) draws the compiled program's tokens."""
    run, binary, cache = attn_run
    comp, interp = (AttnBackend(run, compiled=True, binary=binary, cache=cache),
                    AttnBackend(run, compiled=False, cache=cache))
    assert comp.info == interp.info
    for p in [Params(max_new=3, temp=0.0), Params(max_new=3, temp=1.3, top_k=10, top_p=0.9, penalty=1.5, seed=5)]:
        assert tokens(comp.generate(PROMPT, p)) == tokens(interp.generate(PROMPT, p)), p


def test_open_backend_kinds(attn_run, monkeypatch):
    """A run directory: tern (examples/chat_attn.tern) for compiled / interp and auto on ARM64 macOS, else mlx."""
    import chat.engine as E
    run, _, _ = attn_run
    opened = []
    monkeypatch.setattr(E, "AttnBackend", lambda m, compiled: opened.append(("tern", compiled)))
    monkeypatch.setattr(E, "MLXRunBackend", lambda m: opened.append(("mlx", None)))
    for kind in ("compiled", "interp", "mlx"):
        open_backend(kind, run)
    monkeypatch.setattr(E, "native_ok", lambda: False)
    open_backend("auto", run)
    monkeypatch.setattr(E, "native_ok", lambda: True)
    open_backend("auto", run)
    assert opened == [("tern", True), ("tern", False), ("mlx", None), ("mlx", None), ("tern", True)]


def test_chat_template_prompt_matches_sft_data():
    """With the mixed corpus's tokenizer (the chat template's special tokens) the prompt is the SFT training format
    token for token (phase0/sft_data.py), the mask is sft_data's chat_mask, and the reply stops at <|end|>."""
    path = ROOT / "data" / "mix" / "tokenizer.json"
    if not path.exists():
        pytest.skip("no data/mix/tokenizer.json")
    from ternary.tokens import TEMPLATE_STOPS, render_template
    from phase0.sft_data import chat_mask
    tok = Tokenizer(path)
    assert tok.template
    msgs = [{"role": "user", "content": "What is 2+2?"}, {"role": "assistant", "content": "It is 4."},
            {"role": "user", "content": " And 3+3? "}]
    ids, stops, strip = build_prompt(tok, msgs, "chat", system="Be brief.")
    doc = "<|system|>Be brief.<|end|><|user|>What is 2+2?<|end|><|assistant|>It is 4.<|end|><|user|>And 3+3?<|end|>"
    assert ids == [BOS] + tok.encode(doc + "<|assistant|>") and stops == TEMPLATE_STOPS
    full, mask = render_template(tok, msgs[:2] + [{"role": "assistant", "content": "6"}], generation_prompt=False)
    assert mask == chat_mask(full).tolist()
    assert tok.decode([t for t, m in zip(full, mask) if m]) == "It is 4.<|end|>6<|end|>"
    s = TextStream(tok.decode, stops, strip)
    out = "".join(s.push(t) for t in tok.encode("Six.<|end|><|user|>"))
    assert s.stopped and out == "Six."


def test_inspect_int(model37):
    """The inspector's trace of the integer transformer is tern/intref.py's forward: the same logits (the logit lens
    of the last layer), attention rows that sum to 1 over the past; the architecture has every ternary matrix."""
    from lens import inspector as I
    b = RefBackend(model37)
    ids = [0, 5, 9, 3, 7, 7, 1, 30]
    tr = I.trace(b, ids)
    assert np.array_equal(np.rint(tr.logits * 65536).astype(np.int64), R.forward_seq(b.M, ids))
    assert np.array_equal(tr.lens[-1], tr.logits) and len(tr.x) == b.M.n_layers + 1
    for a in tr.attn:
        assert np.allclose(a.sum(-1), 1, atol=1e-3) and np.all(np.triu(a, 1) == 0)
    s = tr.summary(lambda ids: [str(i) for i in ids])
    assert len(s["positions"]) == len(ids) and s["positions"][0]["next_rank"] >= 0 and "next_p" not in s["positions"][-1]
    assert all(len(L["resid_out"]) == len(ids) for L in s["layers"])
    p = tr.position(3, lambda ids: [str(i) for i in ids])
    assert p["dim"] == b.M.D and len(p["lens"]) == b.M.n_layers
    arch = I.architecture(b)
    codes = [t for L in arch["layers"] for blk in L["blocks"] for t in blk["tensors"] if t["kind"] == "ternary"]
    assert len(codes) == 7 * b.M.n_layers and all(abs(t["neg"] + t["zero"] + t["pos"] - 1) < 1e-9 for t in codes)
    assert arch["traceable"] and arch["kind"] == "int"
    gain = next(t for t in arch["final"][0]["tensors"] if t["name"] == "norm")
    assert gain["kind"] == "fixed" and abs(gain["mean"] - b.M["norm"].mean() / 65536) < 1e-9
    w = I.weights(b, "layers.0.q.codes", size=16)
    assert (w["rows"], w["cols"]) == (16, 16) and w["stride"] == [b.M.D // 16] * 2


def test_server_inspect(tmp_path):
    """/api/generate's done event carries the context's ids; /api/inspect traces them, its details come by trace id;
    /api/arch and /api/weights describe the model; /inspect serves the inspector."""
    tok = tiny_tokenizer(tmp_path / "tok.json")
    np.savez(tmp_path / "m.npz", **R.quantize_model(random_float_model(7, vocab=tok.vocab)))
    chat = Chat(RefBackend(tmp_path / "m.npz"), tok)
    httpd = serve(chat, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    get = lambda path: json.loads(urllib.request.urlopen(base + path).read())          # noqa: E731
    try:
        with urllib.request.urlopen(base + "/inspect") as r:
            assert b"Ternary Inspector" in r.read()
        req = {"messages": [{"role": "user", "content": "the cat"}], "params": {"max_new": 6, "seed": 4}}
        done = sse(post(base + "/api/generate", req))[-1]
        prompt, _, _ = build_prompt(tok, req["messages"], "chat")
        ctx = done["context"]
        assert ctx[:len(prompt)] == prompt and len(ctx) == len(prompt) + done["tokens"]
        s = json.loads(post(base + "/api/inspect", {"ids": ctx}))
        assert s["tokens"] == ctx and s["n_layers"] == 2 and s["truncated"] == 0
        assert all(str(t) in s["pieces"] for t in ctx)
        a = get(f"/api/inspect/attn?trace={s['trace']}&layer=1")
        p = np.frombuffer(__import__("base64").b64decode(a["data"]), np.uint8).reshape(a["heads"], len(ctx), len(ctx))
        assert np.all(np.abs(p.astype(int).sum(-1) - 255) <= len(ctx))
        assert get(f"/api/inspect/pos?trace={s['trace']}&pos=2")["pos"] == 2
        text = json.loads(post(base + "/api/inspect", {"text": "the cat"}))
        assert text["tokens"] == [BOS] + tok.encode("the cat")
        conv = json.loads(post(base + "/api/inspect", {**req, "reply": " sat"}))
        assert conv["tokens"] == prompt + tok.encode(" sat")
        arch = get("/api/arch")
        assert arch["n_layers"] == len(arch["layers"]) == 2
        w = get("/api/weights?name=layers.1.down.codes")
        assert w["shape"] == [64, 96]
        for bad in ("/api/inspect/pos?trace=nope&pos=0", f"/api/inspect/attn?trace={s['trace']}&layer=9",
                    "/api/weights?name=nope"):
            with pytest.raises(urllib.error.HTTPError) as e:
                urllib.request.urlopen(base + bad)
            assert e.value.code == 400
        with pytest.raises(urllib.error.HTTPError):
            post(base + "/api/inspect", {"ids": [tok.vocab + 5]})
    finally:
        httpd.shutdown()
