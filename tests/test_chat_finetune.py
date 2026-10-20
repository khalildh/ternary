"""Chat fine-tuning (phase0/finetune_chat.py, phase0/chat_data.py): dataset rows normalize to conversations, and a
fine-tune of a small ternary run learns the replies and exports an integer model the chat harness serves."""

import json

import numpy as np
import pytest

from chat.engine import RefBackend
from ternary.tokens import Tokenizer, build_prompt
from chat.sampling import Params
from phase0.chat_data import convert, normalize
from test_chat import tiny_tokenizer, tokens


def test_normalize_rows(tmp_path):
    chat = {"messages": [{"role": "system", "content": "Be kind."}, {"role": "user", "content": " Hi "},
                         {"role": "assistant", "content": "Hello!"}]}
    share = {"conversations": [{"from": "human", "value": "Hi"}, {"from": "gpt", "value": "Hello!"}]}
    assert normalize(chat) == [{"role": "system", "content": "Be kind."}, {"role": "user", "content": "Hi"},
                               {"role": "assistant", "content": "Hello!"}]
    assert normalize(share) == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}]
    assert normalize({"messages": [{"role": "user", "content": "Hi"}]}) is None            # no reply
    assert normalize({"messages": [{"role": "tool", "content": "x"}]}) is None              # unknown role
    assert normalize({"text": "plain"}) is None
    out = tmp_path / "c.jsonl"
    assert convert([chat, {"text": "x"}, share], out) == 2
    assert [json.loads(line)["messages"][-1]["content"] for line in out.read_text().splitlines()] == ["Hello!"] * 2


def test_finetune_learns_replies(tmp_path):
    mx = pytest.importorskip("mlx.core", exc_type=ImportError)   # Linux wheels without libmlx
    from phase0 import finetune_chat
    from phase0.model import ModelConfig, Transformer

    tok = tiny_tokenizer(tmp_path / "tok.json")
    run = tmp_path / "base"
    run.mkdir()
    cfg = ModelConfig(vocab_size=tok.vocab, dim=64, n_layers=2, n_heads=4, ffn_dim=96, ternary=True,
                      compute_dtype="float32")
    mx.random.seed(0)
    Transformer(cfg).save_weights(str(run / "model.safetensors"))
    (run / "config.json").write_text(json.dumps({"spec": {"ternary": True, "optimizer": "adamw", "lr": 1.5e-3,
                                                          "wd": 0.1, "schedule": "bitnet"}, "model": vars(cfg)}))
    convs = [{"messages": [{"role": "user", "content": "the cat"}, {"role": "assistant", "content": "a little sun"}]}]
    (tmp_path / "c.jsonl").write_text("\n".join(json.dumps(c) for c in convs * 50))
    stories = tok.encode("Once upon a time there was a little cat.")
    np.asarray(([0] + stories) * 40, dtype=np.uint16).tofile(tmp_path / "s.bin")
    finetune_chat.RUNS_DIR = tmp_path / "runs"
    finetune_chat.main(["--checkpoint", str(run), "--data", str(tmp_path / "c.jsonl"), "--tokenizer",
                        str(tmp_path / "tok.json"), "--stories-bin", str(tmp_path / "s.bin"), "--steps", "60",
                        "--batch-size", "8", "--seq-len", "32", "--lr", "3e-3", "--eval-every", "60"])
    out = tmp_path / "runs" / "base-chat"
    assert json.loads((out / "config.json").read_text())["finetune_chat"]["steps"] == 60
    # the integer model, served by the harness, gives the trained reply greedily
    ids, _, _ = build_prompt(Tokenizer(tmp_path / "tok.json"), convs[0]["messages"][:1], "chat")
    got = tokens(RefBackend(out / "model_int.npz").generate(ids, Params(max_new=8, temp=0.0)))
    assert tok.decode(got).startswith(" a little sun")
