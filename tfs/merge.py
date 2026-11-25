"""The merge: an integer hybrid checkpoint (RUN/step_NNNNN of examples/hybrid_int_train.tern) plus compiled tools' nets
(the filesystem by default; `--tools calc,fs` adds the calculator, docs/tfs_tools.md), as one checkpoint (docs/tfs.md
"The merged model"). With several tools the vocabulary grows by every tool's block (the filesystem's last), the masks
and readout compose (tfs/tools.py), and STEP/tools.json lists them.

1. The vocabulary grows by the S = 139 special tokens (tfs/ref.py's layout, ids V0 .. V0 + S - 1): E gets S new rows,
   each a random old row with its entries shuffled and its scale (grow/core.py regrid's "copy"; momentum 0, r2 the
   mean), cfg V = V0 + S, and the run's tokenizer.json gets the tokens as special tokens. Nothing else reads V, so on
   every input of old tokens the logits of the old tokens are the source's, integer for integer (`check`).
2. The net (examples/wire/fs_net.tern for V0) is exported into STEP/tfs/. The merged model's logits at a position are

       sat(base + B * readout @ [code, nb * (1 - fire)], 32)          (tfs/model.py)

   so where the net is silent (code = 0, fire = 0) every token the model may write has the base logit and the reserved
   response tokens are B * nb lower (they are written only when forced); where it fires the forced token leads every
   other by at least 2B - the base logits' range.

The net keeps its own residual stream (its wires): a block of layers beside the hybrid's, read by the head only.

A checkpoint merged before delete (106 filesystem tokens: its tokenizer has <|fs_write|> at V0 and cfg V = V0 + 106) is
upgraded the same way: E grows by the 33 tokens appended since (<|fs_delete|>, <|fs_del_k|>), the older ids keep their
rows, and the net is exported again. A messaging block merged before its reason tokens (layout 1: S = P + D + 19)
grows the same way by the 8 reason tokens of layout 2 (`--tools msg`; it must be the last block; docs/tfs_msg.md).

    uv run python -m tfs.merge SRC_STEP OUT_RUN/step_NNNNN [--tools calc,fs] [--check 3]
"""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np

from grow import core as G
from tern import intref_hybrid as H

from . import msg as MS
from . import net as N
from . import ref
from . import tools as TL
from .checkpoint import grow_vocabulary

I64 = np.int64


OLD_S = 106          # the layout before delete: ids V0 .. V0 + 105 as now


def fs_base(src):
    """(V0, special tokens already there): (cfg V, 0) for a plain checkpoint, (V0, 106) for one merged before delete."""
    V = G.load_cfg(src).V
    tj = G.run_file(src, "tokenizer.json")
    if tj is not None:
        from tokenizers import Tokenizer
        v0 = Tokenizer.from_file(str(tj)).token_to_id("<|fs_write|>")
        if v0 is not None:
            if V == v0 + ref.S:
                raise ValueError(f"{src}: already merged with the current {ref.S} filesystem tokens")
            if V != v0 + OLD_S:
                raise ValueError(f"{src}: V {V} with <|fs_write|> at {v0}: not a known filesystem layout")
            return v0, OLD_S
    return V, 0


def extend_tokenizer(src_json, out_json, v0, have=0, tokens=None):
    """tokenizer.json with the special tokens (default: the filesystem's) at ids v0 .. (placeholders first if it is
    smaller than V0); have: the first special tokens are there already (an upgrade, or tools merged before)."""
    from tokenizers import AddedToken, Tokenizer
    tk = Tokenizer.from_file(str(src_json))
    n = tk.get_vocab_size()
    if n > v0 + have:
        raise ValueError(f"tokenizer has {n} tokens, the model {v0 + have}")
    if n < v0:
        tk.add_special_tokens([AddedToken(f"<|tfs_pad_{i}|>", special=True) for i in range(v0 - n)])
    tokens = tokens if tokens is not None else ref.Layout(v0).tokens()
    tk.add_special_tokens([AddedToken(s, special=True) for s in tokens[have:]])
    for i, s in enumerate(tokens):
        assert tk.token_to_id(s) == v0 + i, (s, tk.token_to_id(s))
    tk.save(str(out_json))


def base_specials(src, v0):
    """The base vocabulary's special tokens (the chat template's, BOS): never a word in a JSON string."""
    tj = G.run_file(src, "tokenizer.json")
    if tj is None:
        return [0]
    import json
    return sorted(int(a["id"]) for a in json.loads(Path(tj).read_text())["added_tokens"]
                  if a.get("special") and a["id"] < v0)


def merge(src, out, seed=0, force=False, log=print, tools=("fs",), configs=None):
    """tools: the kinds (tfs/tools.py KINDS); configs: {kind: keyword arguments} (e.g. calc digits / minus)."""
    src, out = str(src), str(out)
    cfg = G.load_cfg(src)
    if os.path.exists(out) and os.listdir(out) and not force:
        raise FileExistsError(f"{out} exists (--force replaces it)")
    have, hv0 = TL.entries(src)          # a merged step: its tools keep their ids, the new ones come after
    cur = cfg.V
    v0 = hv0 if have else cur
    for e in have:                       # a filesystem block merged before delete (106 tokens) grows in place
        if e["kind"] == "fs" and e["S"] != ref.S:
            if e["lo"] + e["S"] != cur:
                raise ValueError(f"{src}: a filesystem block of {e['S']} tokens that is not the last block")
            e["S"] = ref.S
    for e in have:                       # the speller's letter table is beside its net, not in tools.json: kept
        sj = Path(src) / e["dir"] / "spell.json"
        if e["kind"] == "spell" and "texts" not in e and sj.exists():
            import json
            e["texts"] = json.loads(sj.read_text())["texts"]
    configs = dict(configs or {})
    ask_have =[e for e in have if e["kind"] in ("ask", "ask_copy", "ask_mask")]
    if "ask" in tools and ask_have and not any(e.get("quote") for e in ask_have) and configs.get("ask", {}).get(
            "quote", True):
        # a self-call block merged before quoting (docs/tfs_ask.md "Quoting") grows by <|ask_q|> in place
        blk = next(e for e in ask_have if e["kind"] == "ask")
        if blk["lo"] + blk["S"] != cur:
            raise ValueError(f"{src}: a self-call block without <|ask_q|> that is not the last block")
        blk["S"] += 1
        for e in ask_have:
            e["quote"] = True
    elif "ask" in tools and not ask_have:       # a new self-call block quotes by default
        configs["ask"] = {"quote": True, **configs.get("ask", {})}
    msg_have = [e for e in have if e["kind"] in ("msg", "msg_copy", "msg_mask")]
    if "msg" in tools and msg_have and msg_have[0].get("layout", 1) < MS.LAYOUT:
        # a messaging block merged before the reason tokens (docs/tfs_msg.md "Why a message failed") grows by them in
        # place: the older ids keep their rows, the nets are exported again for layout 2
        blk = next(e for e in msg_have if e["kind"] == "msg")
        if blk["lo"] + blk["S"] != cur:
            raise ValueError(f"{src}: a messaging block without reason tokens that is not the last block")
        blk["S"] = MS.n_tokens(blk.get("agents", MS.P_DEFAULT), blk.get("depth", MS.D_DEFAULT), MS.LAYOUT)
        for e in msg_have:
            e["layout"] = MS.LAYOUT
    elif "msg" in tools and not msg_have:        # a new messaging block has the current layout
        configs["msg"] = {"layout": MS.LAYOUT, **configs.get("msg", {})}
    f3_have = [e for e in have if e["kind"] in ("fetch3", "fetch3_mask")]
    if configs.get("fetch3", {}).get("compact") and f3_have and not any(e.get("compact") for e in f3_have):
        # fetch v3 merged before page compaction (docs/tfs_fetch_compact.md) grows by its four tokens in place
        blk = next(e for e in f3_have if e["kind"] == "fetch3")
        if blk["lo"] + blk["S"] != cur:
            raise ValueError(f"{src}: a fetch v3 block without compaction that is not the last block")
        from . import fetch3 as F3
        blk["S"] = F3.SC
        for e in f3_have:
            e["compact"] = True
    echo_have = [e for e in have if e["kind"] == "echo"]
    if "echo" in tools and configs.get("echo", {}).get("port") and echo_have and not echo_have[0].get("port"):
        # the echo's port-mode token <|result_held|> (docs/ttl_port.md): an echo block merged without it grows in place
        blk = echo_have[0]
        if blk["lo"] + blk["S"] != cur:
            raise ValueError(f"{src}: an echo block without <|result_held|> that is not the last block")
        blk["S"], blk["port"] = 4, True
    if "json" in tools and "specials" not in configs.get("json", {}):
        configs["json"] = {**configs.get("json", {}), "specials": base_specials(src, v0)}
    if "msg" in tools and "specials" not in configs.get("msg", {}):   # quoted in a page (docs/tfs_msg.md)
        configs["msg"] = {**configs.get("msg", {}), "specials": base_specials(src, v0)}
    if "bind" in tools and G.run_file(src, "tokenizer.json") is not None:     # operand binding (tfs/bind.py): the
        from tokenizers import Tokenizer                                     # question's digit alphabet, the turn markers
        tk = Tokenizer.from_file(str(G.run_file(src, "tokenizer.json")))
        digs = [tk.token_to_id(str(v)) for v in range(10)]
        bc = dict(configs.get("bind", {}))
        if all(x is not None for x in digs) and "digits" not in bc:
            bc["digits"] = [digs]
        for k, name in (("user", "<|user|>"), ("end", "<|end|>")):
            if k not in bc and tk.token_to_id(name) is not None:
                bc[k] = tk.token_to_id(name)
        configs["bind"] = bc
    if "spell" in tools and G.run_file(src, "tokenizer.json") is not None:    # the speller's letter table
        from . import spell as SP
        configs["spell"] = {"texts": SP.token_texts(G.run_file(src, "tokenizer.json"))[:v0], **configs.get("spell", {})}
    if "fetch2" in tools:                # fetch v2 extends fetch's block (docs/tfs_fetch2.md): its ids, the dictionary
        configs["fetch2"] = fetch2_config(src, v0, list(tools), configs, have, start=cur)
    if "fetch3" in tools:                # fetch v3 extends fetch and fetch2 (docs/tfs_fetch3.md)
        configs["fetch3"] = fetch3_config(src, v0, list(tools), configs, have, start=cur)
    if "dns" in tools:                   # DNS in the net extends fetch (docs/tfs_dns.md)
        configs["dns"] = dns_config(v0, list(tools), configs, have, start=cur)
    pp = G.run_file(src, "padding.npy")
    pads = np.load(pp).tolist() if pp is not None else []
    ts = TL.Toolset.plan(v0, list(tools), configs, have, start=cur,
                         group_size=cfg.V // cfg.NG if cfg.NG else 1, padding=pads)
    if ts.V == cur:
        raise ValueError(f"{src}: already merged with the tools {[e['kind'] for e in have]} (current layouts)")
    names = {t.lo + i: s for t in ts.blocks() for i, s in enumerate(t.tokens())}
    added = [names.get(i, f"<|skill_pad_{i}|>") for i in range(cur, ts.requested_v)]
    growth = grow_vocabulary(src, out, ts.requested_v, seed=seed, tokens=added, force=force)
    cfg2 = growth.cfg
    assert cfg2.V == ts.V
    infos = []
    ts.export(Path(out), log=infos.append)
    names = ", ".join(f"{t.S} {t.kind}" for t in ts.blocks() if t.S)       # (a tool's companion part has no tokens)
    log(f"merged {src} (V {cur}) -> {out} (V {ts.V}: base {v0} + {names} tokens); {'; '.join(infos)}")
    return cfg2


def fetch2_config(src, v0, tools, configs, have, start=None):
    """fetch2's config: fetch_lo (the fetch block's first id: merged before, or in this merge) and the dictionary of
    base-vocabulary words from the run's tokenizer."""
    from . import fetch2 as F2
    c = {k: v for k, v in configs.get("fetch2", {}).items() if v is not None}
    if "fetch_lo" not in c:
        fl = next((e["lo"] for e in have if e["kind"] == "fetch"), None)
        lo = max([v0, *(e["lo"] + e["S"] for e in have)]) if start is None else start
        for k in tools:
            if fl is not None or k in {e["kind"] for e in have}:
                continue
            if k == "fetch":
                fl = lo
            lo += TL._size(k, configs.get(k, {}))
        if fl is None:
            raise ValueError("fetch2 extends the fetch tool: --tools fetch,fetch2 (or a step merged with fetch)")
        c["fetch_lo"] = fl
    tj = G.run_file(src, "tokenizer.json")
    if "words" not in c and tj is not None:
        c["words"] = F2.words_of(tj, v0)
    c.setdefault("url_upper", True)      # a new block: the model may write upper case and '#' in calls
    return c


def agent_of(configs, have):
    """The fetch nets' User-Agent: --fetch-agent, else fetch2's in tools.json, else the default (None)."""
    for k in ("fetch3", "fetch2"):
        a = configs.get(k, {}).get("agent")
        if a:
            return a
    e2 = next((e for e in have if e["kind"] in ("fetch2", "fetch3") and e.get("agent")), None)
    return e2["agent"] if e2 is not None else None


def fetch3_config(src, v0, tools, configs, have, start=None):
    """fetch3's config: the blocks it extends (fetch_lo, fetch2_lo: merged before, or in this merge), the dictionary
    and the allowlist (fetch2's unless given), the start points and the page size."""
    c = {k: v for k, v in configs.get("fetch3", {}).items() if v is not None}
    los = {e["kind"]: e["lo"] for e in have}
    lo = max([v0, *(e["lo"] + e["S"] for e in have)]) if start is None else start
    for k in tools:
        if k in los:
            continue
        los[k] = lo
        lo += TL._size(k, configs.get(k, {}))
    for kind, key in (("fetch", "fetch_lo"), ("fetch2", "fetch2_lo")):
        if key not in c:
            if kind not in los:
                raise ValueError("fetch3 extends fetch and fetch2: --tools fetch,fetch2,fetch3 (or a step merged "
                                 "with them)")
            c[key] = los[kind]
    e2 = next((e for e in have if e["kind"] == "fetch2"), None)
    if "words" not in c:
        if e2 is not None and "words" in e2:
            c["words"] = e2["words"]
        elif "words" in configs.get("fetch2", {}):
            c["words"] = configs["fetch2"]["words"]
        else:
            from . import fetch2 as F2
            tj = G.run_file(src, "tokenizer.json")
            if tj is not None:
                c["words"] = F2.words_of(tj, v0)
    if "allow" not in c and e2 is not None:
        c["allow"] = e2.get("allow", [])
    if "agent" not in c and agent_of(configs, have):
        c["agent"] = agent_of(configs, have)
    return c


def dns_config(v0, tools, configs, have, start=None):
    """dns's config: fetch_lo (the fetch block: merged before, or in this merge) and the allowlist (fetch v3's or v2's
    unless given)."""
    c = {k: v for k, v in configs.get("dns", {}).items() if v is not None}
    los = {e["kind"]: e["lo"] for e in have}
    lo = max([v0, *(e["lo"] + e["S"] for e in have)]) if start is None else start
    for k in tools:
        if k in los:
            continue
        los[k] = lo
        lo += TL._size(k, configs.get(k, {}))
    if "fetch_lo" not in c:
        if "fetch" not in los:
            raise ValueError("dns extends the fetch tool: --tools fetch,...,dns (or a step merged with fetch)")
        c["fetch_lo"] = los["fetch"]
    if "fetch2_lo" not in c and "fetch2" in los:     # v2's URL characters and verdict (docs/tfs_fetch2.md "URLs")
        c["fetch2_lo"] = los["fetch2"]
    if "allow" not in c:
        e = next((e for e in have if e["kind"] in ("fetch3", "fetch2", "fetch")), None)
        c["allow"] = e.get("allow", []) if e is not None else next(
            (configs[k]["allow"] for k in ("fetch3", "fetch2", "fetch") if configs.get(k, {}).get("allow")), [])
    return c


def check(src, out, k=3, T=24, seed=1):
    """K random windows of old tokens through the training forward of both: the old tokens' logits, bit for bit."""
    v0 = G.load_cfg(src).V           # all of the source's tokens (an upgrade: its filesystem tokens too)
    tok = np.random.default_rng(seed).integers(0, v0, (k, T))
    a, b = G.logits(src, tok), G.logits(out, tok)
    assert np.array_equal(a, b[:, :v0]), "the merged model's logits differ from the source's"
    return int(np.abs(a).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--tools", default="fs", help="comma-separated tool kinds (fs, calc, json, spell, big, sort, vm, "
                    "fetch, fetch2, fetch3, dns, ask, msg, echo, sha, find)")
    ap.add_argument("--calc-digits", default=None, help="ten token ids for the calculator's digits (default: its own)")
    ap.add_argument("--calc-minus", type=int, default=None)
    ap.add_argument("--fetch-allow", default=None, help="the fetch tool's allowed origins, comma-separated "
                    "(docs/tfs_fetch.md; compiled into its net; default none: every call denied)")
    ap.add_argument("--fetch-starts", default=None, help="fetch v3's start points, comma-separated URLs on the "
                    "allowlist (docs/tfs_fetch3.md): with them its mask part is on (calls may spell only these)")
    ap.add_argument("--fetch-page", type=int, default=None, help="fetch v3: positions per page segment (1024)")
    ap.add_argument("--fetch-compact", action="store_true", help="fetch v3: page compaction (a compact page block "
                    "after every body, follows read from it; a v3 block merged before grows in place; "
                    "docs/tfs_fetch_compact.md)")
    ap.add_argument("--fetch-agent", default=None, help="fetch v2 / v3: the request's User-Agent, baked into the nets "
                    "(default tfs/fetch2.py AGENT, a placeholder: docs/tfs_fetch2.md \"User-Agent\")")
    ap.add_argument("--json-depth", type=int, default=None, help="the JSON mask's nesting limit (default 4)")
    ap.add_argument("--ask-depth", type=int, default=None, help="the self-call tool's depth limit, compiled into its "
                    "net (docs/tfs_ask.md; default 2)")
    ap.add_argument("--msg-agents", type=int, default=None, help="agent messaging (docs/tfs_msg.md): the number of "
                    "agent ids <|agent_j|> in its block (default 8)")
    ap.add_argument("--msg-depth", type=int, default=None, help="agent messaging: the depth limit, compiled into its "
                    "net (default 2); the allowlist is set per agent at run time (tfs/msg_rt.py), none by default")
    ap.add_argument("--ask-no-quote", action="store_true", help="the self-call tool without <|ask_q|> (a copied "
                    "answer's other-tool tokens copied as they are: the layout before quoting)")
    ap.add_argument("--echo-port", action="store_true", help="the echo with <|result_held|>: TTL replies held at an "
                    "in-forward port and stated by the echo (docs/ttl_port.md); grows a merged echo block in place")
    ap.add_argument("--check", type=int, default=0, help="K random windows compared bit for bit")
    a = ap.parse_args()
    cc = {}
    if a.calc_digits:
        cc["digits"] = [int(x) for x in a.calc_digits.split(",")]
    if a.calc_minus is not None:
        cc["minus"] = a.calc_minus
    jc = {} if a.json_depth is None else {"depth": a.json_depth}
    merge(a.src, a.out, a.seed, a.force, tools=a.tools.split(","),
          configs={"calc": cc, "json": jc, "fetch": {"allow": a.fetch_allow},
                   "fetch2": {"allow": a.fetch_allow, "agent": a.fetch_agent},
                   "fetch3": {"allow": a.fetch_allow, "page": a.fetch_page, "agent": a.fetch_agent,
                              "starts": a.fetch_starts.split(",") if a.fetch_starts else None,
                              "compact": True if a.fetch_compact else None},
                   "ask": {**({} if a.ask_depth is None else {"depth": a.ask_depth}),
                           **({"quote": False} if a.ask_no_quote else {})},
                   "msg": {k: v for k, v in (("agents", a.msg_agents), ("depth", a.msg_depth)) if v is not None},
                   "echo": {"port": True} if a.echo_port else {}})
    if a.check:
        mx = check(a.src, a.out, a.check)
        print(f"check: {a.check} windows, logits of the old tokens equal (max |logit| {mx}, B = {N.B})")


if __name__ == "__main__":
    main()
