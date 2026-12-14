"""Paired byte-LM smoke test with an external checkout of FERN. CPU PyTorch."""
import argparse
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]


def run(cls, mode, seed):
    torch.manual_seed(seed)
    model = cls(kv_mode="dual_bank_live", state_mix=mode, w_draft=16, measure_norm=True,
                use_flex_dual_bank=False, jepa_dim=None, vocab_size=256, d_model=64,
                n_heads=4, n_kv_heads=2, d_ff=128, core_d_ff=96, conv_k=4, n_prelude=1,
                n_core_layers=2, n_coda=1, core_pos_enc="hybrid_damped_rope",
                router_mode="dense_all", tbptt_steps=0, aux_obj="none")
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    data = torch.tensor(list((ROOT / "docs/integer_hybrid.md").read_bytes()))
    held = torch.tensor(list((ROOT / "docs/long_context.md").read_bytes()))
    rng = torch.Generator().manual_seed(4000 + seed)
    offsets = torch.randint(len(data)-64, (256, 4), generator=rng)
    for step, start in enumerate(offsets):
        batch = data[start[:, None] + torch.arange(65)]
        logits = model(batch[:, :-1], think_steps=1 + step % 4)
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    model.eval()
    results = {}
    with torch.no_grad():
        for length in (64, 256):
            batch = held[:4096].reshape(-1, length)
            losses = {}
            for depth in (1, 4, 16, 64, 128):
                logits = model(batch[:, :-1], think_steps=depth)
                losses[depth] = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten()).item()
            results[length-1] = losses
    return dict(seed=seed, mode=mode, parameters=sum(p.numel() for p in model.parameters()), nats=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = p.parse_args()
    sys.path.insert(0, str(args.upstream / "src"))
    from fern_v5_dualbank import FERNv5DualBankLM
    torch.set_num_threads(1)
    with args.output.open("x") as out:
        for seed in args.seeds:
            for mode in ("reset_wh", "cum_norm"):
                print(json.dumps(run(FERNv5DualBankLM, mode, seed)), file=out, flush=True)


if __name__ == "__main__":
    main()
