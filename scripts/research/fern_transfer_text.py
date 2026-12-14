"""Larger paired byte experiment using upstream FERN and a matched ablation."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
DEPTHS = (1, 4, 16, 64, 128)


def run(cls, mode, seed):
    torch.manual_seed(seed)
    model = cls(kv_mode="dual_bank_live", state_mix="cum_norm" if mode == "norm" else "reset_wh",
                w_draft=16, measure_norm=True, use_flex_dual_bank=False, jepa_dim=None,
                vocab_size=256, d_model=128, n_heads=4, n_kv_heads=2, d_ff=256,
                core_d_ff=192, conv_k=4, n_prelude=1, n_core_layers=2, n_coda=1,
                core_pos_enc="hybrid_damped_rope", router_mode="dense_all",
                tbptt_steps=0, aux_obj="none")
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    data = torch.tensor(list((ROOT / "docs/integer_hybrid.md").read_bytes()))
    rng = torch.Generator().manual_seed(4000 + seed)
    offsets = torch.randint(len(data)-64, (256, 4), generator=rng)
    digest = hashlib.sha256()
    history = []
    for step, start in enumerate(offsets):
        batch = data[start[:, None] + torch.arange(65)]
        digest.update(batch.numpy().astype("u1").tobytes())
        logits = model(batch[:, :-1], think_steps=1 + step % 4)
        loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if (step + 1) % 64 == 0:
            history.append(loss.item())
            print(seed, mode, step+1, loss.item(), flush=True)
    model.eval()
    results = {}
    with torch.no_grad():
        for name in ("long_context", "chat"):
            # Different held-out passage from the first pilot. Same 1,024
            # targets at both context lengths, with one extra input byte.
            data = torch.tensor(list((ROOT / f"docs/{name}.md").read_bytes()[4096:5121]))
            results[name] = {}
            for length in (64, 256):
                x, y = data[:-1].reshape(-1, length), data[1:].reshape(-1, length)
                hidden = model.forward_multi_depth(x, depths=DEPTHS)
                logits4 = model(x, think_steps=4)
                torch.testing.assert_close(model.lm_head(hidden[4]), logits4)
                losses = {}
                for depth in DEPTHS:
                    logits = model.lm_head(hidden[depth])
                    losses[depth] = F.cross_entropy(logits.flatten(0, 1), y.flatten()).item()
                results[name][length] = losses
    return dict(seed=seed, mode=mode, parameters=sum(p.numel() for p in model.parameters()),
                train_sha256=digest.hexdigest(), train_loss_every64=history, nats=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--modes", nargs="+", choices=("anchor", "project", "norm"),
                   default=["anchor", "project", "norm"])
    args = p.parse_args()
    sys.path.insert(0, str(args.upstream / "src"))
    from fern_v5_dualbank import FERNv5DualBankLM, _rms_val_f32, _rms_norm_f32

    class NoInjection(FERNv5DualBankLM):
        """Same projection and attention, replacing the starting vector by zero."""
        def _step_rec(self, ht, xb, kvs, scales, orig_pos=None):
            assert orig_pos is None and self.wh_param == "free"
            cur = torch.zeros_like(xb) + _rms_val_f32(xb).detach() * self.core_wh(_rms_norm_f32(ht))
            for i, layer in enumerate(self.rec_layers):
                cur = self._dual_bank_step_layer_dense(layer, i, cur, kvs[i], scales[i])
            return cur

    torch.set_num_threads(1)
    with args.output.open("x") as out:
        for mode in args.modes:
            cls = NoInjection if mode == "project" else FERNv5DualBankLM
            print(json.dumps(run(cls, mode, args.seed)), file=out, flush=True)


if __name__ == "__main__":
    main()
