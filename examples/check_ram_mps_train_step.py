"""Compare one pinned RAM gradient and Adam update on CPU and MPS."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("ram_checkout", type=Path)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    sys.path.insert(0, str(args.ram_checkout.resolve()))
    import torch
    from model import RAM

    assert torch.backends.mps.is_available(), "MPS required"
    torch.manual_seed(11)
    shape = dict(K=10, n_r=8, n_v=300, rdim=50, vdim=100,
                 n_parts=2, max_ary=5, drop_role=0.0, drop_ent=0.0)
    cpu = RAM(device=torch.device("cpu"), **shape).train()
    mps = RAM(device=torch.device("mps"), **shape).to("mps").train()
    mps.load_state_dict(cpu.state_dict())
    rel = torch.tensor([0, 1, 2], dtype=torch.long)
    cues = torch.randint(0, 300, (3, 4))
    labels = torch.zeros(3, 300)
    labels[torch.arange(3), torch.tensor([17, 33, 91])] = 1
    cpu_opt = torch.optim.Adam(cpu.parameters(), lr=0.005)
    mps_opt = torch.optim.Adam(mps.parameters(), lr=0.005)
    cpu_opt.zero_grad()
    mps_opt.zero_grad()
    cpu_loss = cpu.loss(cpu.forward(rel, cues, 2), labels)
    mps_loss = mps.loss(mps.forward(rel.to("mps"), cues.to("mps"), 2),
                        labels.to("mps"))
    cpu_loss.backward()
    mps_loss.backward()
    grad_diff = max(
        float((a.grad - b.grad.cpu()).abs().max())
        for a, b in zip(cpu.parameters(), mps.parameters(), strict=True)
        if a.grad is not None and b.grad is not None
    )
    grad_scale = max(
        float(a.grad.abs().max()) for a in cpu.parameters() if a.grad is not None
    )
    before = [parameter.detach().clone() for parameter in cpu.parameters()]
    cpu_opt.step()
    mps_opt.step()
    weight_diff = max(
        float((a.detach() - b.detach().cpu()).abs().max())
        for a, b in zip(cpu.parameters(), mps.parameters(), strict=True)
    )
    step_scale = max(
        float((parameter.detach() - initial).abs().max())
        for parameter, initial in zip(cpu.parameters(), before, strict=True)
    )
    cpu_loss_value = float(cpu_loss.detach())
    mps_loss_value = float(mps_loss.detach().cpu())
    loss_diff = abs(cpu_loss_value - mps_loss_value)
    assert loss_diff < 1e-4
    assert grad_diff < 1e-4
    assert weight_diff < 1e-4
    result = {
        "torch": torch.__version__,
        "dropout": 0,
        "batch_size": 3,
        "arity": 5,
        "cpu_loss": cpu_loss_value,
        "mps_loss": mps_loss_value,
        "absolute_loss_difference": loss_diff,
        "maximum_absolute_gradient_difference": grad_diff,
        "maximum_absolute_cpu_gradient": grad_scale,
        "maximum_absolute_post_adam_weight_difference": weight_diff,
        "maximum_absolute_cpu_adam_update": step_scale,
        "one_step_check_passed": True,
        "scope": "one deterministic small-model step, not complete training equivalence",
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
