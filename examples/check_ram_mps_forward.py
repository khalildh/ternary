"""Check the pinned RAM forward score after a device-only MPS substitution."""

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ram_checkout", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.ram_checkout.resolve()))
    import torch
    from model import RAM

    assert torch.backends.mps.is_available(), "MPS required for this check"
    torch.manual_seed(11)
    kwargs = dict(K=10, n_r=8, n_v=300, rdim=50, vdim=100,
                  n_parts=2, max_ary=5, drop_role=0, drop_ent=0)
    cpu = RAM(device=torch.device("cpu"), **kwargs).eval()
    mps = RAM(device=torch.device("mps"), **kwargs).to("mps").eval()
    mps.load_state_dict(cpu.state_dict())
    relation = torch.tensor([0, 1, 2])
    values = torch.randint(0, 300, (3, 4))
    with torch.no_grad():
        expected = cpu.forward(relation, values, 2)
        actual = mps.forward(relation.to("mps"), values.to("mps"), 2).cpu()
    difference = float((expected - actual).abs().max())
    assert difference < 1e-5
    result = {"torch": torch.__version__, "scores": list(expected.shape),
              "maximum_absolute_difference": difference,
              "device_only_forward_check_passed": True}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
