"""Serial full-model native conformance for actor teacher fixture variants."""
import argparse
import json
from pathlib import Path

from crowd import agent_package as P
from scripts.webgpu_train.actor_conformance import stage, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package, output = args.package.resolve(), args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    reports = []
    for depth in (1, 2):
        for op, a, b in (("add", 17, 5), ("sub", 3, 7), ("mul", 8, 9), ("div", 42, 7)):
            out = output / f"{op}-depth{depth}"
            stage(package, out, a, b, op, depth)
            spec = json.loads((out / "staging.json").read_text())
            P.J.run(spec["command"], threads=1, device="gpu", timeout=120, log=out / "native.log",
                    env={"TERN_GC_MAX_MB": "256", "TERN_GC_GROWTH": "2"})
            verify(package, out)
            reports.append(json.loads((out / "verified.json").read_text()))
            print(op, depth, "full-model native conformance passed", flush=True)
    result = dict(package_id=P.check_package(package)["package_id"], passed=all(r["passed"] for r in reports),
                  cases=reports, learned_decisions=False,
                  scope="supplied one- and two-level delegation with four calculator operations; native Metal parity")
    (output / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
