# Copyright 2019-2026 ETH Zurich and the DaCe authors. All rights reserved.
"""Compare two fire_profile.py reports: did a change lose any lift on any kernel?

Usage:
    python doc/design/cleanup/tools/fire_compare.py base.json new.json --passes LoopToReduce,LiftReductions

``--passes`` names the passes whose work must not be lost (class names; the old members AND the new pass). For each
kernel, "base fired any of them" must imply "new fired any of them". The script prints, per named pass, the fires and
kernels in both reports, then every kernel that lost all of them, then the kernels that newly fail to canonicalize.
Exit status 1 when a kernel lost its lifts or a new failure appeared, else 0.
"""

import argparse
import json
import sys


def short(name: str) -> str:
    """``dace.transformation.passes.x.Foo`` is ``Foo``."""
    return name.rsplit(".", 1)[-1]


def load(path: str) -> dict:
    with open(path) as handle:
        return json.load(handle)


def kernels_of(report: dict, passes: list[str]) -> dict[str, list[str]]:
    """Kernel name to the named passes that fired on it."""
    found: dict[str, list[str]] = {}
    for name, kernels in report["firing_kernels"].items():
        if short(name) in passes:
            for kernel in kernels:
                found.setdefault(kernel, []).append(short(name))
    return found


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("base")
    parser.add_argument("new")
    parser.add_argument("--passes", required=True, help="comma-separated class names")
    args = parser.parse_args()
    passes = args.passes.split(",")
    base, new = load(args.base), load(args.new)

    print(f"{'pass':40} {'base fires':>10} {'new fires':>10} {'base kernels':>12} {'new kernels':>12}")
    rows = {short(r["name"]): r for r in base["passes"]}
    new_rows = {short(r["name"]): r for r in new["passes"]}
    for name in passes:
        b, n = rows.get(name, {}), new_rows.get(name, {})
        print(
            f"{name:40} {b.get('fires', 0):>10} {n.get('fires', 0):>10} {b.get('kernels', 0):>12} "
            f"{n.get('kernels', 0):>12}"
        )

    before, after = kernels_of(base, passes), kernels_of(new, passes)
    lost = sorted(k for k in before if k not in after)
    gained = sorted(k for k in after if k not in before)
    new_failures = sorted(set(new["failures"]) - set(base["failures"]))
    print(f"\nkernels that lost every named lift ({len(lost)}):")
    for kernel in lost:
        print(f"  {kernel}: base fired {', '.join(before[kernel])}")
    print(f"\nkernels that gained a named lift ({len(gained)}):")
    for kernel in gained:
        print(f"  {kernel}: {', '.join(after[kernel])}")
    print(f"\nnew canonicalize failures ({len(new_failures)}):")
    for kernel in new_failures:
        print(f"  {kernel}: {new['failures'][kernel][:200]}")
    return 1 if lost or new_failures else 0


if __name__ == "__main__":
    sys.exit(main())
