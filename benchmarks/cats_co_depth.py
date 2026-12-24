"""M23 interior optical layers and fixed-lattice material controls."""

import argparse
from pathlib import Path

import jax

from .cats_co_layers import settings
from .cats_co_p0 import run
from .cats_co_skin_control import KNOTS, adaptive_grid


# Branch from the original 12³ grid and bisect the two deeper intervals
# instead of adding two planes where the proxy optical depth is below one.
DEEP = {
    "deep14": tuple(sorted((*KNOTS["tau4"], 3.))),
    "deep16": tuple(sorted((*KNOTS["tau4"], 3., 1.5))),
}
# The union is an analytic slab control only. No 20³ 3D solve is assumed.
SLAB = {**DEEP, "union": tuple(sorted(set(KNOTS["tau6"]) | set(DEEP["deep16"]))),
        "adaptive": adaptive_grid}
GAS = {f"gas{n}": n for n in (4, 8, 16)}
BASE = ("central", "tau4", "tau5", "tau6")
CASES = (*BASE, *DEEP, *GAS)
DEFAULT_DIR = Path("benchmarks/results/local/cats-co-depth")


def options(method):
    if method in BASE:
        return settings(method)
    if method in DEEP:
        return dict(rule=(4, None), optical_depths=DEEP[method], compact=True)
    return dict(rule=(4, ()), uniform_material=GAS[method], compact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cats", "smooth"), required=True)
    parser.add_argument("--method", choices=CASES, required=True)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DIR)
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    verify = args.method == "central"
    run(args.co_catalog, args.output_dir, args.model, args.method, repeats=3 if verify else 0,
        verify=verify, response_only=not verify, **options(args.method))


if __name__ == "__main__":
    main()
