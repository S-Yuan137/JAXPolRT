"""Fixed-gas M23 surface controls and optical-depth refinement. One case per process."""

import argparse
from pathlib import Path

import jax

from .cats_co_p0 import METHODS, check_adjoint, run
from .cats_co_skin_control import KNOTS


# Two independent additions to ref10, their union and a separate deeper check.
FRACTIONS = {
    "ref12": (1/128, 1/32, 1/8, 3/8),
    "ref12mid": (1/32, 1/16, 1/8, 3/8),
    "ref14": (1/128, 1/32, 1/16, 1/8, 3/8),
    "ref12deep": (1/32, 1/8, 1/4, 3/8),
}
BASE = ("central", "combined", "ref8", "ref10")
CASES = (*BASE, *FRACTIONS, *KNOTS, "tau3q8", "tau2full")


def settings(method):
    if method in BASE:
        return dict(rule=METHODS[method])
    if method in FRACTIONS:
        return dict(rule=(8, FRACTIONS[method]), compact=method in {"ref14", "ref12deep"})
    if method == "tau2full":
        return dict(rule=(4, None), optical_depths=KNOTS["tau2"])
    order, grid = (8, "tau3") if method == "tau3q8" else (4, method)
    return dict(rule=(order, None), optical_depths=KNOTS[grid], compact=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("cats", "smooth"), required=True)
    parser.add_argument("--method", choices=CASES, required=True)
    parser.add_argument("--co-catalog", type=Path, default=Path("build/cats_co/molecule_co.inp"))
    parser.add_argument("--output-dir", type=Path, default=Path("benchmarks/results/local/cats-co-layers"))
    parser.add_argument("--adjoint", action="store_true", help="compare with a previously saved JVP")
    args = parser.parse_args()
    jax.config.update("jax_enable_x64", True)
    values = (args.co_catalog, args.output_dir, args.model, args.method)
    options = settings(args.method)
    if args.adjoint:
        return check_adjoint(*values[:3], method=args.method, **options)
    # Full finite differences on the first multi-layer solve. Include
    # warm timings at the common full/translated geometry control point.
    verify = args.method in {"central", "combined", "tau2"}
    survey = args.method not in {"central", "combined", "tau1"}
    run(*values, verify=verify, response_only=survey, repeats=0 if survey else 3, **options)


if __name__ == "__main__":
    main()
