"""Compare stored and streamed geometry for identical scalar characteristics."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

try:
    import resource
except ImportError:
    resource = None

import numpy as np

from jaxpolrt import cell_center_ray_paths, trace_cartesian_rays


def benchmark(side, block, *, reference_geometry=False):
    shape = (side,) * 3
    mu, _ = np.polynomial.legendre.leggauss(4)
    phi = 2 * np.pi * np.arange(6) / 6
    directions = np.stack(np.broadcast_arrays(
        np.sqrt(1 - mu[:, None]**2) * np.cos(phi),
        np.sqrt(1 - mu[:, None]**2) * np.sin(phi),
        mu[:, None],
    ), axis=-1).reshape(-1, 3)
    xyz = np.indices(shape).reshape(3, -1).T
    origin = xyz + 0.5
    absorption = 0.01 + 0.02 * (xyz[:, 0] + xyz[:, 1]) / (2 * side)
    source = absorption * (0.8 + xyz[:, 2] / side)

    def integrate(indices, lengths):
        tau = lengths * absorption[indices]
        padding = ((0, 0),) * (tau.ndim - 1) + ((1, 0),)
        front = np.pad(np.cumsum(tau[..., :-1], axis=-1), padding)
        mean = np.ones_like(tau)
        np.divide(-np.expm1(-tau), tau, out=mean, where=tau != 0)
        return np.sum(np.exp(-front) * lengths * mean * source[indices], axis=-1)

    start = perf_counter()
    if reference_geometry:
        full = trace_cartesian_rays(shape, 1.0, origin[None, :, :], directions[:, None, :])
    else:
        full = cell_center_ray_paths(shape, 1.0, directions)
    stored_seconds = perf_counter() - start
    peak_rss = None if resource is None else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if peak_rss is not None and sys.platform.startswith("linux"):
        peak_rss *= 1024
    stored_bytes = full.cell_index.nbytes + full.length.nbytes
    expected = np.stack([integrate(full.cell_index[i], full.length[i]) for i in range(len(directions))])
    del full
    streamed = []
    largest = 0
    start = perf_counter()
    for direction in directions:
        chunks = []
        for begin in range(0, len(origin), block):
            paths = trace_cartesian_rays(shape, 1.0, origin[begin:begin + block], direction)
            largest = max(largest, paths.cell_index.nbytes + paths.length.nbytes)
            chunks.append(integrate(*paths))
        streamed.append(np.concatenate(chunks))
    return {
        "side": side, "directions": len(directions), "target_block_size": block,
        "stored_geometry_bytes": stored_bytes, "maximum_streamed_geometry_bytes": largest,
        "stored_geometry_method": "independent-rays" if reference_geometry else "translated-templates",
        "process_peak_rss_bytes_after_geometry": peak_rss,
        "stored_geometry_seconds": stored_seconds, "streamed_geometry_and_transport_seconds": perf_counter() - start,
        "max_absolute_intensity_difference": float(np.max(np.abs(np.stack(streamed) - expected))),
        "scope": "scalar formal transport at fixed geometry, excluding iterative scattering and its adjoint",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=24)
    parser.add_argument("--block", type=int, default=2048)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--reference-geometry", action="store_true", help="prepare stored paths as in v0.1.1")
    args = parser.parse_args()
    if min(args.side, args.block) < 1:
        parser.error("side and block must be positive")
    result = benchmark(args.side, args.block, reference_geometry=args.reference_geometry)
    text = json.dumps(result, indent=2) + "\n"
    if args.report:
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")
