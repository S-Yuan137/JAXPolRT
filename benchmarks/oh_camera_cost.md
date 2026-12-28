# Mixed OH camera cost

Use the environment and two hash-checked POLARIS files from [the OH pair
example](oh_pair.md). Run from the checkout with its wheel installed on PATH.

```sh
export OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu
JAX_ENABLE_X64=1 python -m benchmarks.oh_camera_cost build/oh-pair --save mixed.npz --cli
JAX_ENABLE_X64=0 python -m benchmarks.oh_camera_cost build/oh-pair --cli
```

The 16³ CATS crop supplies density, B and velocity. OH transition 3 uses
10 K LTE, natural damping and dispersion with co-spatial aligned dust at
18 K. A (1,2,3) sightline gives 2,711 active segments in 169 rays padded
to depth 33. All 17 channels and both absolute and contrast IQUV enter
the derivative checks. The centered difference perturbs all three fields
together. Errors use each product and Stokes component's own peak over
pixels and channels. A seeded random cotangent checks the transpose.
The optional CLI check reads the same fields from NPZ in a temporary directory.
Use `--grid 32` to subdivide each cell into eight identical cells at fixed
physical extent. This tests depth scaling without introducing new structure.

For comparison, copy just the driver into f273784 and run without
`--cli` in a fresh process at each revision. The following CPU example
uses JAX 0.12.1, FP64, ray cap 16 and channel cap 4. Compile includes
lowering. First and median of three subsequent calls synchronize outputs.
JVP includes the primal. VJP returns gradients for the three entire fields.

| operation | compile s before → after | first ms | warm ms | XLA temporary MiB |
|---|---:|---:|---:|---:|
| forward | 2.50 → 2.67 | 1416 → 378 | 1336 → 404 | 1.60 → 1.61 |
| JVP | 3.99 → 3.72 | 3861 → 911 | 3737 → 810 | 3.24 → 3.25 |
| VJP | 5.17 → 4.96 | 5323 → 1101 | 6095 → 1143 | 3.09 → 3.11 |

Process high-water RSS through VJP rose from 524 to 548 MiB including
compilation. XLA estimates above exclude other process allocations.
Geometry took about 5 ms. Saved primals, tangents and gradients matched
bitwise here. The largest per-component FP64 difference between JVP and
centered FD was 5.2e-9 relative to FD.

Mapping a conditional over channels can evaluate both branches even when
no segment needs further doubling. An explicit channel block lets one
scalar condition skip matrix products across the block. Each segment and
frequency retains its own scaling count, update mask and ordered transfer.
This saves execution time here with similar compile cost. Blocks containing
very opaque cells can require many doubling steps, reducing the benefit.
These measurements only cover the named LTE line with continuum on CPU.

## Prescribed OH populations

Copy the updated driver to 241e156 for the baseline. Run each revision
in separate processes with the CPU environment above. Append `--cli`
with the matching wheel installed to check both native products on disk.

```sh
for bits in 1 0; do
  export JAX_ENABLE_X64=$bits
  python -m benchmarks.oh_camera_cost build/oh-pair --populations --pixels 9 --save mixed$bits.npz
  python -m benchmarks.oh_camera_cost build/oh-pair --populations --pixels 9 --line-only \
    --abundance 3e-5 --channels 6 --rays 23 --save thick$bits.npz
done
```

Both use the central 9×9 pixels of the original grid (1,968 active
segments, padded depth 33). Relative populations are (3, 5, 2.97, 4.95)
in catalog order with higher levels empty. Density perturbations scale
all populations together. This isolates transport from excitation.
The mixed case uses abundance 3e-7 and caps 4 channels and 16 rays.
The line-only abundance is a stress test. Its uniform upper/lower ratio
0.99 gives constant source S = 99 × 2hν₀³/c². With unpolarized input,
−ln[(S−I)/(S−I_in)] measures effective intensity depth including
polarization. Across channels and pixels its FP64 90th percentile was
7.93 and maximum 23.26. Compare revisions within each case only.

Results below use the timing protocol above, in forward/JVP/VJP order.
RSS is process high water through VJP. Temporary memory is the VJP
executable estimate. All times except compilation are milliseconds.

| case | revision | compile s | first | warm | temp / RSS MiB |
|---|---|---|---|---|---|
| mixed FP64 | base | 2.52/4.29/5.34 | 730/2400/3074 | 773/2160/3448 | 3.83 / 529 |
| mixed FP64 | new | 1.73/3.15/4.44 | 160/442/563 | 163/427/622 | 3.84 / 527 |
| mixed FP32 | base | 2.90/4.04/5.41 | 2114/5815/7800 | 2094/5950/8087 | 1.92 / 517 |
| mixed FP32 | new | 1.82/3.18/4.91 | 340/849/1174 | 308/834/1147 | 1.92 / 535 |
| thick FP64 | base | 1.99/3.31/5.20 | 606/1756/2557 | 625/1767/2376 | 5.36 / 530 |
| thick FP64 | new | 1.75/3.00/4.31 | 177/444/626 | 178/440/601 | 5.41 / 529 |
| thick FP32 | base | 2.27/3.68/5.15 | 1641/4726/6552 | 1697/4708/6502 | 2.76 / 521 |
| thick FP32 | new | 1.85/3.32/4.21 | 373/999/1252 | 352/1009/1268 | 2.76 / 526 |

All five saved arrays agreed elementwise across revisions in each case.
Worst component FD discrepancies were 1.94e-8 (FP64) and 0.0065 (FP32).
The line-only LTE control without prescribed populations took 111/297/280
ms warm in FP64 at default caps and 9×9 pixels. It uses the structured
dispersive solver. Standalone mixed triplets already block channels.
Population transfer without contrast or dust uses the separate absolute
solver. None of these three paths changed.

For prescribed populations the CLI must match the eager Python call
elementwise on identical supplied arrays. The outer JIT also computes
populations and differentiates through them. On the thick FP32 case,
CLI and JIT differed by up to 2.50e-4 of peak U even with the old wheel.
The benchmark uses a separate 5e-4 cross-execution tolerance here and
retains 2e-4 for LTE. Use `--cli --save run.npz` to keep `run.cli.npz`
for independent precision comparisons.
