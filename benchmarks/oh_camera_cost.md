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
