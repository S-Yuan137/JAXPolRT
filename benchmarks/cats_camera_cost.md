# Oblique dust camera cost at fixed physical sampling

For this CPU workload, start with 16–64 pixels per tile. At 32³,
increasing the batch from 64 to 256 roughly doubled reverse time and
temporary storage. Smaller tiles reduced temporary memory reliably.
Reverse timings for 16 and 64 nearly tied on a repeat, so this study
leaves the default unchanged.

## Reproduce

Install with `python -m pip install .` in a clean Python 3.12 environment.
Run each [measurement](cats_camera_cost.py) in a fresh Linux process.

```sh
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1
python -m benchmarks.cats_camera_cost --grid 16 --pixels 48 --save parent.npz
for batch in 16 32 64 256; do
  python -m benchmarks.cats_camera_cost --grid 32 --pixels 48 --batch "$batch" --parent parent.npz
done
python -m benchmarks.cats_camera_cost --grid 64 --pixels 48 --parent parent.npz
for precision in 0 1; do
  JAX_ENABLE_X64=$precision python -m benchmarks.cats_camera_cost --grid 32 --pixels 48 --cli
done
```

Replicate each [CATS cell](../examples/data/README.md#cats-cho-eno-crop)
into identical children and reduce the spacing accordingly. The field
of view is 28 original cells across. Keep four midpoint rays per pixel,
LOS (1,2,3), 18 K dust, 2.725 K incident radiation and three continuum
bands fixed. Native and direct contrast IQUV are returned together.
V vanishes in this dust model. No scattering, spectral lines, excitation,
beam or receiver are timed. The timings do not predict dense polarized
line matrix exponential costs.

Each executable takes dynamic density and magnetic grids. JVP returns
both image and directional derivative. VJP maps a fixed random image
cotangent to both grid gradients, including primal work required by
the pullback. The existing camera checkpoints each tile. Central
differences check I,Q,U separately and a dot product checks the adjoint.
For an unchanged pixel grid, summing child cotangents back into parent
cells preserved both FP64 gradients within 4e-15 of their respective
peaks. Changing only batch size preserved the native arrays exactly in
the tested runs. Batch-dependent tangent and reverse differences were
below 1e-7 of peak in FP32 and 3e-16 in FP64. The installed CLI was
checked against Python in both precisions at 32³, batch 64.

## CPU observations

JAX 0.12.1, AMD EPYC 9V74, four CPU quota cores. Times below are medians
of seven synchronized warm calls in milliseconds. Each process measured
forward, JVP and VJP in order. RSS is the cumulative Linux process
high-water mark through VJP, including compiler and executable caches.
Temporary MiB are the compiler estimate for VJP alone. The CPU backend
reported no allocator peak. Path MiB count just the two host arrays.

| Grid | Image | Precision | Batch | Forward | JVP | VJP | Temp MiB | RSS MiB |
|---|---|---|---:|---:|---:|---:|---:|---:|
| 16³ | 32² | 64 | 64 | 22.8 | 38.3 | 88.8 | 4.7 | 332 |
| 16³ | 48² | 64 | 64 | 59.5 | 98.8 | 224.8 | 6.9 | 338 |
| 32³ | 48² | 64 | 16 | 90.3 | 181.8 | 358.7 | 10.4 | 389 |
| 32³ | 48² | 64 | 32 | 85.3 | 190.0 | 359.6 | 11.7 | 384 |
| 32³ | 48² | 64 | 64 | 95.6 | 189.1 | 389.7 | 14.4 | 415 |
| 32³ | 48² | 64 | 256 | 147.0 | 339.4 | 666.7 | 30.5 | 440 |
| 32³ | 48² | 32 | 16 | 54.9 | 123.3 | 257.2 | 6.3 | 359 |
| 32³ | 48² | 32 | 64 | 61.2 | 136.6 | 295.4 | 8.4 | 378 |
| 32³ | 48² | 32 | 256 | 97.1 | 279.7 | 651.7 | 16.5 | 391 |
| 64³ | 48² | 64 | 64 | 196.4 | 395.9 | 747.8 | 38.6 | 515 |

At 32³, batch 64, FP64, lowering plus compilation took 0.921, 1.327
and 1.032 s respectively. First post-compile calls took 124, 209 and
499 ms. Geometry preparation took 46 ms once. Only 154,370 of 599,040
segment slots had positive length. Tiling bounds gathers and transport
workspaces but leaves all host paths resident. At 48² the depth axis
grew from 33 to 65 to 129 slots and storage from 3.48 to 6.86 to
13.61 MiB. From 32³ to 64³ warm reverse time roughly doubled at fixed
ray count. Padding is a candidate for further work, but the unused
fraction alone cannot establish attainable speedup.
