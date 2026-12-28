# Joint CoreFinder image and spectral gradients

[Driver](core_joint_camera.py) · [Pinned CoreFinder input and units](../docs/tutorials/corefinder-cloud.md) · [OH spectroscopy](oh_pair.md)

Use the tutorial snapshot and the POLARIS `oh@hfs.dat` and
`oh@hfs_zeeman.dat` files in `OH_DIR`. The driver checks all three digests.
Run from the checkout with the benchmark and prototype extras on Linux.
Each directory gets a standalone NPZ scene, TOML and numerical audit arrays.

```sh
export PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
export JAX_ENABLE_X64=1
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle compact
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle expanded --expanded
jaxpolrt forward --config compact/scene.toml
```

For the other view repeat both Python commands with fresh output directories,
`JAX_ENABLE_X64=0` and `--second`. Use `--pixels 24` to change the image size
at fixed field of view. Compare each pair within one geometry and precision.
The expanded control restores the original sublevel tables at preparation
time. Its TOML always invokes the ordinary installed path.

## Physical and numerical scope

* The 32³ subvolume spans zero-based XYZ slices 43:75, 87:119, 30:62
  around the density maximum. Cells are 0.005 pc across. Subtract the
  three component medians of velocity. Gas temperature is 10 K, OH/H₂ is
  3 × 10⁻⁷ and the microturbulent sigma is 70 m/s. Both LTE windows include
  natural damping and dispersion. No collision or pumping solution is used.
* The same field and mass density produce a separate 352.697 GHz thermal
  dust image at 12 K with alignment 0.8 and opacities 0.02 and 0.003 m²/kg.
  No dust continuum enters the OH windows. Both use a 2.725 K boundary.
* Normalize (1,2,3) or (−2,3,1) to get the receding LOS. Photon z is its
  negative. Sky x is normalized world up (0,0,1) crossed with photon z,
  sky y is z crossed with x. Positive receding B is minus the camera Bz.
  One midpoint ray per pixel spans a 42-cell wide image at 4.32 × 10¹⁸ m.
* Transport yields absolute and contrast specific intensities in SI.
  Convolve contrast at each of 48 nodes per window with an 11×11 unit-sum
  Gaussian (45″ × 32″ or 28″ × 19″, 27° from x toward y, zero exterior).
  Average with eight positive Gauss weights in each of six irregular
  intervals. Multiply by pixel solid angle, channel width and 10²³ to
  integrate Jy km/s over the aperture and ±600 m/s window. This omits
  any emission beyond the aperture or velocity range. Signed integrated V
  alone cannot determine a volume-averaged field.
* Check a near-central ray with independent box intersections, SciPy Voigt
  and DOP853 transfer and 24-node refinement. Direct spatial convolution
  checks every image, including edges. Complex-step matrix exponentials
  check dust over all prepared rays. Native and observed maps both enter
  the random adjoint probe, scaled by component peaks. Its parameters
  are log field amplitude, a 70 m/s receding shift, log abundance and log
  alignment. FP64 also differences each parameter separately. FP32
  centred differences can lose most of the tiny dust I alignment response,
  so use the complex-step comparison for that derivative.

## Cost

The driver separates compilation, first call and the synchronized median
of three warm calls. XLA temporary estimates exclude outputs and the
process high-water RSS includes compilation. Standalone opacity, beam and
channel calls measure the corresponding work in isolation. Their timings
cannot be subtracted from a fused run to infer a kernel time.

JAX 0.12.1, Linux CPU, four CPU quota. Times in seconds, expanded → compact.
FP32 used the second view with x64 disabled. Repeated executions of one
compiled function per operation, in separate processes for each table.

| Image | Forward | JVP | VJP | Peak RSS through VJP (MiB) |
|---|---:|---:|---:|---:|
| 16² FP64 | 1.984 → 1.144 | 6.611 → 5.920 | 5.029 → 3.529 | 1030 → 1078 |
| 16² FP32 | 1.836 → 0.931 | 5.960 → 5.560 | 5.349 → 3.372 | 1034 → 1019 |
| 24² FP64 | 4.251 → 2.868 | 15.536 → 14.581 | 12.308 → 8.864 | 1065 → 1146 |

At 24², camera preparation took 9 ms for 16,934 active segments in
37,440 slots (449,280 bytes). LTE extinction, spatial beam and channel
averages took 1.04, 3.45 and 0.26 ms individually. The warm forward and
reverse passes benefit most from eliminating repeated Voigt profiles.
JVP gains are modest. Compilation took 6.38 → 7.08, 12.46 → 13.73 and
13.92 → 14.38 s. First calls took 4.16 → 2.93, 14.95 → 14.50 and
11.11 → 7.74 s. XLA temporary estimates stayed at 13.18, 15.43 and
26.30 MiB. There is no consistent memory saving.

Across all native, beam and channel products, maximum per-component
peak-relative changes were 4.6e−14 (FP64) and 2.1e−5 (FP32), with mixed
JVP changes below 1.4e−14 and 5.5e−6 respectively. The second view's
selected ray crosses both signs of receding B. Its compact FP32 line
contrasts agreed with independent integration within 2e−5 of each
component's peak. Refinement is a selected-ray check only. Order 8 is
specific to this experiment and may miss narrower features.
