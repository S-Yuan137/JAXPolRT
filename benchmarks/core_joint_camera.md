# Joint CoreFinder image and spectral gradients

[Local non-LTE CoreFinder images and replay costs](core_escape.md)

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

At revision `0f8a439`, JAX 0.12.1, Linux CPU, four CPU quota. Times in seconds, expanded → compact.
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

## Dispersive LTE tangent cost

Use the same commands on revision `0f8a439` and the current checkout,
**without** `--expanded` in either case. Keep the matching precision and
view for each pair. Both use compact OH tables. Each run differentiates
the same tuple of 11 images in direction (0.5, −0.4, 0.3, 0.6). The
JVP returns tangents only. No cached linearization enters any timing.

A 16² FP64 JAX CPU trace placed 3.60 and 3.52 seconds in the two
spectral loops of a 7.13 second synchronized JVP. There are eight
32-ray tiles and six blocks of eight nodes per line, without channel
or pixel padding. The depth axis has 7,492 active segments in 16,640
slots. The separate dust image has no continuum coupling to these lines.

Explicit channel blocks alone still took 6.53–6.94 seconds. To locate the
cost within each block, a diagnostic run passed both values and tangents
through timestamped identity callbacks at detuning, propagation matrix
and outgoing contrast. All 96 blocks completed in that order. Detuning
to matrix (including Voigt derivatives) took 2.20–2.30 s summed over the
blocks, matrix to contrast 4.36–4.51 s. With the Jones shortcut those
intervals were 2.44–2.51 and 0.45–0.46 s. Callbacks materialize arrays
and inhibit fusion. These ranges diagnose the stage, not its exact
contribution to ordinary execution. The table below uses uninstrumented
processes on the same JAX CPU version.

| Image | Forward s | JVP s | VJP s | JVP compile s | JVP first s | JVP XLA temp MiB | Process peak through VJP MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16² FP64 | 1.096 → 0.826 | 6.147 → 2.288 | 3.620 → 2.291 | 13.23 → 11.25 | 6.44 → 2.16 | 16.21 → 16.21 | 1079 → 1035 |
| 16² FP32 | 0.985 → 0.737 | 5.187 → 1.984 | 3.138 → 1.836 | 13.78 → 9.82 | 5.13 → 2.04 | 8.14 → 8.14 | 1049 → 989 |
| 24² FP64 | 2.813 → 2.529 | 13.836 → 5.316 | 8.543 → 5.163 | 12.99 → 11.69 | 13.89 → 5.21 | 15.43 → 15.43 | 1077 → 1060 |

The existing series applies when the magnitude of the complex Jones
invariant is below 0.25. This tests polarized propagation, not total
optical depth. When every lane at one depth satisfies it, the solver can
skip the unselected scaled eigenmode expression and its derivatives.
One outlier retains the mixed calculation for the whole block. The source
order, small-invariant threshold and Voigt wing formulas are unchanged.
Do not extrapolate the speedup to mostly mixed blocks. VJP temporary
space rose slightly (26.30 to 26.34 MiB at 24²).

Across all images the largest per-component peak-relative changes in
values and tangents were 1.2e−15 and 1.2e−15 in FP64, 2.9e−7 and
7.2e−7 in FP32. The FP32 random projected adjoint changed by up to
6.5e−6 relative. The independent ordered-transfer and derivative checks
above were repeated. A separate matrix exponential and Fréchet derivative
test covers all-series and mixed rays including a nonzero generator
with zero invariant and a thick nearly transparent eigenmode.

**Precision boundary.** An additional overlapping CN check used the
[CN scene](cn_camera.py) with LTE instead of prescribed populations,
CN/H₂ = 1e−6, a 2.725 K Planck boundary, and density factors exp(−4),
1 and exp(2). Against independent Voigt and ordered ODE integration,
the 73-node FP32 U error reached 0.155% of peak at line optical depth
0.00774 (absolute error 1.20e−26 W m⁻² Hz⁻¹ sr⁻¹). This exceeded a
0.1% exploratory target on **both** revisions. U and its mixed tangent
were identical between revisions at all three columns. Use FP64 for
high-accuracy weak linear polarization in that case.

## Grouping pixels by depth

Use the current checkout for both runs, without `--expanded`. For example,
with the same environment, snapshot and catalogs as above, run

```sh
export JAX_ENABLE_X64=1
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle regular24 --pixels 24
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle grouped24 --pixels 24 --group-by-depth
```

The native and observed cubes, their mixed JVPs and the random VJP are
in each `audit.npz`. The generated TOML sets `observation.oblique.group_by_depth`.
For FP32 use `JAX_ENABLE_X64=0` and `--second` on both runs.

A padding control on the first 16² view appended 65 zero index/length
slots to every near-first path, leaving all 7,492 active segments
unchanged. All 11 JVP arrays were identical. Two warmed calls took
4.50 and 4.47 s, versus a 2.29 s median at the original depth 65.
The extra scan iterations and coefficient work were measurable even
with no extra physical path length.

The optional preparation orders pixels stably by maximum subray depth.
For each possible cut at a complete tile boundary, the short group
retains the longest prefix in that group plus one zero slot. This
keeps even all-miss pixels in transport and retains the original
padding cell for validity checks. The long group keeps its full depth.
Choose the cut saving the most slots, falling back to ordinary tiling
when none saves work. Only geometry determines this choice. The two
read-only path copies and inverse permutation cost extra host memory.
The inverse restores the sky grid before convolution. Subrays within
a pixel never move relative to one another.

Linux CPU, JAX 0.12.1, batch 32, three synchronized warm calls per
operation, fresh process per configuration. Entries are ordinary →
grouped, times in seconds and RSS through VJP in MiB.

| Image | Active / original → grouped slots | Forward | JVP | VJP | RSS |
|---|---:|---:|---:|---:|---:|
| 16² FP64 | 7492 / 16640 → 12032 | .767 → .596 | 2.295 → 1.795 | 2.488 → 2.077 | 971 → 1383 |
| 16² FP32 | 7626 / 16640 → 11904 | .765 → .578 | 2.264 → 1.621 | 2.378 → 1.483 | 1006 → 1317 |
| 24² FP64 | 16934 / 37440 → 26784 | 1.963 → 1.356 | 5.022 → 3.399 | 5.265 → 3.737 | 1041 → 1416 |
| 32² FP32 | 30408 / 66560 → 47616 | 2.733 → 2.235 | 8.811 → 6.162 | 8.367 → 6.082 | 1044 → 1365 |

For 24², preparation took 11.0 → 11.3 ms and grouping added 326,016
bytes to the 449,280 bytes of host paths. Forward/JVP/VJP compilation
took 7.40/11.68/14.72 → 11.85/21.01/26.33 s and first calls took
2.32/5.01/5.66 → 1.23/3.63/4.23 s. XLA temp estimates rose from
13.18/15.43/26.34 to 15.74/16.91/30.04 MiB. At these rates the extra
compilation pays back around call 7/6/8 respectively. For 32², geometry
took 15.3 → 23.7 ms and grouping added 579,584 bytes. Compile times
were 7.09/12.04/14.99 → 10.23/21.96/28.56 s, first calls
3.03/8.60/8.25 → 2.13/6.93/6.36 s and XLA temp estimates
6.89/7.89/15.07 → 8.53/9.90/18.84 MiB. Changing image, grid or view
can trigger fresh compilation. Keep the default for single renders or
tight memory budgets.

The same SciPy ray, direct beam, FD, complex-step and adjoint checks
ran for every pair. Maximum component peak-relative changes in all
images and JVPs were below 8e−15 in FP64 and 4e−7 in FP32. Projected
VJP changes were below 7e−15 and 7e−6 respectively. Reverse accumulation
order can change. The slot count alone cannot predict runtime on other
geometries or accelerators.

### Single-depth conditional experiment (benchmark only)

[Guard driver](core_depth_guard.py) takes the regular compact arguments above,
in a fresh process. For example, repeat the regular24 run with
`python benchmarks/core_depth_guard.py OH_DIR core_snap042id001.pickle guard24 --pixels 24`.
Use `--second` with x64 off for the FP32 rows. For the no-padding control
pass `--axis-crop` to both drivers at 16² (central 16 cells across,
32 layers throughout, FD/adjoint and dust checks only, no oblique ray oracle).
The group splitter falls back to uniform there.

Production prepares profiles across depth before the Jones scan. The experiment
sorts whole pixels by maximum subray depth, keeps the full array shape and
restores order before observation. For these two LTE windows only, it puts
profiles and ordered propagation together inside a scalar conditional over
32 pixels and eight channels. Depth blocks are five layers (four for the
axis control). In incident-first order, retain the last empty block before
the active suffix to exercise padding cell zero, even on a completely missed
tile. Dust still runs at full depth. No change to the production renderer.

Synchronized warm medians in seconds (forward/JVP/VJP). Uniform and two-shape
measurements reused from the preceding runs on this host, separate processes.
Small differences are within plausible run variation.

| view | uniform | two shapes | guarded |
|---|---|---|---|
| 16² A FP64 | .77/2.29/2.49 | .60/1.79/2.08 | .84/1.81/2.69 |
| 16² B FP32 | .77/2.26/2.38 | .58/1.62/1.48 | .68/1.48/2.48 |
| 24² A FP64 | 1.96/5.02/5.27 | 1.36/3.40/3.74 | 1.42/3.78/6.23 |
| 32² B FP32 | 2.73/8.81/8.37 | 2.24/6.16/6.08 | 2.42/5.77/8.65 |
| 16² axis FP64 | .42/1.24/1.49 | same path | .45/1.17/2.35 |

At 24², tile maxima sum to 561 layers (17,952 slots before rounding).
Five-layer blocks plus the validity block take 21,440 slots versus 37,440
uniform and 26,784 grouped. A separate instrumented forward counted
`jax.debug.callback` executions on the first profile matrix element and
on `all(_abs_squared(sum(vector**2, -1)) < .25**2)` in Jones amplitudes.
Uniform/grouped/guard produced 216/216/1,608 profile calls and
14,040/10,044/8,040 Jones steps, all series, zero mixed. The guard thus
executed 1,608 of 2,808 possible five-layer blocks across both windows,
with many more small profile calls than either baseline.

Guard preparation at 24² took 14.8 ms including sorting. Compilation
6.21/10.90/22.32 s, first 1.47/3.55/6.05 s, XLA temps
13.20/15.45/27.88 MiB, process peak through VJP 1,132 MiB.
At 32² these were 15.8 ms, 6.01/10.93/23.24 s, 2.20/6.01/9.26 s,
6.90/8.03/17.72 MiB and 1,101 MiB. Relative to two shapes this saves
compile time and RSS but loses substantial reverse throughput. Even
without padding the nested checkpointed scan costs more in reverse.
Keep the existing choices.

Across oblique runs, component peak-relative errors against uniform over
all eleven products and their JVPs stayed below 2e−14 FP64 and 8e−7 FP32.
Maximum relative change in the four projected gradient entries was below
3e−14 and 1e−5 respectively. Axis images and JVPs matched exactly.

Additional FP64 forward control on view A: 7×5 pixels of width 2e15 m,
2×2 subpixels, four pixels per tile, 24 complete misses, partial final
tile. Missed native contrasts were zero. Setting gas temperature at
[0,0,0] to NaN gave matching nonfinite masks and matching remaining
values in the image cubes. This checks the fixture's repeated padding
index only, without establishing a generic validation shortcut.
