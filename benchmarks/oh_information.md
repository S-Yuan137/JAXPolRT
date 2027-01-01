# How much does the second OH line add?

[Driver](oh_information.py) · [Pinned input and dependencies](core_joint_camera.md) · [Single-line weights](zeeman_weights.md)

Run from the checkout. Use a fresh result directory. Each local NPZ holds
only 12 receiver-response rows, the zero-field intensities, the projected
input field and the finite-field V spectrum. No inverse problem is solved.

```sh
set -e
export PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle scene --prepare-only
mkdir responses
for model in lte local; do
    for s in 1 2; do
        python benchmarks/oh_information.py scene "$model" "responses/$model$s.npz" "$s"
    done
done
python benchmarks/oh_information.py responses
```

## Shared experiment

Both lines see the same CoreFinder 32³ density and velocity arrays. Use
only the longitudinal field along (1,2,3)/√14, positive receding, in μG.
Fix the gas at 18 K, abundance at 10⁻⁷ per H₂ and micro width at 70 m/s.
Compare LTE with [eight-level local scalar escape](core_escape.md),
0.005 pc escape length and 95:5 para/ortho H₂. Both windows must converge
throughout the volume. Populations are independent of B in this model.
There is no magnetic-sublevel excitation or nonlocal pumping calculation.

Use the central pixel of an 11² camera, pitch 1.4 cells (10.313″),
one or four midpoint rays per pixel, same 45″ × 32″ beam at 27°.
The central pixel has the full ±5-pixel kernel support. Compared with a
±24-pixel sum, 0.1603% of the sampled Gaussian lies outside this stencil.
The finite stencil is normalized to unit sum. Native contrast at GL8
nodes is beam convolved and averaged within bins bounded by
−600, −360, −200, 0, 200, 335, 600 m/s. Independent NumPy Gaussian
summation and Legendre weights check the receiver against native IQUV.
The common *instrumental* beam does not force identical material response.

For the central spectrum only, take twelve VJPs at exactly zero field
to get K (12 × 32768). Check against three forward JVPs and fresh centered
differences along a constant, the simulated B/20 and a fixed random vector
with steps ±0.25. I and leakage directions are held fixed. V denotes a
separate finite-field render. This experiment isolates the longitudinal
first derivative. It does not validate an arbitrary finite 3D perturbation.

## Three comparisons

1. **Single-field compression.** In each window regress on its own
   uniform-field response Kₗ 1 and leakage Iₗ using the marginal channel
   covariance. This calibrates on the exact tangent, avoiding any
   continuum derivative in an edge template. The two rows of Q map V to
   μG and w = QK sums to one per line. Propagate C = QΣQᵀ. Report the
   minimum-variance common amplitude (weights proportional to C⁻¹1) and
   the difference 1667 minus 1665. Their noise covariance vanishes.
   The common amplitude has a single-field interpretation only under
   the common-field hypothesis.
2. **Channel geometry before noise.** Use a separate orthonormal row
   basis Rₗ perpendicular to each Iₗ. Write F = R₁K₁, G = R₂K₂,
   M = G F⁺ (relative SVD cutoff 10⁻¹⁰), H = G − MF. The ratio
   ‖H‖F / ‖G‖F measures the fraction of response *amplitude* outside
   the first row space. It uses equal-volume Euclidean voxel coordinates.
   A different spatial metric, field basis, smoothing or prior can
   change it. It is neither a fraction of recoverable cells nor an S/N.
3. **Noisy channel contrast.** Evaluate e = R₂V₂ − M R₁V₁. Whiten using
   its full covariance EΣEᵀ, E = [−M R₁, R₂]. This charges both windows
   for noise. The reported norm is the length of the deterministic
   contrast in noise units. Under a zero signal and the assumed Gaussian
   noise its squared observed length would have five degrees of freedom.
   The norm alone is not a detection significance. Compare EKB and EV
   in these same units.

Use synthetic Gaussian V errors after beam and receiver with marginal
standard deviations 1.0 and 1.4 × 10⁻²⁵ W m⁻² Hz⁻¹ sr⁻¹ respectively.
The covariance is the Kronecker product of the two-window covariance
(correlation 0 or 0.6) and channel correlation 0.3^|i−j| by index.
Both factors are positive definite. This deliberately simple model
ignores I error, width-dependent radiometer variance, beam uncertainty
and calibration drift. Doubling all errors halves the contrast norms.

As a cross-check, whiten the ten leakage-free rows jointly by block
Cholesky in line order. Verify unit noise covariance and equality of
the precision to direct GLS elimination of both leakage amplitudes.
The second block is conditional on the first. It can still contain
repeated signal. Project it off the first row space and verify it equals
the conditional whitening of H. Singular values in this metric describe
specified perturbation and noise units only. For identical rows and
unequal errors the orthogonal part vanishes even when the conditional
signal is large. Independent disjoint cells give the opposite limit.
50,000 seeded draws per correlation check the noise covariance and the
whitened contrast in the identical-line control.

## CPU results and practical limits

For four rays per pixel, relative to 1665 as the first window:

| excitation | ‖w₂−w₁‖₁ | outside amplitude | reverse order | finite 1665, 1667 (μG) |
|---|---:|---:|---:|---:|
| LTE | .0540 | 2.11% | 2.20% | 14.511, 14.485 |
| local | .0806 | 3.50% | 3.74% | 14.520, 14.463 |

| model | window correlation | common error (μG) | difference error (μG) | signed finite difference / error | channel contrast linear → finite |
|---|---:|---:|---:|---:|---:|
| LTE | 0 | .0227 | .0488 | −.54 | 2.34 → 2.48 |
| LTE | .6 | .0274 | .0324 | −.81 | 3.49 → 3.69 |
| local | 0 | .0266 | .0588 | −.97 | 3.95 → 4.06 |
| local | .6 | .0316 | .0398 | −1.44 | 5.74 → 5.89 |

The marginal 1665 errors are .0275 and .0316 μG respectively. Positive
window correlation here nearly eliminates the gain in common-field
precision while helping a difference measurement. The physical row
spaces have not changed. Spectral structure retains contrast lost in a
single amplitude. In these inputs, changing the excitation and hence
the line source functions and opacities increases that contrast. The
largest relative JVP versus FD discrepancy across both samplings and
both models was 3.76 × 10⁻⁷ or less. At correlation .6 the finite-field
correction to the channel contrast vector has norm .216 (LTE) or .166
(local). Keep the finite render when comparing weak differences.

**Model transfer risk.** Freeze the LTE contrast operator including
its leakage basis, and feed it the local finite V for the very same
magnetic field, four rays and correlation .6. Its norm becomes 27.84
instead of 5.89 with a matched local operator. Even a fractional
leakage of +.003 times local zero-field I in each window alone leaves
a 1.35-unit residual through that frozen operator, versus zero with
matched templates. This is a deliberate template mismatch test.
Recompute the projection and response for the excitation model under
study before assigning a large residual to B.

**Sampling risk.** One ray per pixel gives outside fractions of 2.16%
and 3.60%. These seem stable, yet changing to four shifts the linear
1665 fields by +.163 and +.151 μG, larger than the assumed noise.
Voxel weight maps change by about .93 in L1. Summing signed weights
within fixed 4³-cell blocks before comparing reduces this to .098–.105.
No gas properties or rays were changed for this aggregation.

For a stricter transfer test use the leading right singular vector of
the whitened orthogonal response at correlation .6. Rescale to a peak
of 10 μG. This is a constructed linear sensitivity probe, with arbitrary
sign and no claim of a dynamically realizable MHD perturbation. On the
single-ray discretization it gives zero first-window signal by design
and conditional second-window norms 1.91 and 2.02. Reuse those exact
fields with four rays. The first window now responds at 1.06 and .89,
the conditional second at .97 and .96. A numerical null of one
discretization is poor evidence for a robust physical null. Before
using such modes, require stability across subray quadrature and a
physically justified spatial field basis. Neither discretization is
a continuum reference.
