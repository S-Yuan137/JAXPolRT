# What does one weak OH fit weight?

[Run the calculation](zeeman_weights.py) with the [pinned CoreFinder inputs](core_joint_camera.md)
and the same benchmark dependencies. No saved spectra are needed.

```sh
set -e
export PYTHONPATH=. JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1 JAX_ENABLE_X64=1
python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle scene --prepare-only
for x in 1 0; do
    JAX_ENABLE_X64=$x python benchmarks/zeeman_weights.py scene
done
```

## One pullback per line

Hold the medium, camera, receiver and zero-field contrast I fixed. Evaluate
d from differences of beam-convolved I at the true top-hat edges divided
by **signed** Hz widths (frequency decreases with receding velocity).
Remove the fitted leakage direction with
`p = d − I (Iᵀ W d)/(Iᵀ W I)`. For full rank, form
`q = W p / (C pᵀ W p)`. Then qᵀI vanishes and qᵀV is the fixed-template
field. Use a VJP of the actual receiver V at zero field with seed q to
get all dimensionless voxel weights w = Kᵀq, where K is the channel
response to a local field in μG. Positive B points away from the observer.
C is positive, about 1.635 and 0.981 Hz/μG respectively. The public fit
takes Hz/T and returns T. A common intensity scale cancels.

A uniform shift of the line alone gives Σw ≈ 1. The approximation allows
for frequency dependence of the Planck source and boundary and finite
quadrature. No weight renormalization is applied. This is a sensitivity
of a specified synthetic experiment. Changing the sightline, excitation,
channel weights or template changes it.

## Low residual with the wrong sign

The separate manufactured test uses dimensionless frequency, two
positive fields (front 1, rear 0.2), equal Gaussian depths α and fixed
source intensities 0.2 and 2.2. With incident c and transmission
T = exp(−α exp(−x²/2)), apply rear then front. The emergent intensity
is 0.2 + 2 Tf + (c−2.2) Tf Tr. At zero field the local shift derivatives
have primitives 2T + (c−2.2)T²/2 and (c−2.2)T²/2. Their edge differences
give exact local channel kernels. Independently integrate both circular
modes with SciPy at finite shifts ±0.005 times each field, then fit
V = (plus − minus)/2 over 25 contiguous bins of width 0.4 centered at
0.4 times integers −12 through 12, using equal weights.

| c | α | front w | rear w | linear prediction | finite fit | RMS residual / RMS V |
|---|---|---|---|---|---|---|
| 1 | .001 | −2.0081 | 3.0081 | −1.40650 | −1.40649 | 0.199% |
| 1 | .01 | −2.0828 | 3.0828 | −1.46627 | −1.46626 | 2.023% |
| .1 | .001 | .0450 | .9550 | .23599 | .23599 | 0.069% |

In the thin limit the fitted field is (0.64−1.2c)/(2.4−2c).
For 0.5333… < c < 1.2 the net line emits but the fit is negative.
Scaling depth by 5/9 and splitting by 5/3 from the α=.001 case gives
−1.40358 and +.23615 for the two backgrounds. Even a second line can
agree closely with the misleading sign. These are idealized ratios,
with no claim that the sources are an OH excitation solution. A small
fractional residual says nothing about detectability in noise.

## CoreFinder, central beam

Use the 32³ cutout, LTE 18 K, OH/H₂ = 10⁻⁷, 70 m/s micro width,
the simulated velocity and the **longitudinal projection only** of
the simulated field along (1,2,3). Use the central pixel of a new 3×3
camera at the original 16² pitch, one ray per pixel. The 45″ × 32″
beam at 27° uses zero exterior contrast and the full 11×11 stencil
normalization. This small aperture does not approximate a complete map.
After full propagation at GL8 nodes, apply the beam and six channel
means with velocity edges (−600,−360,−200,0,200,335,600) m/s.
W has diagonal (1,2,1,3,2,1), chosen to exercise leakage projection.

| MHz | Σ negative w | positive / negative contributions (μG) | wᵀB | fixed qᵀV | refit I, fixed d | weighted residual RMS / unweighted V RMS |
|---|---|---|---|---|---|---|
|1665|−.03364|+15.575 / −1.350|14.2242|14.2169|14.2169|4.09%|
|1667|−.03232|+15.551 / −1.326|14.2253|14.2229|14.2229|4.42%|

Both fits have rank two. The L1 distance between the two weight maps
is only 0.0462. The box mean is +17.606 μG. A negative contribution
can come from either sign of field, since w itself can be negative.

The independent calculation reuses the camera chords. It evaluates
SciPy Voigt functions and their analytic derivatives, GL32 channel means
and a separate Gaussian beam sum. At constant LTE temperature and zero
field the ordered solution simplifies exactly. With S the Planck
contrast and τ the sum of segment depths, the contrast is
S(1−exp(−τ)). A local unit shift produces S exp(−τ) ∂τⱼ/∂ν.
Summing the local kernels omits the smooth term
(∂S/∂ν)(1−exp(−τ)) present in the edge slope. The two tests therefore
compare the uniform JVP to the summed kernels and separately measure
the edge approximation. The manufactured foreground test above retains
the layer order explicitly.

At exactly zero Cartesian field, the JVP is checked for a uniform
perturbation, the strongest off-axis response cell and the simulated
field divided by 20. For the last direction two fresh opposite renders
give a centered difference. The full VJP is checked against all projected
reference weights and by the tangent–adjoint dot product. The NumPy
projection and SciPy calculations use double precision in both runs.

Across both lines the largest L1 weight error was 1.94e−10 in FP64
and 2.00e−7 or less with JAX x64 disabled. Relative spectral L2 errors
against centered differences stayed below 1.5e−6. Uniform JVP versus
edge slope differed by up to 1.74e−6 before projection. Only 0.391
and 0.375 of the signed weight lay in cells crossed by the central ray.
There were 13 negative-field voxels with nonzero weight in each case.
Their presence is known from the input, not inferred from either fit.

A useful next comparison is the noise-scaled difference of the two
response maps at a common resolved beam, including correlated errors
between windows. Nearly coincident fitted values alone cannot measure
how much independent spatial information a second transition adds.
