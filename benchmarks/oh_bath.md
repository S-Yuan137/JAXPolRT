# Which background changes the OH populations?

[Driver](oh_bath.py) · [Forward input rules](../docs/forward.md#non-lte-polarized-spectra)

Use the [pinned CoreFinder scene and OH files](core_joint_camera.md).
Install the wheel into a clean environment with the benchmark dependencies.
Start in the checkout. Each output directory must be new.

```sh
set -e
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
python -m pip install '.[test,prototype]'
PYTHONPATH=. JAX_ENABLE_X64=1 python benchmarks/core_joint_camera.py OH_DIR core_snap042id001.pickle scene --prepare-only
scene=$(realpath scene)
work=$(mktemp -d)
cp -r benchmarks "$work/"
cd "$work"
for x in 1 0; do
    PYTHONPATH=. JAX_ENABLE_X64=$x python benchmarks/oh_bath.py "$scene" "case$x"
done
```

The driver writes TOML and NPZ inputs, runs the installed CLI and
checks its products against differentiated Python calls. The 2×2×4
central crop retains the simulated density, velocity and vector field.
Use 18 K gas, 70 m/s micro width, OH/H₂ = 10⁻⁷, para/ortho = 95:5
and 0.005 pc escape length. The +z camera uses GL8 in five bins with
edges −850, −350, −100, 100, 350, 850 m/s. No beam is applied.

* **thermal** uses a 10 K blackbody bath for both windows. Only 1667
  also uses it for incident Stokes. At 1665 the camera sees a supplied
  40×4 spectrum with a tilted 7 K continuum, Q/I = .02, U/I = −.01
  and sign-changing V. Its polarization never enters the rate balance.
* **explicit** keeps the camera backgrounds fixed. Supply a 10 K Planck
  spectrum with a 0.5–2% depth-dependent excess in gas table row 5
  (2.50993544 THz) for the 1665 model, and a 2.725 K Planck spectrum
  for the 1667 model. These are two deliberately different excitation
  hypotheses to test isolation. The fields have shapes (4,14) and
  (14,), broadcast over the world grid. Giving just two intensities
  for the camera lines or a negative intensity is rejected by the CLI.

Both modes solve eight scalar levels with all 14 radiative transitions.
The thermal CLI can share identical inputs despite the distinct ray
boundaries. Equal but separately differentiated temperatures remain
independent. Prescribed fields are solved separately. The driver
checks both directions of this distinction. Matching both prescribed
fields to a common Planck bath reproduces the thermal case. Changing
one window's bath leaves the other window unchanged.

At 10 K, varying the 1665 thermal temperature changes fractions by up
to 1.55 × 10⁻⁵ per K while its incident Stokes derivative is exactly
zero. Scaling the polarized ray to zero leaves every fraction,
convergence flag and balance residual unchanged. With prescribed
excitation, varying the scalar temperature changes only the 1667 ray.
Changing the fractional amplitude of row 5 alone affects the 1665
populations and camera spectrum, with zero incident derivative.
This tests coupling through unobserved levels in a local scalar model,
without solving for polarized excitation.

Independent SciPy balance roots check all 16 cells and nonnegative
optical depths. An ordered 5×5 exponential at every native node checks
receiver contrast IQUV for pixel (0,0), including propagation of the
polarized input. Centered differences re-solve both steps at ±10⁻⁴
in each parameter's units. The adjoint probe combines level fractions
with a signed seeded receiver contraction. Comparisons of equivalent
bath specifications also cover 2.725, 1 and 0 K and tied derivatives
at 10 and 0 K. At 1 K the FIR Planck intensity is below FP32 range.
Only the total response is compared there.

On CPU, both base configurations converged in every cell and window.
Maximum component peak-relative receiver error against SciPy was
below 2.1 × 10⁻¹⁰ (FP64) and 1.2 × 10⁻⁴ (x64 disabled). For receiver
JVPs against fresh SciPy differences the maxima were 1.5 × 10⁻⁵ and
1.94 × 10⁻³ or less respectively. The latter occurred in V when
changing only the thermal 1665 bath. At 10 K the tied temperature
derivatives for the two equivalent specifications differed by 0.1323%
in FP32 population L2 norm and 0.00371% in receiver L2 norm. Use
FP64 for small differential excitation signals.
