# An emitting OH line can fit the opposite polarity with a small residual

[Driver](oh_foreground.py) · [Pinned POLARIS files](oh_pair.md) · [Response weights](zeeman_weights.md)

The cold and warm parcels both have positive receding fields (+5 and
+1 μG). Against a 14 K continuum the net line emits. A joint leakage
and slope fit gives **−5.080 and −5.125 μG**, with fractional V residuals
0.46% and 0.84%. The forward sign is checked by setting both fields to
+1 μG, reversing them, and removing them. This is a synthetic LTE
counterexample to interpreting the fitted sign as the sign of the gas.

## Reproduce with an installed wheel

Use a fresh environment with the [benchmark dependencies and two pinned
OH files](oh_pair.md). From the checkout, replace OH_DIR below. Only the
benchmark imports need the checkout. The shell prints the installed
module location. The driver invokes the CLI in each output
directory. Use new directories on reruns.

```sh
set -e
python -m pip install '.[test,prototype]'
export JAX_PLATFORMS=cpu OPENBLAS_NUM_THREADS=1
gas=$(realpath OH_DIR)
work=$(mktemp -d)
cp -r benchmarks "$work/"
cd "$work"
python -c 'import jaxpolrt; print(jaxpolrt.__file__)'
for x in 1 0; do
    PYTHONPATH=. JAX_ENABLE_X64=$x python benchmarks/oh_foreground.py "$gas" "case$x"
done
```

Each case writes cloud.npz plus bands.toml and edges.toml. Both run
through `jaxpolrt forward --config FILE` and write their own NPZ. Use
`line_oh1665_receiver_iquv` in bands.npz and the beam intensity in
`line_oh1665_beam_iquv` in edges.npz, likewise for oh1667. Both are
direct contrast relative to the incident spectrum. Divide successive
edge I differences by **signed** differences of
`line_<name>_frequency_offset_hz` to supply `derivative_template`.
The CLI test fits the saved arrays with the public Python function
and compares to the traced Python path. Edge intensities are extra
model evaluations unavailable from the 25 channel means alone.

## Physical construction

Use a 3 × 3 × 2 grid with 10¹⁴ m cells. Looking along +z, z index 0
is nearest the observer. Each layer uses a positive optical depth, LTE
Planck source, and OH/H₂ = 10⁻⁸. The unpolarized incident spectrum is
a blackbody boundary with 14 K temperature. The level fractions are
normalized over 24 levels with the catalog energies and degeneracies.
The stimulated emission factor uses the listed line frequency. No
population inversion, fitted rates or polarized excitation are required.
This specifies LTE, without establishing that collisions maintain it in
an actual cloud. The fields describe separate ray segments, without
constructing a global MHD equilibrium.

| quantity | foreground | rear |
|---|---:|---:|
| temperature, K | 8 | 24 |
| H₂ number density, cm⁻³ | 56,500 | 171,000 |
| OH column, m⁻² | 5.65 × 10¹⁶ | 1.71 × 10¹⁷ |
| micro σ, m/s | 242.048 | 225.304 |
| peak τ, 1665 | .002772 | .002768 |
| peak τ, 1667 | .004994 | .004988 |

The named NPZ micro widths override the scalar fallback and give
250 m/s total σ including thermal broadening. Along y the sightlines
have velocities −80, 0, +80 m/s, initially shared by both layers.
The central pixel uses a 20″ circular Gaussian sampled at 10″ pitch
with half width one. The explicitly truncated kernel has marginal
weights (¼, ½, ¼). Native polarized transfer with natural damping and
dispersion precedes the receiver. Use GL8 within 100 m/s bins spanning
±1250 m/s and a second uniform grid of all 26 edges.

For longitudinal B the equal-Landé main lines reduce to circular modes.
The checked component strengths sum to one per group. IDs 2 and 3
have rest frequencies 1665.402 and 1667.359 MHz and Einstein A
7.070 and 7.663 × 10⁻¹¹ s⁻¹ respectively. Use C = 1.63517 and
0.98110 Hz/μG respectively. The independent SciPy calculation evaluates
Voigt optical depths at detuning ν₀(vgas−vchannel)/c ± CB. Starting
from zero contrast, update each mode far to near with
Δ ← Δ + (Bν(T) − Bν(Tbg) − Δ)(1−exp(−τ)). Half the sum and difference
give I contrast and V. Compare native samples at identical nodes,
receiver means against GL32, and the public fit against double
precision least squares. Q and U vanish for this geometry.

## Why the sign changes

For similar thin profiles, the approximate brightness weights in
Rayleigh–Jeans units are −6τ and +10τ, so the effective field tends
to (−6 × 5 + 10 × 1)/(−6 + 10) = −5 μG. Absorption has the larger
field. Both layers contribute the same spectral shape to first order,
so a single derivative can fit well even with this sign. The actual
finite-field fit uses full Planck functions and ordered propagation.

| control | 1665 / 1667 fitted μG | residual RMS / V RMS, % |
|---|---|---|
| base | −5.080 / −5.125 | .46 / .84 |
| exchange entire layers | −4.986 / −4.955 | .28 / .50 |
| background only to 2.725 K | +1.793 / +1.790 | .063 / .114 |
| shift cold gas +50 m/s | −3.656 / −3.680 | 49.6 / 49.7 |
| 100× abundance stress | −11.707 / +4.357 | 66.5 / 97.5 |
| same stress, exchange layers | −2.729 / −1.835 | 22.9 / 38.0 |

The high-column stress illustrates order dependence and a conspicuous
fit failure. For the low-residual base, central beam I peaks at 10.62
and 19.02 mK, V peaks at only 36.4 and 39.4 μK, and residual RMS is
about 0.086 and 0.169 μK (RJ equivalents at the rest frequencies).
No noise, calibration or detectability assumption is implicit.

## Observable gradients and boundary precedence

Differentiate both renders, including the edge template, with a
separate JVP for each input and a VJP of 0.7 times the first fitted
field minus 0.2 times the second. Fresh centered differences recompute
both the production outputs and the independent SciPy reference.
At the base point the FP64 fitted-field slopes in μG per input unit are:

| input | 1665 | 1667 |
|---|---:|---:|
| cold field (μG) | −1.520 | −1.531 |
| warm field (μG) | +2.520 | +2.531 |
| cold temperature (K), micro width fixed | +4.547 | +4.595 |
| log abundance, both layers | −.0593 | −.1077 |
| blackbody temperature (K) | −4.076 | −4.116 |

At zero field the response to a common +1 μG perturbation is unity
in both lines within 10⁻⁶. At equal velocities the cold velocity
slope is only about 2.1 × 10⁻⁷ μG per m/s. FP32 differencing can
even change its sign. After a +50 m/s offset the slopes become
+.04655 and +.04715, and both precision modes agree with the
independent slopes to within 10⁻⁴ relative. For magnetic derivatives
the weak second-order change of I also gives unreliable FP32 FD
(up to 24% error). The JVP of the receiver spectra against the
double-precision reference FD stays within 1.2 × 10⁻⁵ of each
derivative peak across all six directions, including I. For native,
channel, edge and fit values the maximum relative error across cases
was below 2.8 × 10⁻⁵ in FP32 and 4.5 × 10⁻¹¹ in FP64.

The driver also replays the CLI's sampled 1665 boundary as a named
scene field. This overrides the scalar background. Changing the scalar
then gives exactly zero camera response, as required for this LTE case.
Supplying the physical Planck slope through the array instead matches
a fresh blackbody FD to within 4.6 × 10⁻⁵ in FP32. To vary a continuum
in synthetic observations, vary the **active** boundary and regenerate
it at each grid's frequencies. Do not assume a fixed boundary array
tracks a changed configuration temperature.
