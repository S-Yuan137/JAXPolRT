# Spectra from shared populations

Use `render_population_spectrum` in Python with JAX x64 enabled. One
[shared solve](shared_spectrum.md) supplies every receiver window and
pixel. The camera evaluates the physical profiles at each requested
frequency, adds all supplied lines and dust **before** crossing each
cell, and returns two (frequency, 4) arrays in W m⁻² Hz⁻¹ sr⁻¹.
The first is absolute IQUV. The second subtracts a dust-only sightline
with the same unpolarized boundary. Absorption can give negative contrast.

## Scalar excitation with optional Zeeman splitting

From the checkout use the pinned OH data in [the setup](shared_spectrum.md#reproduce-on-cpu).
This example observes the 119 μm blend around LAMDA IDs 5 and 7.
The [complete script](../benchmarks/oh_camera.py) also uses the same
24-level solution for all four 18 cm lines and polarized main lines.

```python
from pathlib import Path
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from scipy.constants import c
from benchmarks.oh_fir import model, blackbody
from jaxpolrt import (apply_spectral_channels, render_population_spectrum,
                      spectral_channel_weights, trace_cartesian_rays)

column, length, sigma = 1e16, 1e15, 1000.
gas, solve = model(Path("/tmp/oh.dat"), cells=2, order=6, sigma=sigma)
result = solve(column, .02, .06, 0.)
assert result.converged
basis = np.eye(3)
chord = trace_cartesian_rays((1, 1, 2), [length, length, length/2],
                             [.5*length, .5*length, length], basis[2])
center = gas.frequency_hz[4]
edges = np.linspace(-4000., 6000., 401)*center/c
nodes = center+(edges[1:]+edges[:-1])/2
scale = (nodes/(c/160e-6))**2
absolute, contrast = render_population_spectrum(
    result, chord, basis, nodes, column/length, sigma,
    gas.frequency_hz, gas.einstein_a_s, levels=(gas.weights, gas.upper, gas.lower),
    background_temperature_k=2.73, external_intensity=.02*scale*blackbody(nodes, 15.),
    dust_absorption_m_inv=.06*scale/length, dust_temperature_k=15.)
receiver = apply_spectral_channels(contrast, spectral_channel_weights(edges, edges[::20]))
```

For a Zeeman window select matching rest frequencies, A values and
endpoints, retaining the full level weights. Pass
`zeeman=(world_field_T, component_shifts_hz_t, component_weights)`.
The last two arrays have shape (lines, 3, components) in the anomalous
catalog convention. Supply all contributing patterns. The pinned OH
file covers only IDs 2 and 3. This camera includes Doppler absorption,
emission and dispersion with zero Lorentz damping. Excitation remains
unsplit with statistical magnetic populations.

## Polarized rotational excitation

For [CO](rotor.md#from-rates-to-spectra) replace `levels` and `zeeman`
with `dipole_axis=field` from the solve. Pass the original rotational
frequencies and Einstein coefficients. The camera uses the grouped
sublevel densities, transforms every axis to one observer frame and
propagates through ordered cells. This mode has no resolved splitting
or circular polarization. See [the moving CATS example](../benchmarks/rotor_cloud.py).

## Sampling and limits

- Pass one near-first ray from `trace_cartesian_rays`. Use the same
  right-handed orthonormal basis for tracing and rendering. Rows are
  sky x (positive Q), sky y and photon direction in world coordinates.
  Use `jax.vmap` over rays for an image. Keep the geometry fixed when
  differentiating physical inputs.
- Reuse the physical fields, transition order and boundary laws of the
  solve. Its result stores fractions and diagnostics, not the original
  scene. A failed or inverted solve gives NaNs. The camera cannot detect
  every mismatch between two valid inputs. Positive LOS velocity shifts
  the line to higher frequency. Supply XYZ velocity vectors in m/s or
  a scalar along world z. Include any projected unresolved variance in
  the LOS width exactly once.
- Evaluate the incident intensity along this ray at **camera** frequencies.
  It adds to the blackbody bath. Scalar absorption in m⁻¹ broadcasts
  to XYZ plus frequency and dust temperature in K to XYZ. The contrast
  calculation shifts both solutions by the incident intensity. Extremely
  weak I on a bright emitting continuum can still lose digits.
- Camera normalizations use the full Gaussian on the real frequency
  axis. Truncating a window does not redistribute its missing wings.
  Resolve the profiles before averaging into channels. Convert each
  node to Rayleigh–Jeans K with c²/(2kν²) before averaging if desired.
  Average signed Stokes components before taking polarization ratios.

## CPU checks

Run `python -m benchmarks.oh_camera /tmp/oh.dat /tmp/split.dat` and
`python -m pytest -q tests/test_population_camera.py`. The two equal
OH layers use the parameters above. A separate SciPy nonlinear rate
solve and homogeneous transfer across all 95 transitions give a maximum
contrast discrepancy below 9.3e−13 of peak in the 119 μm window.
Averaging 5, 10 and 20 samples per 500 m/s channel changes the spectrum
by 2.84e−4 then 7.10e−5 of peak. At fixed populations, adding separately
propagated line contrasts biases the result by 6.65e−4 of peak.

Over ±4.25 km/s the four integrated 18 cm contrasts are 0.335, 1.684,
2.737 and 0.306 mK km/s in increasing frequency order. With (1,2,4) nT
the two main lines reach |V| of 4.70 and 4.58 μK. The signed 17-channel
Stokes spectra agree with independent complex dipoles, SciPy wofz and
affine matrix exponentials within 2.4e−14 K in I and 1e−16 K in V.
At ten times the column, IDs 1 and 8 invert and the solution is rejected.

Additional tests compare a moving two-layer blend to independent
ordered transfer and finite differences while varying dust and velocity.
A rotating CO field tests the complete excitation-to-U/I derivative
and a 45° basis rotation. On the [CATS crop](rotor.md#small-mhd-illustration)
the 99-node spectra agree within 1.4e−15 of I with separately assembled
profiles and SciPy exponentials using the same frozen line coefficients.
These are discrete CPU checks. They do not establish spatial convergence.
