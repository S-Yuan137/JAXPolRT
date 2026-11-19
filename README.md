# JAXPolRT

JAXPolRT is a differentiable polarized radiative transfer prototype for astrophysics. It provides optically thin thermal dust and weak Zeeman emission models for Cartesian grids, plus a full-Stokes formal solver for rays with prescribed coefficients.

## Install and run

Use Python 3.10 or later. JAX's 64-bit mode is useful for numerical checks and for small emissivities and gradients in SI units.

```sh
python -m pip install -e '.[test]'
JAX_ENABLE_X64=1 python examples/molecular_cloud.py
JAX_ENABLE_X64=1 python -m pytest
```

The example synthesizes a continuum Stokes map and a Zeeman spectral cube from the same grid. It differentiates the continuum Stokes $I$ with respect to a density scale and the line Stokes $V$ with respect to a line-of-sight field scale.

## Optically thin thermal dust

`thermal_dust_emissivity(frequency_hz, temperature_k, density, kappa_i, kappa_p, magnetic_field, alignment=1.0)` takes density in kg m⁻³, mass opacities in m² kg⁻¹ and alignment as a dimensionless factor. The magnetic field has a final axis `(Bx, By, Bz)`, with all components in the same units. The remaining axes broadcast together and the output has a final axis `(I, Q, U, V)`. `planck_nu` returns SI specific intensity in W m⁻² Hz⁻¹ sr⁻¹, and the local emissivity has an additional inverse-length factor.

Use a right-handed $(x,y,z)$ frame with propagation along $+z$ and positive $Q$ along $x$. With $\rho$ the density, $B_\nu(T)$ the Planck function and $f$ the alignment factor, the model is

$$
j_I = \rho \kappa_I B_\nu(T), \qquad
j_Q + i j_U = -\rho \kappa_P B_\nu(T) f \frac{(B_x+iB_y)^2}{B_x^2+B_y^2+B_z^2}, \qquad
j_V = 0.
$$

For positive $\kappa_P f$, the electric-vector orientation is perpendicular to the projected magnetic field. A zero field gives unpolarized emission. At fixed alignment, a uniform rescaling or reversal of a nonzero field leaves the emission unchanged.

`integrate_optically_thin(emissivity, ds, axis=-2)` sums emissivity times path length in metres along the chosen spatial axis. Path lengths broadcast to `emissivity.shape[:-1]`. For emissivity shaped `(nx, ny, nz, 4)`, pass `ds` shaped `(nz,)` for a shared depth grid and get a map shaped `(nx, ny, 4)`. Under JIT, keep `axis` static. This integral assumes negligible optical depth and scattering and zero incident intensity.

## Optically thin weak Zeeman emission

`weak_zeeman_emissivity(frequency_hz, center_hz, sigma_hz, line_emissivity, b_los, zeeman_coefficient)` evaluates a Gaussian with velocity-shifted center frequency $\nu_c$ and positive standard deviation $\sigma_\nu$ in Hz. The line-integrated emissivity $j_\mathrm{line}$ is in W m⁻³ sr⁻¹. All arguments broadcast, and the trailing Stokes axis holds emissivity per Hz.

$$
\phi(\nu) = \frac{\exp[-(\nu-\nu_c)^2/(2\sigma_\nu^2)]}{\sqrt{2\pi}\,\sigma_\nu}, \qquad
j_I = j_\mathrm{line}\,\phi(\nu), \qquad
j_V = C_Z B_\mathrm{LOS}\,\frac{\partial j_I}{\partial \nu}.
$$

Here $j_Q=j_U=0$ and positive $B_\mathrm{LOS}$ points toward the observer along $+z$. Supply the signed coefficient $C_Z$ in Hz per unit of magnetic field to match your line and circular-polarization convention. The example uses synthetic line parameters and computes $\nu_c=\nu_0(1-v_\mathrm{receding}/c)$ for nonrelativistic velocities.

Use the weak-splitting model when $|C_Z B_\mathrm{LOS}|\ll \sigma_\nu$. The first-order $j_V/j_I$ grows in the far wings despite the Gaussian suppression, so the approximation is most meaningful across the part of the line with appreciable signal. Apply the same optically thin integration along depth to map emissivity shaped `(n_freq, nx, ny, nz, 4)` to intensity shaped `(n_freq, nx, ny, 4)`.

## Full-Stokes propagation

`propagate_cell(K, j, ds, stokes_in)` solves $d\mathbf{S}/ds=\mathbf{j}-\mathbf{K}\mathbf{S}$ for constant coefficients within one segment. It applies a $5\times 5$ augmented matrix exponential, which also handles zero or singular $\mathbf{K}$. Use consistent length units for $ds$, inverse-length units for $\mathbf{K}$ and intensity per unit length for $\mathbf{j}$. `propagation_matrix(eta, rho)` builds $\mathbf{K}$ from extinction and dichroism `eta = (eta_I, eta_Q, eta_U, eta_V)` and dispersion `rho = (rho_Q, rho_U, rho_V)`.

```python
import jax.numpy as jnp
from jaxpolrt import formal_solve

K = jnp.broadcast_to(0.4 * jnp.eye(4), (2, 4, 4))
j = jnp.array([[1.0, -0.1, 0.0, 0.0], [1.0, 0.0, 0.1, 0.0]])
ds = jnp.array([0.3, 0.7])
stokes_out = formal_solve(K, j, ds, jnp.zeros(4))
```

List segments in propagation order from background to observer. For a single ray with $n$ segments, the shapes are `K[n, 4, 4]`, `j[n, 4]`, `ds[n]` and `stokes_in[4]`. An optional Boolean `valid_mask[n]` makes padded segments optically inactive. Use `jax.vmap` across rays or frequencies. The solver supports JAX JIT and automatic differentiation.

For a passive reference-axis rotation by `angle` radians from $x$ toward $y$, `rotate_stokes` multiplies $Q+iU$ by $e^{-2i\,\mathrm{angle}}$ and preserves $I$ and $V$. The formal solver uses the supplied Stokes $V$ convention. Specify the handedness when comparing circular polarization coefficients with another code.

Validation so far uses analytic solutions, numerical gradient checks and the synthetic example. Comparison with independent radiative transfer codes and real MHD cubes is future work.
