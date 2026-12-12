# Low-level transport API

English · [简体中文](transport.zh-CN.md)

The functions below are available from `jaxpolrt`. They accept continuous model arrays with a fixed ray geometry. The forward guide covers physical models, array formats and settings for a complete scene. [Forward workflow](forward.md) · [Formulas and references](references/README.md)

## Units and numerical design

The workflow uses SI at its interfaces and defaults to FP64. For radio line profiles, compute the Doppler detuning in velocity or native frequency offsets before adding the carrier, then divide by the line width. Absolute channel frequencies still set the Planck intensity and are recorded in the outputs. The transport uses dimensionless optical depths, stable thin-cell absorptance from `expm1`, and analytic limits where polarized modes coincide. See the array and observer conventions for the ordering and sign used by the camera. [Forward conventions](forward.md#observer-convention) · [Scattering numerical design](scattering_scalability.md)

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

LTE dust and Zeeman transfer with zero dispersion use the analytic dichroic cell solution. The two coupled modes $I\pm P_\parallel$ have optical depths $(\eta_I\pm|\boldsymbol\eta_P|)ds$, and perpendicular polarization attenuates by $\exp(-\eta_I ds)$. The dispersive LTE Zeeman path uses the homogeneous-cell Jones operator. `formal_solve` handles independently prescribed emission, absorption and dispersion. [Performance and gradient agreement](../benchmarks/milestones.md#transport-performance) · [Dispersive CN case](../benchmarks/milestones.md#anomalous-cn-zeeman-transfer)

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

For finite depth, `thermal_dust_coefficients(...)` returns the LTE Stokes propagation matrix and emissivity. It evaluates the opacity independently of temperature, so a cold foreground still absorbs. `render_thermal_dust(frequency_hz, temperature_k, density, kappa_i, kappa_p, magnetic_field, ds, alignment=1.0, *, stokes_in=None)` propagates those coefficients along the last sample axis. Order cells from the far boundary toward the observer and use leading axes for image positions or frequency. For example, shape frequency as `(n_freq, 1, 1, 1)` and density as `(nx, ny, nz)` to obtain `(n_freq, nx, ny, 4)` intensities. The model includes thermal emission and dichroic absorption with zero scattering and dispersion.

## Zeeman line transfer

For transfer through dust at the same frequencies, set the line-window mass opacities in the forward configuration. The combined model propagates full Stokes and directly computes contrast relative to the incident background. [Joint line and dust configuration](forward.md#line-and-dust-transfer-at-the-same-frequencies)

`zeeman_triplet_coefficients(frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field, zeeman_coefficient, temperature_k, *, detuning_hz=None)` constructs a normal Zeeman triplet using the unshifted π profile and the two σ profiles at detunings $\nu-\nu_c\pm C_Z|\mathbf B|$. It combines the profiles using the field orientation to obtain the four extinction coefficients. The zero-field frequency-integrated extinction is in Hz m⁻¹. The LTE emissivity is $\mathbf j_\nu=B_\nu(T)\,\mathbf K_{\nu,:,I}$ and the temperature and integrated extinction are prescribed for each cell. This model uses Gaussian profiles with dichroism and zero magneto-optical dispersion.

`render_zeeman_triplet(frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field, zeeman_coefficient, temperature_k, ds, *, stokes_in=None, detuning_hz=None)` propagates the finite-depth IQUV solution. Order cells from the background toward the observer along the last sample axis, supply path lengths in metres, and broadcast a boundary Stokes vector over the leading sample axes when needed. With frequency shaped `(n_freq, 1, 1, 1)` and density-like fields shaped `(nx, ny, nz)`, the output has shape `(n_freq, nx, ny, 4)`. For narrow lines, pass `center_hz=None` and `detuning_hz` computed from native channel and Doppler offsets. The LTE source uses the absolute `frequency_hz`. The array and CLI forward workflows use this relative coordinate internally and default to FP64.

The built-in triplet kernel uses a local frame where light propagates along $+z$ toward the observer. Its formula uses local $B_z$. When calling it directly, negate a signed Zeeman coefficient defined using receding-positive $B_\mathrm{LOS}$. The TOML camera handles the frame and sign conversion. [Triplet kernel docstring](../jaxpolrt/zeeman.py#L71) · [Observer convention](forward.md#observer-convention)

### Optically thin weak Zeeman limit

`weak_zeeman_emissivity(frequency_hz, center_hz, sigma_hz, line_emissivity, b_los, zeeman_coefficient, *, detuning_hz=None)` evaluates a Gaussian with velocity-shifted center frequency $\nu_c$ and positive standard deviation $\sigma_\nu$ in Hz. The line-integrated emissivity $j_\mathrm{line}$ is in W m⁻³ sr⁻¹. All arguments broadcast, and the trailing Stokes axis holds emissivity per Hz. When passing the detuning directly, set `center_hz=None`. The absolute `frequency_hz` may also be `None` in that mode.

$$
\phi(\nu) = \frac{\exp[-(\nu-\nu_c)^2/(2\sigma_\nu^2)]}{\sqrt{2\pi}\,\sigma_\nu}, \qquad
j_I = j_\mathrm{line}\,\phi(\nu), \qquad
j_V = C_Z B_\mathrm{LOS}\,\frac{\partial j_I}{\partial \nu}.
$$

Here $j_Q=j_U=0$ and positive $B_\mathrm{LOS}$ points away from the observer, as does positive $v_\mathrm{receding}$. With `observation.los_axis="+z"`, depth increases along the world $+z$ axis and $B_\mathrm{LOS}=B_z$, $v_\mathrm{receding}=v_z$. Supply the signed coefficient $C_Z$ for that convention and compute $\nu_c=\nu_0(1-v_\mathrm{receding}/c)$ for nonrelativistic velocities. [Observer convention](forward.md#observer-convention)

Use the weak-splitting model when $|C_Z B_\mathrm{LOS}|\ll \sigma_\nu$. The first-order $j_V/j_I$ grows in the far wings despite the Gaussian suppression, so the approximation is most meaningful across the part of the line with appreciable signal. Apply the same optically thin integration along depth to map emissivity shaped `(n_freq, nx, ny, nz, 4)` to intensity shaped `(n_freq, nx, ny, 4)`.

## Molecular OH Zeeman transfer

`lte_line_integrated_extinction(...)` uses molecule number density, LTE level weights and energies, rest frequency and Einstein A to compute integrated extinction in Hz/m. `gaussian_doppler_offsets(...)` gives the line-center offset from rest and the Gaussian width in Hz, using positive velocity toward the observer and thermal plus microturbulent broadening. `gaussian_doppler_parameters(...)` gives the absolute center when needed. The two OH main lines have equal upper and lower Landé factors within each transition, so each line's magnetic components group into three distinct frequency profiles for isotropic sublevel populations.

## Overlapping CN Zeeman lines and dispersion

`zeeman_pattern_coefficients(...)` returns LTE propagation matrices and emissivities for any linear-Zeeman pattern with an even π group and mirrored σ groups. Supply signed frequency shifts in Hz/T and unit-sum component weights for each of the three groups. Centers or supplied detunings, Gaussian widths, extinctions and Lorentz half widths share a final line axis. `render_zeeman_pattern(...)` adds the overlapping coefficients within each cell and propagates the resulting full Stokes spectrum. `voigt_line_profile(...)` returns normalized absorption in its real part and dispersion in its imaginary part.

For non-LTE polarized lines, choose `zeeman_populations` or `zeeman_escape_probability` in a named TOML line group. The latter can use the propagated continuum in the local rate balance. `zeeman_population_pattern_coefficients(...)` exposes the independent spontaneous emissivity and propagation matrix to JAX callers. [OH and CN TOML examples](forward.md#non-lte-polarized-spectra)

## Local non-LTE excitation and scalar line transfer

`downward_collision_rates(...)` interpolates tabulated de-excitation rates for one collision partner. `solve_escape_probability(...)` solves local multilevel statistical equilibrium with collisions and trapping over a supplied velocity-coherent length. It accepts a blackbody bath or transition-resolved photon occupations. It returns level fractions and a convergence flag for each cell and differentiates the converged equations implicitly.

`population_line_coefficients(...)` computes the frequency-integrated scalar absorption and spontaneous emissivity from either solved or externally supplied level populations in m⁻³. `render_gaussian_spectrum(...)` propagates these coefficients with Doppler shifts and a boundary intensity. Provide channels and line centers as Hz offsets from the same reference frequency to retain narrow profile structure. It batches the frequency axis and recomputes each block in the reverse pass.

## Rayleigh source from prescribed illumination

`rayleigh_scattering_emissivity(incident_direction, incident_intensity, solid_angle_weights, scattering_coefficient)` integrates unpolarized incident intensities over angles to obtain the local IQUV source toward $+z$. Supply unit photon propagation vectors with a trailing `(n_directions, 3)` shape, solid-angle weights in sr and a scattering coefficient in m⁻¹. Add the result to the other local emissivities and prescribe the total extinction for the outgoing ray. This is a scattering source for known illumination, with the radiation field held fixed in that forward calculation. [Analytic Rayleigh benchmark](../benchmarks/milestones.md#prescribed-rayleigh-scattering)

## Self-consistent Rayleigh scattering in a slab

`solve_rayleigh_slab(mu, weights, ds, absorption, scattering, thermal_intensity, ...)` solves for the incident angular field and the emergent polarized radiation in a plane-parallel slab. The absorption and scattering coefficients are in m⁻¹ and `ds` is in metres. Supply nonzero angular ordinates and weights for integration over $\mu$ on $[-1,1]$, such as an even-order Gauss–Legendre rule. The solver includes thermal emission and repeated Rayleigh scattering. It returns emergent Stokes $I,Q$ in ordinate order and the residual of the angular solve. Positive $Q$ is polarized in the ray's meridian plane. The field and boundaries have axial symmetry, which sets $U=V=0$. The linear solve supports implicit JVPs and VJPs. [Analytic and RADMC-3D slab benchmarks](../benchmarks/milestones.md#self-consistent-rayleigh-slab)

## Rayleigh scattering on a Cartesian grid

Use `cell_center_ray_paths(shape, cell_size, directions)` to prepare the paths for angular transport. `trace_cartesian_rays(shape, cell_size, origins, directions)` prepares observer rays in the same grid. The paths use flat C-order XYZ indices and metre lengths from near to far. Both routines support selected periodic axes and otherwise trace to open boundaries. Build the static geometry once and pass its arrays into the JAX solve.

`solve_rayleigh_cartesian(absorption, scattering, thermal_intensity, directions, weights, paths)` solves for six global coherency moments per voxel. Material fields are broadcastable XYZ arrays, and the angular ordinates are unit vectors with solid-angle weights in sr. The model uses coherent Rayleigh scattering, isotropic thermal emission and scalar extinction. It accepts vacuum or direction-dependent boundaries and direct illumination from stars. `render_rayleigh_cartesian(absorption, scattering, thermal_intensity, moments, direction, paths)` returns IQUV for observer rays through the computed field, with +Q along projected +x. The solve and render support JVPs and VJPs with respect to the material and illumination fields at fixed geometry. [Illumination sources](forward.md#illumination-sources)

## Optional array post-processing

For a Stokes cube of shape `(n_freq, nx, ny, 4)`, `gaussian_beam_kernel(...)` samples a unit-sum elliptical beam on the image grid, with its angle measured from +x toward +y. `convolve_stokes_beam(stokes, kernel)` convolves each Stokes map with zero intensity outside the supplied image. `spectral_channel_weights(model_edges_hz, channel_edges_hz)` integrates a piecewise-constant native spectrum over the full width of each receiver channel. `apply_spectral_channels(spectra, weights)` averages along the leading frequency axis and accepts both real intensities and complex visibilities.

`baselines_in_wavelengths(baselines_m, frequency_hz)` returns frequency-dependent `(u, v, w)` coordinates. `sample_stokes_visibilities(stokes, l, m, uvw_wavelengths, solid_angle_sr, primary_beam=...)` integrates the sky with the scalar primary power beam, pixel solid angles and the full noncoplanar phase. It returns `(n_freq, n_baselines, 4)` complex Stokes flux densities in W m⁻² Hz⁻¹ for SI input intensities. Apply the spectral response to the complex native visibilities to retain bandwidth smearing. The image-domain Gaussian convolution is a separate observable.
