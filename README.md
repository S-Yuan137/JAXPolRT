# JAXPolRT

English · [简体中文](README.zh-CN.md)

[Independent scientific review](docs/scientific_review.md) · [Derivative audit](docs/audit_derivatives.md) · [POLARIS opacity normalization](docs/polaris_normalization.md)

JAXPolRT is a differentiable polarized radiative transfer prototype for astrophysics. It provides finite-depth thermal dust and Zeeman line transfer, including overlapping anomalous Zeeman components and magneto-optical dispersion. Scalar and Zeeman line cameras accept supplied, locally solved or three-dimensional non-local molecular populations. The package also provides multiple scattering with Rayleigh, tabulated Mueller and aligned electric-dipole optical models, and a full-Stokes formal solver for prescribed coefficients. Observation operators turn Stokes spectral cubes into beam-convolved images and complex interferometric visibilities.

[Tutorials by module](docs/tutorials/README.md) · [Forward workflow](docs/forward.md) · [Numerical design](docs/milestones.md#numerical-design) · [Forward roadmap](docs/milestones.md#forward-roadmap) · [Milestones](docs/milestones.md)

[Three-view CATS example](#three-views-of-a-molecular-cloud) · [Anomalous CN example](#overlapping-cn-zeeman-lines-and-dispersion) · [Molecular OH example](#molecular-oh-zeeman-transfer) · [Non-LTE CO example](#non-lte-co-excitation-and-imaging) · [Gaussian dust cylinder](#rayleigh-scattering-on-a-cartesian-grid) · [Observation example](#stokes-images-and-interferometric-visibilities) · [Transport performance](docs/milestones.md#transport-performance)

The equilibrium solvers provide non-gray dust temperatures on Cartesian grids and non-local molecular populations in slab or Cartesian geometry. The population solution can feed multiple camera views, with implicit differentiation through the converged excitation. [3D non-local tutorial](docs/tutorials/nonlocal-3d.md) · [Solver reference](docs/nonlocal_cartesian.md)

## Install and run

Version 0.1.0 is the first research prototype baseline. Use Python 3.12 or later with JAX 0.12.1. The forward workflow defaults to FP64 and keeps SI at its array and file interfaces. The CATS and CoreFinder tutorials run from a checkout. [Package metadata](pyproject.toml) · [Example datasets](examples/data/README.md) · [Release and PyPI setup](docs/releasing.md)

```sh
python -m pip install -e '.[test]'
JAX_ENABLE_X64=1 python examples/molecular_cloud.py
JAX_ENABLE_X64=1 python -m pytest
```

The introductory optically thin example synthesizes a continuum Stokes map and a Zeeman spectral cube from the same grid. It differentiates the continuum Stokes $I$ with respect to a density scale and the line Stokes $V$ with respect to a line-of-sight field scale.

For user-supplied data, the forward workflow accepts SI NumPy or JAX arrays, SI NPZ files and CoreFinder CoreCube pickles. The same Python and CLI configuration selects thermal dust, catalog-backed scalar lines, normal Zeeman triplets and overlapping Zeeman lines. It supports multiple axis-aligned views or an oblique orthographic view with optional exact column density, beam and spectral response. JAX arrays are the primary products. CLI archives record named axes, units, camera bases and the resolved configuration. Positive line-of-sight velocity and magnetic field point away from the observer. [Forward documentation](docs/forward.md) · [Multi-line example](examples/multiline_forward.toml)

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

For transfer through dust at the same frequencies, set the line-window mass opacities in the forward configuration. The combined model propagates full Stokes and directly computes contrast relative to the incident background. [Joint line and dust configuration](docs/forward.md#line-and-dust-transfer-at-the-same-frequencies)

`zeeman_triplet_coefficients(frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field, zeeman_coefficient, temperature_k)` constructs a normal Zeeman triplet using the unshifted π profile and the two σ profiles at detunings $\nu-\nu_c\pm C_Z|\mathbf B|$. It combines the profiles using the field orientation to obtain the four extinction coefficients. The zero-field frequency-integrated extinction is in Hz m⁻¹. The LTE emissivity is $\mathbf j_\nu=B_\nu(T)\,\mathbf K_{\nu,:,I}$ and the temperature and integrated extinction are prescribed for each cell. This model uses Gaussian profiles with dichroism and zero magneto-optical dispersion.

`render_zeeman_triplet(frequency_hz, center_hz, sigma_hz, integrated_extinction, magnetic_field, zeeman_coefficient, temperature_k, ds, *, stokes_in=None, detuning_hz=None)` propagates the finite-depth IQUV solution. Order cells from the background toward the observer along the last sample axis, supply path lengths in metres, and broadcast a boundary Stokes vector over the leading sample axes when needed. With frequency shaped `(n_freq, 1, 1, 1)` and density-like fields shaped `(nx, ny, nz)`, the output has shape `(n_freq, nx, ny, 4)`. For narrow lines, pass `center_hz=None` and `detuning_hz` computed from native channel and Doppler offsets. The LTE source uses the absolute `frequency_hz`. The array and CLI forward workflows use this relative coordinate internally and default to FP64.

### Optically thin weak Zeeman limit

`weak_zeeman_emissivity(frequency_hz, center_hz, sigma_hz, line_emissivity, b_los, zeeman_coefficient)` evaluates a Gaussian with velocity-shifted center frequency $\nu_c$ and positive standard deviation $\sigma_\nu$ in Hz. The line-integrated emissivity $j_\mathrm{line}$ is in W m⁻³ sr⁻¹. All arguments broadcast, and the trailing Stokes axis holds emissivity per Hz.

$$
\phi(\nu) = \frac{\exp[-(\nu-\nu_c)^2/(2\sigma_\nu^2)]}{\sqrt{2\pi}\,\sigma_\nu}, \qquad
j_I = j_\mathrm{line}\,\phi(\nu), \qquad
j_V = C_Z B_\mathrm{LOS}\,\frac{\partial j_I}{\partial \nu}.
$$

Here $j_Q=j_U=0$ and positive $B_\mathrm{LOS}$ points away from the observer, as does positive $v_\mathrm{receding}$. With `observation.los_axis="+z"`, depth increases along the world $+z$ axis and $B_\mathrm{LOS}=B_z$, $v_\mathrm{receding}=v_z$. Supply the signed coefficient $C_Z$ for that convention and compute $\nu_c=\nu_0(1-v_\mathrm{receding}/c)$ for nonrelativistic velocities. [Observer convention](docs/forward.md#observer-convention)

Use the weak-splitting model when $|C_Z B_\mathrm{LOS}|\ll \sigma_\nu$. The first-order $j_V/j_I$ grows in the far wings despite the Gaussian suppression, so the approximation is most meaningful across the part of the line with appreciable signal. Apply the same optically thin integration along depth to map emissivity shaped `(n_freq, nx, ny, nz, 4)` to intensity shaped `(n_freq, nx, ny, 4)`.

## Molecular OH Zeeman transfer

`lte_line_integrated_extinction(...)` uses molecule number density, LTE level weights and energies, rest frequency and Einstein A to compute integrated extinction in Hz/m. `gaussian_doppler_offsets(...)` gives the line-center offset from rest and the Gaussian width in Hz, using positive velocity toward the observer and thermal plus microturbulent broadening. `gaussian_doppler_parameters(...)` gives the absolute center when needed. The two OH main lines have equal upper and lower Landé factors within each transition, so each line's magnetic components group into three distinct frequency profiles for isotropic sublevel populations.

```sh
python -m pip install -e '.[prototype]'
python benchmarks/oh_zeeman.py --gas /path/to/POLARIS/input/gas/oh@hfs.dat \
  --zeeman /path/to/POLARIS/input/gas/oh@hfs_zeeman.dat --output-dir /tmp/jaxpolrt-oh
```

The finite-depth example keeps OH abundance fixed and renders both emission and absorption on the original CATS geometry with assigned gas temperatures. It agrees with a separate dense Stokes calculation and reports line ratios, full-cube differences and physical derivatives. The public OH benchmark uses LTE excitation with scalar Doppler widths and zero magneto-optical dispersion. [OH figure](docs/oh_diagnostics.png) · [Scientific scope and POLARIS comparison](docs/milestones.md#molecular-oh-zeeman-transfer)

## Overlapping CN Zeeman lines and dispersion

`zeeman_pattern_coefficients(...)` returns LTE propagation matrices and emissivities for any linear-Zeeman pattern with an even π group and mirrored σ groups. Supply signed frequency shifts in Hz/T and unit-sum component weights for each of the three groups. Centers or supplied detunings, Gaussian widths, extinctions and Lorentz half widths share a final line axis. `render_zeeman_pattern(...)` adds the overlapping coefficients within each cell and propagates the resulting full Stokes spectrum. `voigt_line_profile(...)` returns normalized absorption in its real part and dispersion in its imaginary part.

```sh
python -m pip install -e '.[prototype]'
python benchmarks/anomalous_cn.py --gas /path/to/POLARIS/input/gas/cn.dat \
  --zeeman /path/to/POLARIS/input/gas/cn_zeeman.dat --output-dir /tmp/jaxpolrt-cn
```

The CN example uses the catalog's 113.488142 and 113.490985 GHz transitions. It checks a finite-depth two-component velocity blend in oblique fields and independently integrates 16 rays drawn from the CATS fixture. The model assumes isotropic magnetic sublevel populations and LTE. [Spectrum and comparison plots](docs/anomalous_cn_diagnostics.png) · [Numerical report and scope](docs/milestones.md#anomalous-cn-zeeman-transfer)

For non-LTE polarized lines, choose `zeeman_populations` or `zeeman_escape_probability` in a named TOML line group. The latter can use the propagated continuum in the local rate balance. `zeeman_population_pattern_coefficients(...)` exposes the independent spontaneous emissivity and propagation matrix to JAX callers. [OH and CN TOML examples](docs/forward.md#non-lte-polarized-spectra)

## Non-LTE CO excitation and imaging

`downward_collision_rates(...)` interpolates tabulated de-excitation rates for one collision partner. `solve_escape_probability(...)` solves local multilevel statistical equilibrium with collisions and trapping over a supplied velocity-coherent length. It accepts a blackbody bath or transition-resolved photon occupations. It returns level fractions and a convergence flag for each cell and differentiates the converged equations implicitly.

`population_line_coefficients(...)` computes the frequency-integrated scalar absorption and spontaneous emissivity from either solved or externally supplied level populations in m⁻³. `render_gaussian_spectrum(...)` propagates these coefficients with Doppler shifts and a boundary intensity. Provide channels and line centers as Hz offsets from the same reference frequency to retain narrow profile structure. It batches the frequency axis and recomputes each block in the reverse pass.

```sh
python -m pip install -e '.[prototype]'
python benchmarks/co_nonlte.py \
  --catalog /path/to/radmc3d-2.0/examples/run_lines_lte_3d_1/molecule_co.inp \
  --radmc3d /path/to/radmc3d --output-dir /tmp/jaxpolrt-co
```

The `--radmc3d` option adds external checks for the local populations and the spectral cubes. The CATS example tests the CO(1–0) and CO(2–1) observables against an independent SciPy solution and records their sensitivity to the assumed escape length. [Diagnostic figure](docs/co_nonlte_diagnostics.png) · [Comparison and scope](docs/milestones.md#non-lte-co-at-finite-optical-depth)

## Three views of a molecular cloud

The same native $64^3$ CATS region is observed along +x, +y and +z. Each camera renders two non-LTE CO lines, dust IQU at 450 and 850 μm, and the signed OH 1667 MHz Stokes spectrum. The benchmark reports whole-map radiative transfer agreement, the response of a combined objective to physical perturbations, and the error introduced by coarsening the gas while preserving its mass and velocity moments.

```sh
python -m pip install -e '.[benchmark,prototype]'
python benchmarks/fetch_cats.py --size 64 --cache-dir /path/to/cats-source --output /tmp/cats64.npz
python benchmarks/cats_multiview.py --crop /tmp/cats64.npz \
  --co-catalog /path/to/radmc3d-2.0/examples/run_lines_lte_3d_1/molecule_co.inp \
  --oh-gas /path/to/POLARIS/input/gas/oh@hfs.dat \
  --oh-zeeman /path/to/POLARIS/input/gas/oh@hfs_zeeman.dat \
  --radmc3d /path/to/radmc3d --output-dir /tmp/jaxpolrt-cats64
```

The optional RADMC-3D run checks all six CO spectral cubes with the same supplied populations. The dust and OH comparisons use independent matrix propagation. [Three-view figure](docs/cats_multiview_diagnostics.png) · [Numerical report and scope](docs/milestones.md#multiview-molecular-cloud)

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

LTE dust and Zeeman transfer with zero dispersion use the analytic dichroic cell solution. The two coupled modes $I\pm P_\parallel$ have optical depths $(\eta_I\pm|\boldsymbol\eta_P|)ds$, and perpendicular polarization attenuates by $\exp(-\eta_I ds)$. The dispersive LTE Zeeman path uses the homogeneous-cell Jones operator. `formal_solve` handles independently prescribed emission, absorption and dispersion. [Performance and gradient agreement](docs/milestones.md#transport-performance) · [Dispersive CN case](docs/milestones.md#anomalous-cn-zeeman-transfer)

## Rayleigh source from prescribed illumination

`rayleigh_scattering_emissivity(incident_direction, incident_intensity, solid_angle_weights, scattering_coefficient)` integrates unpolarized incident intensities over angles to obtain the local IQUV source toward $+z$. Supply unit photon propagation vectors with a trailing `(n_directions, 3)` shape, solid-angle weights in sr and a scattering coefficient in m⁻¹. Add the result to the other local emissivities and prescribe the total extinction for the outgoing ray. This is a scattering source for known illumination, with the radiation field held fixed in that forward calculation. [Analytic Rayleigh benchmark](docs/milestones.md#prescribed-rayleigh-scattering)

## Self-consistent Rayleigh scattering in a slab

`solve_rayleigh_slab(mu, weights, ds, absorption, scattering, thermal_intensity, ...)` solves for the incident angular field and the emergent polarized radiation in a plane-parallel slab. The absorption and scattering coefficients are in m⁻¹ and `ds` is in metres. Supply nonzero angular ordinates and weights for integration over $\mu$ on $[-1,1]$, such as an even-order Gauss–Legendre rule. The solver includes thermal emission and repeated Rayleigh scattering. It returns emergent Stokes $I,Q$ in ordinate order and the residual of the angular solve. Positive $Q$ is polarized in the ray's meridian plane. The field and boundaries have axial symmetry, which sets $U=V=0$. The linear solve supports implicit JVPs and VJPs. [Analytic and RADMC-3D slab benchmarks](docs/milestones.md#self-consistent-rayleigh-slab)

## Rayleigh scattering on a Cartesian grid

Use `cell_center_ray_paths(shape, cell_size, directions)` to prepare the paths for angular transport. `trace_cartesian_rays(shape, cell_size, origins, directions)` prepares observer rays in the same grid. The paths use flat C-order XYZ indices and metre lengths from near to far. Both routines support selected periodic axes and otherwise trace to open boundaries. Build the static geometry once and pass its arrays into the JAX solve.

`solve_rayleigh_cartesian(absorption, scattering, thermal_intensity, directions, weights, paths)` solves for six global coherency moments per voxel. Material fields are broadcastable XYZ arrays, and the angular ordinates are unit vectors with solid-angle weights in sr. The model uses coherent Rayleigh scattering, isotropic thermal emission and scalar extinction. It accepts vacuum or direction-dependent boundaries and direct illumination from stars. `render_rayleigh_cartesian(absorption, scattering, thermal_intensity, moments, direction, paths)` returns IQUV for observer rays through the computed field, with +Q along projected +x. The solve and render support JVPs and VJPs with respect to the material and illumination fields at fixed geometry. [Illumination sources](docs/forward.md#illumination-sources)

The finite Gaussian cylinder has the same density grid, vacuum faces and scattering matrix in JAXPolRT and RADMC-3D. It uses 30 K, 870 µm and a peak optical depth of 1. The benchmark saves the Stokes images, RADMC seed samples and a gradient with one entry per density voxel. [Cylinder figure](docs/gaussian_cylinder_diagnostics.png) · [Validation and performance](docs/milestones.md#three-dimensional-gaussian-dust-cylinder)

```sh
python -m pip install -e '.[prototype]'
python -m benchmarks.gaussian_cylinder --radmc3d /path/to/radmc3d \
  --output-dir /tmp/jaxpolrt-cylinder
```

## Tabulated polarized dust scattering

Set `illumination.phase_function = "mueller"` and point `illumination.optical_model` to an NPZ with mass opacities and a normalized, angle-dependent Mueller table. The solver propagates full Stokes radiation through multiple scatterings with spatially varying external illumination and unresolved stars. It accepts random, mirror-symmetric grain ensembles with scalar extinction. Dust temperatures and optical properties are prescribed. The CLI reports a per-band angular conservation diagnostic to help choose a quadrature for the supplied table. [Run the two-band stellar example](docs/tutorials/tabulated-mueller.md) · [Table conventions and solver reference](docs/mueller_cartesian.md)

## Scattering and dichroism from oriented grains

Set `illumination.phase_function = "aligned_dipole"` for reciprocal electric-dipole optical tensors. Supply the mass absorption, complex scattering amplitudes, optional retardance, and a grain frame that may vary by voxel. The continuum solver uses these inputs for polarized thermal emission, direction-dependent extinction and repeated scattering. Unresolved stellar beams can acquire linear and circular polarization in the foreground. Volume paths are generated in blocks and the solution stores nine real coherency components per voxel. [Run the aligned-grain tutorial](docs/tutorials/aligned-dipole.md) · [Optical model and transport reference](docs/aligned_dipole.md)

## Stokes images and interferometric visibilities

For a Stokes cube of shape `(n_freq, nx, ny, 4)`, `gaussian_beam_kernel(...)` samples a unit-sum elliptical beam on the image grid, with its angle measured from +x toward +y. `convolve_stokes_beam(stokes, kernel)` convolves each Stokes map with zero intensity outside the supplied image. `spectral_channel_weights(model_edges_hz, channel_edges_hz)` integrates a piecewise-constant native spectrum over the full width of each receiver channel. `apply_spectral_channels(spectra, weights)` averages along the leading frequency axis and accepts both real intensities and complex visibilities.

`baselines_in_wavelengths(baselines_m, frequency_hz)` returns frequency-dependent `(u, v, w)` coordinates. `sample_stokes_visibilities(stokes, l, m, uvw_wavelengths, solid_angle_sr, primary_beam=...)` integrates the sky with the scalar primary power beam, pixel solid angles and the full noncoplanar phase. It returns `(n_freq, n_baselines, 4)` complex Stokes flux densities in W m⁻² Hz⁻¹ for SI input intensities. Apply the spectral response to the complex native visibilities to retain bandwidth smearing. The image-domain Gaussian convolution is a separate observable.

```sh
python -m pip install -e '.[prototype]'
python benchmarks/observe_cats.py --output-dir /tmp/jaxpolrt-observation
python benchmarks/analytic_observation.py --output /tmp/jaxpolrt-analytic-observation.json
```

The CATS example renders an LTE Zeeman line through the original $16^3$ MHD crop at peak scalar optical depth 5. It verifies 25 beam-convolved receiver channels and 129 complex baselines against an independent SciPy and NumPy calculation. The exported NPZ contains IQUV cubes, complex visibilities in Jy, and their observed references. [Diagnostic figure](docs/observation_diagnostics.png) · [Accuracy and runtime](docs/milestones.md#finite-depth-cats-observation)

## CATS cross-code benchmark

The prototype extends the CATS comparison to non-isothermal 450 and 850 µm images and a three-parameter dust–Zeeman inversion. [Run the prototype](#run-the-finite-depth-prototype) · [Milestones and acceptance checks](docs/milestones.md) · [Diagnostic figure](docs/prototype_diagnostics.png)

The repository includes a NumPy fixture with the central `[120:136]` cells along each axis of the CATS Cho-ENO `256/b1p.1/t_900` MHD snapshot. It preserves the simulation's dimensionless density, velocity and magnetic field. The spatial array order is `(x, y, z)`, with vector components on a trailing axis. [CATS tutorial](docs/tutorials/cats-cloud.md) · [Crop NPZ](examples/data/cats_cho_b1p.1_t900_16.npz) · [Data provenance and citations](examples/data/README.md#cats-cho-eno-crop) · [CATS Cho-ENO catalog](https://www.mhdturbulence.com/cho) · [Source FITS files](https://users.flatironinstitute.org/~bburkhart/data/CATS/MHD/256/b1p.1/t_900/)

The dimensional example adopts a 2 pc full box, a reference H₂ number density of $10^3\,\mathrm{cm}^{-3}$ and a 10 K gas temperature. The code velocity unit uses a sound speed of $\sqrt{0.1}$ in code units, and the field unit is $v_0\sqrt{\mu_0\rho_0}$. The dust model prescribes 18 K and renders at 850 µm. The Zeeman calculation uses an illustrative Gaussian line with a 550 Hz width. These scales and emission parameters are input assumptions for the scale-free simulation.

Run the benchmark with the RADMC-3D executable on `PATH` or set `--radmc3d` to its path. The command uses the included crop and retains the external model and image in the chosen work directory. [Verified RADMC-3D revision](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

```sh
python -m pip install -e '.[test]'
python benchmarks/cats.py --workdir /tmp/jaxpolrt-cats
```

The 16³ crop gave a maximum scalar dust optical depth of $2.70\times10^{-4}$. Matched finite-depth dust I, Q and U agreed with RADMC-3D to $1.45\times10^{-4}$, $1.45\times10^{-4}$ and $1.42\times10^{-4}$ respectively, using the maximum absolute difference divided by each component's peak reference magnitude. Normalizing by each solver's own Planck function reduced the largest dust discrepancy to $1.23\times10^{-5}$. The RADMC-3D input uses the same grain-alignment law, an explicit angular grid and a scattering opacity $10^{-15}$ times the absorption opacity for the aligned camera mode.

The independent NumPy reference uses two finite-split Gaussian components to check weak-field Zeeman emission. The peak-normalized errors were $1.61\times10^{-4}$ in I and $2.19\times10^{-4}$ in V at a maximum Zeeman shift of 0.0344 line widths. The line-of-sight field scale gradient agreed with central differences to $1.56\times10^{-12}$ in normalized units.

The optional fetch script reconstructs the fixture and verifies the seven original FITS checksums. Its cache occupies about 405 MiB.

```sh
python -m pip install -e '.[benchmark]'
python benchmarks/fetch_cats.py --output build/cats-crop.npz
python benchmarks/cats.py build/cats-crop.npz --workdir build/jaxpolrt-cats
```

Cite the CATS release and the references listed by the Cho-ENO suite when using these data. [Burkhart et al. (2020)](https://doi.org/10.3847/1538-4357/abc484) · [Cho & Lazarian (2003)](https://doi.org/10.1046/j.1365-8711.2003.06941.x) · [Burkhart et al. (2009)](https://doi.org/10.1088/0004-637X/693/1/250) · [Portillo et al. (2018)](https://doi.org/10.3847/1538-4357/aacb80) · [Bialy & Burkhart (2020)](https://arxiv.org/abs/2001.06023)

### Run the finite-depth prototype

```sh
python -m pip install -e '.[test,prototype]'
python benchmarks/prototype.py --radmc3d /path/to/radmc3d --output-dir /tmp/jaxpolrt-prototype
```

The example writes the Stokes arrays, validation metrics, diagnostic figure and two RADMC-3D model directories. The largest peak-normalized IQU difference was 0.0187% at a maximum 450 µm optical depth of 0.996. A thin approximation changed the 450 µm intensity by up to 72.5% of the reference peak. Reversing the layers changed it by up to 18.1%. [Per-band and per-component errors](docs/prototype_report.json)

The joint fit uses noiseless RADMC-3D dust maps and independent finite-split NumPy line spectra as mock data. The recovered density scale, sky-plane field rotation and field-strength scale were 1.25024, 16.00028° and 0.79981, for injected values of 1.25, 16° and 0.8. The dust-only Jacobian had rank 2, and the joint Jacobian had rank 3. These are local identifiability results for the three selected parameters and fixed cloud geometry.

### Run the finite-depth Zeeman benchmark

```sh
python -m pip install -e '.[test,prototype]'
python benchmarks/zeeman_depth.py --output-dir /tmp/jaxpolrt-zeeman-depth
```

The CATS example sweeps peak scalar optical depths 0.001, 1 and 5 with prescribed LTE temperatures and a 2.725 K incident background. At the thickest setting the first-order thin approximation differs from the finite-depth intensity by up to 287% of the finite-depth peak. The figure overlays the independent SciPy DOP853 spectra for the same plotted ray on Stokes I and V. The two-layer slab panel overlays its analytical circular-mode reference. Independent SciPy integrations of four representative rays agreed to within $1.75\times10^{-12}$ of the peak of the relevant Stokes component. The output NPZ includes the reference spectra and their ray coordinates. [Zeeman figure](docs/zeeman_depth_diagnostics.png) · [Numerical results](docs/zeeman_depth_report.json)

For the separate H I 21 cm comparison, supply the official POLARIS executable and its gas catalogs. The example compares both magnetic field polarities in a longitudinal slab with peak circular-mode optical depth 3.59. The optional figure overlays the raw POLARIS I and V spectra and shows the residuals. [POLARIS spectral figure](docs/polaris_zeeman_diagnostics.png) · [Comparison and conventions](docs/milestones.md#longitudinal-h-i-comparison-with-polaris)

```sh
python -m pip install -e '.[benchmark,prototype]'
python benchmarks/polaris_zeeman.py \
  --polaris /path/to/polaris \
  --gas /path/to/POLARIS/input/gas/h1.dat \
  --zeeman /path/to/POLARIS/input/gas/h1_zeeman.dat \
  --workdir /tmp/jaxpolrt-polaris \
  --plot /tmp/jaxpolrt-polaris/diagnostics.png
```

### Run the Kratos-polrad analytical cases

```sh
python benchmarks/kratos_reference.py
```

The script checks the exact Appendix A modes, the isothermal dichroic slab in Eq. (16), and the weak-coupling twisted-field slab in Eqs. (14)–(15). [Numerical results](docs/milestones.md#kratos-polrad-analytical-benchmarks) · [Yang and Wang (2026)](https://doi.org/10.1093/mnras/stag2002)
