# Forward workflow

English · [简体中文](forward.zh-CN.md)

Install [JAXPolRT from PyPI](https://pypi.org/project/JAXPolRT/) with Python 3.12 or later. The installed `jaxpolrt forward` command and the Python API share a validated TOML configuration. Render finite-depth thermal dust, scalar molecular lines, normal Zeeman triplets and overlapping Zeeman patterns on regular Cartesian grids. [Scientific references](references/README.md)

The native output is the emergent Stokes radiation at the model boundary. The ideal camera selects directions and samples the image plane. Physical illumination and background radiation enter the transfer equation. Native Stokes and direct background contrast are the observables used to validate the physics. Optional beam and receiver products are post-processing.

```sh
python -m pip install JAXPolRT
jaxpolrt forward --help
```

## Run the CoreFinder example

The walkthrough covers downloading and verifying the pinned cloud snapshot, setting its physical calibration and rendering thermal dust at 450 and 850 μm and the OH 1667.359 MHz main line. The CoreFinder reader uses a restricted decoder for the stored CoreCube state and numeric NumPy data. [CoreFinder tutorial](tutorials/corefinder-cloud.md#1-download-and-render-the-snapshot) · [Example TOML](../examples/corefinder_forward.toml) · [CoreFinder reader](../jaxpolrt/corefinder.py)

## Configure a scene

Relative paths resolve from the TOML file's directory. Repeat `--set section.key=value` to override settings with TOML literals. With command-line settings alone, paths resolve from the current directory. Add `--print-config` to inspect the resolved configuration before running.

| Section | Settings |
| --- | --- |
| `[input]` | Choose `arrays` in Python or `npz` or `corefinder` for a file path. Specify `cell_size_m` if the data omit it or to override the geometry. Unit conversion factors and mask settings apply to CoreFinder inputs. |
| `[dust]` | Set `temperature_k`, scalar or per-band `kappa_i_m2_kg` and `kappa_p_m2_kg`, `alignment`, and the incident blackbody `background_temperature_k`. The dust opacities are per unit mass of the supplied material density. |
| `[zeeman]` | Set `temperature_k`, `rest_frequency_hz`, signed `coefficient_hz_per_t`, and the incident blackbody temperature. Supply either a total Gaussian velocity width `sigma_velocity_m_s` or `micro_sigma_m_s` and `molecular_mass_kg` for thermal plus microturbulent broadening. For prescribed opacity use `integrated_extinction_hz_m2_kg`. For LTE opacity supply `abundance_per_h2`, `einstein_a_s`, `level_energies_k`, `level_weights`, and zero-based `upper_level` and `lower_level`. The abundance conversion uses 2.8 hydrogen masses of gas per H₂ molecule. |
| `[lines.<name>]` | Select a catalog, transition IDs and an excitation or Zeeman mode. Models may override the common velocity grid. The names `dust`, `gas`, `zeeman` and `illumination` are reserved for shared physical fields. |
| `[observation]` | Select a signed world axis with `los_axis`, an ordered list with `los_axes`, or an orthographic camera with `[observation.oblique]`. These directions point from the observer into the cloud. Supply `dust_frequencies_hz` for dust. The native velocity grid runs inclusively from `line_velocity_min_m_s` to `line_velocity_max_m_s` with `line_channels` points. Optional beam or receiver settings add observed products. |
| `[run]` | Set `precision`, `channel_batch_size`, optional [`axial_tile_rows`](parallel.md#axial-camera-memory), the NPZ `output` path for CLI runs, and `overwrite` to permit replacement of a previous output. The default is `float64`. |

Omit a physics section or set its top-level key to false to disable it. For example, `--set 'zeeman=false'` runs only dust with the CoreFinder example configuration. A CLI call can use only `--set` to supply the complete configuration. This command renders dust from a native SI data file with a scalar cell size supplied on the command line.

```sh
jaxpolrt forward \
  --set 'input.format="npz"' \
  --set 'input.path="my_core.npz"' \
  --set 'input.cell_size_m=1e14' \
  --set 'dust.temperature_k=15.0' \
  --set 'dust.kappa_i_m2_kg=0.01' \
  --set 'observation.los_axis="+z"' \
  --set 'observation.dust_frequencies_hz=[3.526970094e11]' \
  --set 'run.output="my_dust.npz"'
```

### Catalog-backed models and receiver products

Each named model supplies `catalog` as a file path and `transitions` as a list of one-based transition IDs in output order. In all LTE and local escape models, `abundance_per_h2` specifies a number ratio and JAXPolRT uses 2.8 hydrogen masses of gas per H₂ molecule. `micro_sigma_m_s` is a one-dimensional Gaussian standard deviation. Select the excitation and propagation with `mode`.

| Mode | Catalogs and model |
| --- | --- |
| `lte` | LAMDA gas data and LTE level populations. Supply the molecule abundance. |
| `populations` | LAMDA gas data and supplied level number densities. Supply `<name>_populations_m3` in the grid arrays, with the catalog level axis last. |
| `escape_probability` | LAMDA gas data and local finite-column excitation. Supply the abundance, `escape_length_m` and `collider_fractions`, a table that maps LAMDA partner IDs to number fractions relative to H₂. An input such as `{ "2" = 0.95, "3" = 0.05 }` selects para- and ortho-H₂ in the example CO catalog. Population convergence is reported per cell. |
| `nonlocal` | Solve steady scalar molecular excitation by exchanging line radiation across a Cartesian cloud. Supply abundance, `collider_fractions` and an independent quadrature under `nonlocal_excitation`. Each observed transition has its own camera window. |
| `triplet` | POLARIS gas and `zeeman_catalog` splitting data for Gaussian triplets with equal upper and lower Landé factors, such as the OH main lines. Each transition has its own spectral window. |
| `zeeman` | POLARIS gas and `zeeman_catalog` splitting data. Combine the selected LTE transitions in one window with the first selected rest frequency as its origin. The default includes magneto-optical dispersion and natural Lorentz damping. Use `dispersion = false` or `damping = "none"` to control these terms. |
| `zeeman_populations` | Use supplied level number densities with the overlapping polarized transfer of `zeeman`. Both gas and Zeeman catalogs are required. |
| `zeeman_escape_probability` | Solve local finite-column excitation using the gas catalog's collision rates, then use those populations for overlapping polarized transfer. Supply the same excitation settings as for `escape_probability` and a Zeeman catalog. |
| `zeeman_nonlocal` | Use the same three-dimensional scalar excitation as `nonlocal` and pass the resulting level number densities to the overlapping Zeeman camera. Supply the corresponding Zeeman catalog and a magnetic field. |

For scalar LAMDA models and `zeeman_escape_probability`, use `levels` to retain the first catalog levels, or omit it to use all levels. For any model, supply a gas temperature in the scene or set `temperature_k` in the model. Each line group has its own propagation calculation, with optional thermal dust at the line frequency. Overlapping transitions within an anomalous Zeeman group share a propagation matrix. [Multi-line example](../examples/multiline_forward.toml)

This command inspects the example with only OH enabled. The named `--set` overrides accept the same TOML literals as the rest of the workflow. Omit `--print-config` to render once the input and catalog paths point to your files.

```sh
jaxpolrt forward --config examples/multiline_forward.toml \
  --set 'input.path="/data/cloud_si.npz"' \
  --set 'lines.co=false' --set 'lines.cn=false' \
  --set 'lines.oh.catalog="/data/oh@hfs.dat"' \
  --set 'lines.oh.zeeman_catalog="/data/oh@hfs_zeeman.dat"' \
  --set 'run.output="/tmp/oh_views.npz"' --print-config
```

Set `beam_fwhm_arcsec` to a scalar or a major/minor pair, `distance_m` to the observer distance and, optionally, `beam_position_angle_deg` measured from camera +x toward +y. The beam kernel is sampled on the sky pixels out to `beam_half_width` pixels on each side. Set `receiver_velocity_edges_m_s` to strictly increasing receding-positive edges. The receiver averages the native spectral bins, applying the beam first if configured. Beam and receiver products are boundary-subtracted, with zero contrast outside the image or native spectral grid.

### Resolving a finite receiver channel

Each native velocity is a **point sample** of the emergent spectrum. The receiver treats that sample as constant up to the midpoints between adjacent velocities and extends the two end bins by half a step. It weights each bin by the overlap divided by the full receiver width. A partially covered channel therefore attenuates even a constant input. In radio velocity this average is equivalent to averaging in frequency within each window.

To cover [−600, 600] m/s with a 6.25 m/s step, place the first and last sample half a step inside the interval. This example includes nonuniform receiver widths and a channel boundary at line centre.

```toml
[observation]
line_velocity_min_m_s = -596.875
line_velocity_max_m_s = 596.875
line_channels = 192
receiver_velocity_edges_m_s = [-600, -360, -200, 0, 200, 335, 600]
output_contrast = true
```

Keep the receiver edges fixed and halve the native step, adjusting both endpoints to maintain coverage. Compare each Stokes component and any derivatives you need. A single sample per receiver channel can miss narrow peaks or cancel opposite V lobes incorrectly. Always integrate the emergent spectra after solving the ordered transfer. [OH sampling and gradient experiment](../benchmarks/oh_receiver.md)

### Fixed Gauss nodes for named Zeeman windows


For `zeeman` (LTE), `zeeman_populations` (prescribed number densities),
`zeeman_escape_probability` (local scalar excitation) and `zeeman_nonlocal`
(three-dimensional scalar excitation), you can replace uniform camera velocity
sampling with fixed Gauss–Legendre nodes. The nonlocal solver still needs its
own uniform velocity grid spanning the moving profiles of all retained lines.
Changing receiver nodes does not improve excitation profile coverage.
Use this observation table with named lines in TOML or the equivalent
mapping in `config_from_mapping`. Render with the usual `render_forward`
and prepared catalogs. Omit all three uniform sampling keys in both
the observation and individual line windows.

```toml
[observation]
receiver_velocity_edges_m_s = [-600, -360, -200, 0, 200, 335, 600]
receiver_gauss_order = 16
```

All windows use these increasing receding-positive radio velocity edges
in m/s and the same integer order (2–128). The order and edges are static
geometry. Rebuild the configuration and retrace when changing them.
The order is explicit and never depends on the material. The standalone
triplet and other named modes cannot share this option.

For a window named `oh`, `line_oh_iquv` and `line_oh_contrast_iquv`
always retain the 96 native samples in this example, even with
`output_contrast=false`. Read `line_oh_velocity_receding_m_s` and
`line_oh_frequency_offset_hz` for their coordinates. Supply spectral
boundaries at these nodes. Reshape the leading axis into (6, 16) in C
order. `receiver_gauss_weights` contains 16 positive dimensionless
weights summing to one, reused in every interval. The scalar
`receiver_gauss_order` and `receiver_velocity_edges_receding_m_s` record
the geometry. `line_oh_receiver_iquv` contains six channel means of
contrast in the same units, after optional beam convolution at each
node. Do not apply the uniform bin overlap weights to these samples.

Compare orders at fixed edges for every required Stokes component and
derivative. For a 5 m/s Gaussian midway across a 200 m/s interval,
16 nodes recover only about half its area. Two coarse orders may both
miss a moving peak. Check against independently resolved samples across
the expected velocity range. [Sampling controls](../benchmarks/oh_nodes.md) · [Multi-pixel LTE and local excitation check](../benchmarks/oh_gauss.py)

For example, a unit Gaussian with σ = 10 m/s centred at 92 m/s in
[−100, 100] m/s has mean 0.09877928. Its shift derivative is the left
minus right edge intensity divided by 200 m/s, or −0.003630745 s/m.
Order 8 misses the mean by only 0.075% but the derivative by 25.5%.
This identity assumes a rigid translation of the entire profile.

[Independent channel checks](../benchmarks/gauss_populations.py) use three
oblique rays, order 16 against order 48, and per-component derivatives.
Run `PYTHONPATH=. python benchmarks/gauss_populations.py CN_DIR OH_DIR`
with the pinned POLARIS gas and Zeeman files and the installed CLI on PATH.
CN 14–17 use prescribed populations and scalar dust continuum. The OH
main lines use eight-level local excitation with independent SciPy balance
solves at every finite-difference perturbation.

For long axial named Zeeman columns (LTE, prescribed or scalar excitation), [`axial_depth_block`](parallel.md#depth-replay-for-long-axial-zeeman-columns) in the line table bounds coefficient workspace by replaying ordered layers.

### Non-LTE polarized spectra

Use `zeeman_populations` to render prescribed level number densities. This `cn_nonlte.toml` renders two CN transitions from the pinned POLARIS catalog in one window. Supply `density`, `velocity`, `magnetic_field` and `cn_populations_m3` in `cloud_cn.npz`. The populations have shape `(..., nlevel)`, with leading axes broadcastable to the cloud's XYZ grid. The last axis follows the complete gas catalog's level rows, including levels with zero population. Values are absolute number densities in m⁻³. Kinetic temperature and the microturbulent standard deviation set the line width.

```toml
[input]
format = "npz"
path = "cloud_cn.npz"
cell_size_m = 1e14

[lines.cn]
mode = "zeeman_populations"
catalog = "catalogs/cn.dat"
zeeman_catalog = "catalogs/cn_zeeman.dat"
transitions = [14, 15]
temperature_k = 10.0
micro_sigma_m_s = 180.0
line_velocity_min_m_s = -10000.0
line_velocity_max_m_s = 10000.0
line_channels = 257

[observation]
los_axis = "+z"
output_contrast = true

[run]
output = "products/cn_nonlte.npz"
```

Run with `jaxpolrt forward --config cn_nonlte.toml`.

This `oh_nonlte.toml` solves local OH excitation with illumination. It retains the four ground-state levels in the collision-enabled `oh@hfs.dat` gas catalog and observes transition 3. Supply `density`, `velocity` and `magnetic_field` in `cloud_oh.npz`. The example selects para-H₂ and ortho-H₂ with catalog IDs 2 and 3. Choose the escape length for the local velocity-coherent gas, in metres. The example boundary file supplies a radio continuum on the configured bands. A source model or other illumination input can also supply the continuum. [Illumination file formats](#illumination-from-toml-and-model-files)

```toml
[input]
format = "npz"
path = "cloud_oh.npz"
cell_size_m = 1e14

[lines.oh]
mode = "zeeman_escape_probability"
catalog = "catalogs/oh@hfs.dat"
zeeman_catalog = "catalogs/oh@hfs_zeeman.dat"
transitions = [3]
levels = 4
abundance_per_h2 = 1e-7
temperature_k = 10.0
micro_sigma_m_s = 80.0
escape_length_m = 1e14
collider_fractions = { "2" = 0.75, "3" = 0.25 }
excitation_radiation = "illumination"
background_temperature_k = 2.725
line_velocity_min_m_s = -500.0
line_velocity_max_m_s = 500.0
line_channels = 257

[illumination]
frequencies_hz = [1.612231e9, 1.665402e9, 1.667359e9, 1.720530e9]
boundary = "models/radio_continuum.npz"

[observation]
los_axis = "+z"
output_contrast = true

[run]
output = "products/oh_nonlte.npz"
```

The gas catalog supplies the statistical weights, upper and lower levels, Einstein A values and, for local excitation, the collision tables in the retained level ordering. Use a gas catalog with the same level and transition IDs as its Zeeman catalog. The pinned OH file includes collisional data. The pinned CN file is spectroscopy-only and supports the prescribed-population example above.

| `excitation_radiation` | Continuum field in the local rate balance |
| --- | --- |
| `blackbody` | Default. Use the Planck occupation at `background_temperature_k` at each retained radiative transition. |
| `prescribed` | Read `<name>_excitation_mean_intensity` from the scene NPZ or Python arrays in W m⁻² Hz⁻¹ sr⁻¹, with shape `(..., ntransition)`. Entries follow all retained radiative rows in the gas catalog's order. A scalar or trailing singleton gives the same intensity at all of those frequencies. |
| `illumination` | Use the total scalar `illumination_mean_intensity`, including direct, scattered, thermal and boundary contributions. Interpolate the continuum at the rest frequencies of all retained radiative transitions. Configure bands spanning those frequencies and resolve their continuum variation. For four-level OH, the supplied bands cover all four ground-state transitions. Retaining higher OH levels can also require far-infrared bands. |

Each choice supplies the incident field for the local scalar population balance, including its finite-column escape factor. The rate model treats magnetic sublevels within an energy level as statistically populated. Given those level densities, the camera evaluates spontaneous emissivity, net extinction including stimulated emission, and dispersion separately. It propagates the resulting affine Stokes equation through each ordered cell. Emissivity can remain finite at zero net extinction. This excitation closure describes a local column. Use `zeeman_nonlocal` when three-dimensional exchange of scalar molecular line radiation sets the populations. [Non-local rates and settings](#three-dimensional-non-local-molecular-excitation)

For **local escape**, the ray boundary and the mean radiation in the rates
have separate overrides. The default blackbody temperature feeds both.
Here is what changing `background_temperature_k` affects with other
inputs held fixed:

| Excitation field | No named boundary | With `<name>_boundary_iquv` |
|---|---|---|
| `blackbody` | rates and incident Stokes | rates only |
| `prescribed` or `illumination` | incident Stokes only | neither |

For example, set `background_temperature_k = 2.725` with `blackbody`
excitation and supply `oh1665_boundary_iquv` for a bright polarized
source behind the cloud. The rate solver still sees the 2.725 K bath.
Varying that temperature can change the emergent spectrum through the
populations even when the incident spectrum stays fixed. To vary the
active ray boundary itself, differentiate the supplied array.

Supply boundary radiance in W m⁻² Hz⁻¹ sr⁻¹ in the camera basis.
A polarized overlapping group accepts an IQUV vector or `(nchannel, 4)`
at **native** frequencies, including all nodes of a finite receiver.
The scalar mean-intensity array instead follows the retained transition
axis, including unobserved transitions. Select `prescribed` explicitly
to use that array. Two windows intended to represent one population
should receive the same physical excitation inputs, even if their
camera backgrounds differ. [Worked OH example](../benchmarks/oh_bath.md)

Local excitation outputs include cell fractions, convergence and balance residual. The arrays `line_<name>_excitation_transition_ids` and `line_<name>_excitation_rest_frequency_hz` identify the rates in the retained catalog order for the polarized local model and local models with custom illumination. If excitation fails, the CLI reports the line group and the number of affected cells before saving any products.

```sh
jaxpolrt forward --config oh_nonlte.toml --print-config
jaxpolrt forward --config oh_nonlte.toml \
  --set 'lines.oh.excitation_radiation="prescribed"' \
  --set 'illumination=false' \
  --set 'input.path="cloud_oh_with_mean_intensity.npz"' \
  --set 'run.output="products/oh_nonlte_prescribed.npz"'
```

For the first command, omit `--print-config` to render with the configured illumination. The second command expects `oh_excitation_mean_intensity` in the replacement NPZ. Catalogs, illumination files, inputs and outputs use paths relative to the TOML file. The same fields and model settings apply to `run_forward` in Python.

### Line and dust transfer at the same frequencies

Set `dust_kappa_i_m2_kg` and optionally signed `dust_kappa_p_m2_kg` in `[zeeman]` or a named `[lines.<name>]` to include co-spatial thermal dust in that window. The gas uses its configured excitation and temperature. The dust uses the temperature and alignment from `[dust]` and the corresponding fields. Each cell adds the two propagation matrices and emissivities before advancing the same Stokes vector. This includes mutual absorption of the emergent line and thermal continuum, and preserves ordered dichroism and magneto-optical terms.

The window opacities are in m²/kg on the same density basis as the standalone dust model. They are constant across the group's selected transitions and channels. Use distinct named groups when widely separated windows need distinct values. The line group's incident boundary illuminates the combined ray. The dust section's `background_temperature_k` applies to standalone dust bands. For a line-only set of output frequencies with coupled dust, provide dust temperature and alignment and omit `observation.dust_frequencies_hz` and `dust.kappa_i_m2_kg`.

For a polarized incident spectrum in an overlapping OH window named `oh`, supply `oh_boundary_iquv` in the scene NPZ with shape `(nchannel, 4)` in the camera basis. The standalone `[zeeman]` triplet uses its own unpolarized Planck background. Line-window dust opacities affect camera transport only. They do not feed continuum radiation back into the nonlocal population solve or determine the dust temperature. With prescribed populations, changing the gas temperature can still change the thermal line width.

The [oblique regression](../tests/test_nonlte_zeeman.py) checks absolute and contrast spectra against an ordered matrix exponential through six cells. It varies dust temperature, alignment, magnetic field and both window opacities independently. A material perturbation at fixed boundary gives the same derivative for absolute intensity and contrast.

Set `[observation] output_contrast = true` to write direct native contrast for all enabled products. Coupled groups always write their direct contrast. The solver advances absolute Stokes with the physical emissivity and incident boundary. It advances $\Delta\mathbf S=\mathbf S-\mathbf S_\mathrm{bg}$ from zero with the local source $\mathbf j-\mathbf K\mathbf S_\mathrm{bg}$. This preserves the residual emergent intensity through an opaque cold layer in front of a bright background. For a blackbody boundary the LTE source evaluates the Planck difference directly, including when the temperatures are close. A continuum-subtracted line observable can be formed against a continuum-only emergent spectrum evaluated at the same frequencies and boundary.

### Equilibrium temperatures and populations

For dust at a steady radiative equilibrium, `solve_dust_equilibrium` takes an SI absorption spectrum, frequency quadrature weights in Hz and an incident spectrum in SI specific intensity. Opacity and density must use the same material mass basis. Supply a scalar or `(frequency,)` for isotropic open-boundary illumination, or `(frequency, angle)` for direction-dependent illumination. Optional deposited heat is specified in W/kg. The solver uses the Cartesian cell-centre paths to find $J_\nu$ and solves $4\pi\int\kappa_\nu[B_\nu(T_d)-J_\nu]d\nu$ equal to the prescribed deposited heat per unit mass. It returns cell temperatures, radiation and the local energy residual. Independently refine the spatial, angular and frequency quadratures. The heating calculation covers absorption and thermal emission.

```python
from jaxpolrt import cell_center_ray_paths, render_forward, solve_dust_equilibrium

paths = cell_center_ray_paths(fields["density"].shape, cell_size_m, directions)
equilibrium = solve_dust_equilibrium(
    heating_frequency_hz, integration_weights_hz, absorption_m2_kg,
    fields["density"], solid_angle_weights, paths, incident_spectrum,
)
images = render_forward(config, {**fields, "dust_temperature_k": equilibrium.temperature_k})
```

Prepare geometry and any named-line catalogs before tracing a repeated solve. Check `equilibrium.converged` before interpreting an image. Invalid physical inputs and failed iterations return NaN temperatures. Thermal emission and direct contrast propagate this failure. A dark cloud with nonzero absorption can have zero equilibrium temperature. If every absorption opacity is zero, energy balance leaves the temperature undetermined. Zero density with nonzero absorption per mass gives the temperature of a test grain. The implicit derivative holds the geometry fixed. Check that the requested derivatives are finite too, since a linear solve can fail after a successful temperature solve.

#### Differentiation at zero heating

A completely dark absorbing grid returns a converged temperature of exactly zero. At every positive sampled frequency the Planck slope then vanishes, so the implicit energy Jacobian cannot determine a finite temperature response to new heating. Temperature and radiation derivatives return NaN for inputs that can activate heating. Examples include deposited power, incident light in an absorbing band and opacity in an illuminated transparent band. With a finite absorbed bath, zero deposited power alone causes no such singularity.

To differentiate within the dark branch, close over the fixed heating inputs and trace only the quantities being varied. A zero tangent entry in an array containing singular derivatives can still propagate NaN through a contraction. Use positive-power solves to study one-sided limits of observables.

For example, in a single cell with one band and a dark boundary, let τ be the centre-to-face optical depth along both rays. For deposited power H per unit mass the discrete equilibrium gives

    Bν(T) = H / (4π Δν κ exp(−τ)).

The full-cell intensity is (1 − exp(−2τ)) Bν(T). Its right slope at H = 0 is finite even though dT/dH diverges. Automatic differentiation through the singular temperature at exactly zero does not compute this composite limit.

#### Direct stellar heating in an absorbing cloud

**Check the stellar power budget before interpreting temperatures.** The direct field samples voxel centres. An embedded star close to a centre can give an integrated heating rate larger than its luminosity even when the thermal solver converges. For each band compare `4π Σ_cells ρ κ J_direct V_cell` with the emitted spectral luminosity and independently estimated direct escape. The same spatial sampling affects the Rayleigh direct beam. Exact centre coincidence is rejected. See the [finite-volume experiment](../benchmarks/stellar_heating.md) for a reproduction and limitations.

For one fixed isotropic star in a scalar absorption-only cloud, opt in to
**finite-volume deposition** in Python. Use cubic cells and one xyz position
in metres from the lower corner. The star may be inside (including centres
and edges) or outside. Prepare once outside JIT. Use the same density,
absorption opacity and frequency ordering for heating and equilibrium.

```python
import jax.numpy as jnp
from jaxpolrt import prepare_stellar_deposition, solve_dust_equilibrium

deposit = prepare_stellar_deposition(
    fields["density"].shape, cell_size_m, position_m, rays=4096,
)

def heated_volume(density, kappa, luminosity):
    direct = deposit(density, kappa, luminosity)
    heat = direct.flux_w_m2_hz @ (integration_weights_hz * kappa)
    eq = solve_dust_equilibrium(
        heating_frequency_hz, integration_weights_hz, kappa, density,
        solid_angle_weights, paths, incident_spectrum, heating_w_kg=heat,
    )
    return eq, direct
```

Supply density in kg/m³ and two band vectors in m²/kg and W/Hz.
The last axis of the cell average of 4πJν is frequency. Multiplying by
absorption opacity and Hz weights gives W/kg. Check
`direct.absorbed_w_hz + direct.escaped_w_hz` against luminosity per band,
including misses in escape. Check `eq.converged` separately. Exclude direct
starlight from the incident bath. Vacuum, transparent bands and dark stars
need no divisions by density, opacity or luminosity. A wholly dark or
transparent solve still has the equilibrium limitations above.

Use an even ray count. Preparation rejects cells without positive path
length. Increase the count to check spatial accuracy even when the budget
closes. Geometry storage scales with hitting rays times padded segments,
and evaluation also scales with band count. Keep geometry fixed for AD.
Negative or nonfinite physical inputs give NaNs. This supplies direct heat
only. It leaves diffuse centre sampling unchanged and cannot account for
scattering or aligned-grain heating. For the installed `jaxpolrt forward`
command, save the converged `dust_temperature_k=eq.temperature_k` with
`density` and any `magnetic_field` in the input NPZ. TOML configures the
camera as usual. The CLI consumes the solved field and omits direct stellar light.

**Centre sampling.** For fixed source positions, use the direct point-source field to supply absorbed stellar power through `heating_w_kg`. The following uses the same bands for stellar absorption and thermal emission. Spectral luminosity has shape `(frequency, source)` in W/Hz. Keep the opacity, density and luminosity calculations inside the differentiated function.

```python
import jax.numpy as jnp
from jaxpolrt import prepare_point_source_paths, point_source_mean_intensity

# Prepare once, using the same grid as the diffuse cell-centre paths above.
stellar_paths = prepare_point_source_paths(fields["density"].shape, cell_size_m, stellar_positions_m)

def heated_scene(density, kappa, luminosity):
    direct = point_source_mean_intensity(
        luminosity, kappa[:, None, None, None] * density, stellar_paths,
    )
    absorbed = 4 * jnp.pi * jnp.einsum("f,fxyz->xyz", integration_weights_hz * kappa, direct)
    return solve_dust_equilibrium(
        heating_frequency_hz, integration_weights_hz, kappa, density,
        solid_angle_weights, paths, incident_spectrum, heating_w_kg=absorbed,
    )
```

Here `incident_spectrum` excludes the stars already counted in the deposited power. The returned mean intensity excludes those direct beams. Pass the solved temperature and matching density to the camera as above. If a camera band shares a varied opacity, also pass its updated value in `parameters["dust"]`. This calculation uses scalar absorption for heating and can render aligned dust afterward. It omits scattering and polarization feedback on heating. The [discrete comparison](../tests/test_illumination.py) checks a finite grid and quadrature. It does not establish continuum convergence.

For a stratified cloud, `solve_nonlocal_slab` solves multilevel populations on a plane-parallel depth grid. The solver exchanges line radiation between layers in both directions and uses complete redistribution within each line. Lines share the populations but have separate transfer windows. Supply downward collisional rates in s⁻¹, molecular number density in m⁻³, layer lengths, gas temperatures and the one-dimensional Doppler standard deviation in m/s. The model includes line radiation with blackbody boundaries and omits dust in the excitation step. The solved populations can also feed a separate forward camera with thermal dust at the same frequencies.

The slab is ordered in increasing world z and emits its face-on spectrum toward +z. Its `velocity_m_s` is the Cartesian gas speed along +z. The ascending `channel_velocity_m_s` corresponds to increasing frequency via $\Delta\nu=\nu_0 v/c$. Take its negative to obtain the observer's receding-positive channel velocities. Supply positive direction cosines and half-range angular weights. Check `converged`, `relative_balance_error` and `minimum_profile_coverage` together, and check convergence when increasing the number of layers, angles or channels.

For a single column, the output fractions can feed a named line group in `populations` mode. Use the same catalog levels and convert fractions to absolute level number densities. This example assumes arrays on a `(1, 1, ndepth)` grid.

```python
from jaxpolrt import prepare_line_catalogs, render_forward, solve_nonlocal_slab

levels = solve_nonlocal_slab(
    energies_k, statistical_weights, upper_levels, lower_levels, rest_frequency_hz, einstein_a_s,
    collision_down_s, molecule_number_m3, layer_thickness_m, sigma_velocity_m_s, gas_temperature_k,
    velocity_m_s=gas_velocity_z_m_s, channel_velocity_m_s=channel_velocity_toward_m_s,
    mu=outward_direction_cosines, angle_weights=half_range_weights,
)
populations = (molecule_number_m3[:, None] * levels.fractions)[None, None, :, :]
catalogs = prepare_line_catalogs(config)
images = render_forward(config, {**fields, "co_populations_m3": populations}, line_catalogs=catalogs)
```

### Three-dimensional non-local molecular excitation

Choose `mode = "nonlocal"` for scalar line cubes or `mode = "zeeman_nonlocal"` for a polarized camera using the same scalar excitation. The named group retains the first `levels` rows of its collision-enabled LAMDA file, or all rows if omitted. It solves with every retained radiative transition. `transitions` selects the camera output. A separate `[lines.<name>.nonlocal_excitation]` table specifies the velocity samples for the rate equations, the angular rule, ray batch size and solver tolerances. These samples integrate a moving local Gaussian profile in frequency-offset velocity units. `line_velocity_*` settings select receding-positive camera channels independently.

`run_forward` and `jaxpolrt forward` prepare the non-local geometry automatically. For repeated JAX calls, prepare line catalogs and `prepare_nonlocal_geometry(config, fields)` outside JIT. Pass the prepared results as `line_catalogs=` and `nonlocal_geometry=` to `render_forward`. The material state and rate-equation derivatives are shared across camera views. When a separate oblique camera is configured, prepare that camera as usual.

Alongside the world-grid population fractions, non-local runs save `line_<name>_excitation_mean_photon_occupation`, the retained transition order, a world-grid balance residual and two scalar profile-integral extrema. `line_<name>_excitation_iterations` and `line_<name>_excitation_converged` are scalar because radiation couples the cloud. Start with the tutorial to generate a small SI cloud, run the CLI, inspect the archive, compare the local closure and trace a physical abundance derivative. [Runnable tutorial](tutorials/nonlocal-3d.md) · [API, equations and limitations](nonlocal_cartesian.md)

## Illumination sources

Diffuse external illumination and discrete stars are two inputs to the radiation field. `solve_dust_equilibrium` accepts externally specified directional specific intensities as `(frequency, angle)`. Each angle index follows the photon propagation direction supplied to `cell_center_ray_paths`. The paths run backward from the voxel to the upstream face. The intensity at a given angle is the same at every boundary entry point. Use weights in steradians and resolve the angular width of an incident beam in the quadrature. At a single frequency, the Cartesian Rayleigh solver accepts the same directional intensities as an `(angle,)` array for `incident_intensity`.

`prepare_point_source_paths` takes source positions in world XYZ metres. Pass `grid_origin_m` for the lower corner of a translated grid. A source can sit inside or outside the box. For each source and cell centre the module uses the full geometric distance $r$, and accumulates the optical depth only along the intervening path inside the grid. With spectral luminosity $L_\nu$ in W/Hz and extinction in m$^{-1}$, the direct flux from one star is

$$
F_\nu=\frac{L_\nu}{4\pi r^2}\,e^{-\tau_\nu},\qquad
J_{\nu,\mathrm{direct}}=\frac{1}{4\pi}\sum_{s}F_{\nu,s}.
$$

The stellar emission is steady, isotropic and unpolarized. At a voxel the direct field arrives from each source along its own direction. Use one position per cluster member, with blackbody luminosities or spectra sampled from a user-specified table on the same frequency grid. The point approximation assumes the stellar photosphere is unresolved at the target. `point_source_flux` preserves the source axis for scattering. `point_source_mean_intensity` returns the direct angle average. Input extinction includes all loss from the direct beam. Use FP64 for radiometry and prepare the paths outside JIT. Luminosity and extinction are differentiable at fixed geometry. A point exactly at a voxel centre is singular and must be treated as a resolved source.

```python
import jax
from jaxpolrt import (
    blackbody_spectral_luminosity, cell_center_ray_paths, point_source_flux,
    prepare_point_source_paths, rayleigh_point_source_moments, solve_rayleigh_cartesian,
)

jax.config.update("jax_enable_x64", True)
geometry = prepare_point_source_paths(density.shape, cell_size_m, stellar_positions_m)
luminosity = blackbody_spectral_luminosity(frequency_hz, stellar_temperature_k, stellar_radius_m)
direct_flux = point_source_flux(luminosity, absorption_m_inv + scattering_m_inv, geometry)
stellar_moments = rayleigh_point_source_moments(direct_flux, geometry.directions)
paths = cell_center_ray_paths(density.shape, cell_size_m, propagation_directions)
solution = solve_rayleigh_cartesian(
    absorption_m_inv[band], scattering_m_inv[band], thermal_intensity[band],
    propagation_directions, solid_angle_weights, paths,
    incident_intensity=diffuse_intensity[band], direct_moments=stellar_moments[band],
)
```

Here `absorption_m_inv` and `scattering_m_inv` have axes `(frequency, x, y, z)`. The Rayleigh solve includes multiple scattering of the stellar and diffuse fields and uses the supplied dust thermal intensity. `render_rayleigh_cartesian` can transmit a specified diffuse background along the camera direction. The prepared paths store segments for every source and target cell. The radiometry processes spectral and source gathers in blocks. Dust properties stay explicit inputs. [Milestone table](../benchmarks/milestones.md#forward-roadmap)

### Illumination from TOML and model files

Add `[illumination]` to a scene, or use it as the only continuum model. It uses the configured observation and outputs its own products alongside any named line or polarized thermal dust calculation. The frequencies and material opacities in this section define the illumination continuum. The default phase function is `"rayleigh"`. Use `"mueller"` for angle-only phase tables with scalar loss and `"aligned_dipole"` for tensor scattering and extinction. The optional thermal source uses `illumination_temperature_k`, then `dust_temperature_k`, then `temperature_k`, then `[illumination].temperature_k`. The configured temperature defaults to zero.

```toml
[input]
format = "npz"
path = "data/cloud.npz"
cell_size_m = 1e14

[illumination]
frequencies_hz = [3.52697e11, 6.66205e11]
optical_model = "models/dust_optics.npz"
source_model = "models/stars.toml"
boundary = "models/cloud_boundary.npz"
temperature_k = 12.0

[observation]
los_axis = "+z"
output_contrast = true

[run]
output = "products/illumination.npz"
```

An external source file contains named `[sources.<name>]` tables. The main TOML can also define `[illumination.sources.<name>]` inline. Inline keys override fields of the same named source. Model paths are relative to the file declaring them. For example, `spectra/member_2.npz` below is relative to `models/stars.toml`.

```toml
[sources.member_1]
position_m = [1.2e14, 1.6e14, 2.1e14]
temperature_k = 5700.0
radius_m = 7e8

[sources.member_2]
position_m = [-8e14, 5e14, 9e14]
spectrum = "spectra/member_2.npz"
```

Supply each source's spectrum through `temperature_k` and `radius_m`, an NPZ `spectrum`, or `spectral_luminosity_w_hz` sampled on the configured bands in order. Positions use world XYZ metres. Set `grid_origin_m` to identify the lower corner of a translated grid.

| File | Required arrays |
| --- | --- |
| `optical_model` | `frequency_hz`, `kappa_abs_m2_kg`, `kappa_sca_m2_kg`, all one-dimensional. Opacities use the same mass basis as density. Instead of the file, set `kappa_abs_m2_kg` and `kappa_sca_m2_kg` as scalar or per-band values in TOML. |
| Stellar `spectrum` | One-dimensional `frequency_hz` and `spectral_luminosity_w_hz`. |
| `boundary` | One-dimensional `frequency_hz` and `specific_intensity` in W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$, shaped `(frequency, 6, nu, nv)`. |

File frequencies must strictly increase and cover every requested band. The reader interpolates linearly. The six boundary faces are ordered `-x,+x,-y,+y,-z,+z`. For each face, $u,v$ follow the two remaining world axes in XYZ order. Samples are nodes evenly spaced from 0 to 1 on each face, with bilinear interpolation and singleton axes held constant. For a directional beam, set `boundary_direction` to its unit photon propagation vector in world XYZ and `boundary_half_angle_deg` to the cone half-angle. The solver samples the beam only on ordinates inside the cone. The default six ordinates are the Cartesian axes and their opposites. For narrow beams or strongly anisotropic scattering, supply `directions` and `weights_sr` with weights summing to $4\pi$, and refine the quadrature to check angular convergence. The boundary field covers the cloud faces. Camera subrays that miss the box receive zero from this field.

```sh
jaxpolrt forward --config forward.toml \
  --set illumination.sources.member_1.temperature_k=5900.0 \
  --set 'run.output="products/illumination_5900k.npz"'
```

For repeated JAX calculations call `prepare_forward_illumination(config, fields, camera=camera)` outside JIT, then pass its result as `illumination=` to `render_forward`. The shared `run_forward` prepares the data automatically. Array or scene NPZ overrides are `illumination_kappa_abs_m2_kg`, `illumination_kappa_sca_m2_kg`, `illumination_temperature_k`, `illumination_source_positions_m`, `illumination_source_luminosity_w_hz`, and `illumination_boundary_intensity`. Opacities can also vary over XYZ. Luminosities have axes `(frequency, source)` in configured source order. Positions, grids, quadrature and interpolation layouts are fixed during differentiation. Luminosity, material fields and the prepared boundary intensities can vary under JIT. `forward_parameters` also carries the configured inline opacities and temperature.

Each source luminosity must be finite and nonnegative in every band. Zero permits a right derivative. Under JIT, a negative or nonfinite luminosity invalidates the affected band before contributions are summed, even if another source would hide the error. Check `illumination_converged` before using diffuse images or gradients.

The [Rayleigh regression](../tests/test_rayleigh_workflow.py) compares a streamed six-direction solve on a nonuniform 2×2×2 grid against a dense linear system for the nine coherency entries per cell. It checks an oblique camera, separate stellar attenuation and diffuse polarization, and derivatives at prescribed temperatures. This validates the discrete equations only. It does not establish angular convergence or solve for thermal equilibrium with scattering.

The camera returns `illumination_iquv`, the sum of `illumination_diffuse_iquv` and `illumination_direct_iquv`, and the unattenuated face image `illumination_boundary_iquv`. The direct map deposits each star's attenuated luminosity once into its pixel, divided by $4\pi$ and the physical pixel area. Its foreground optical depth covers only material between the star and the observer. The diffuse map averages subpixels and includes scattered light, thermal emission and transmitted boundary light. Contrast and beam products are available through the usual observation settings. The scene arrays include `illumination_direct_mean_intensity` on `(frequency, world_x, world_y, world_z)`, `illumination_frequency_hz`, and the per-band scattering residual and convergence flag. A local excitation model using illumination also writes `illumination_mean_intensity` on the same axes, including the diffuse contributions. The output metadata records the file paths and SHA-256 fingerprints. [Milestone table](../benchmarks/milestones.md#forward-roadmap)

### Illumination memory controls

`illumination.volume_geometry` selects path storage for Rayleigh and Mueller volume transport. The default `"auto"` sweeps each column once for FP64 axial diffuse directions. For oblique diffuse paths and point sources it streams either table whose estimated upper bound reaches 32 MiB. Set `"explicit"` to reuse materialized paths or use FP64 and set `"streamed"` to force bounded path batches. The FP32 workflow prepares paths on the host in FP64 and then casts them. Aligned-dipole transport has its own streamed geometry and axial sweep.

For an existing FP64 oblique angular quadrature, try `--set 'illumination.volume_geometry="sweep"'`. This processes all cell centres together along each diffuse direction. The stellar paths still use `ray_batch_size`. A Mueller sweep can allocate an extra angular source field, so use `"streamed"` to bound the ray batches when memory is limited. [Oblique sweeps and working memory](scattering_scalability.md#oblique-sweeps)

`illumination.ray_batch_size` controls a live batch of volume rays. In streamed Rayleigh mode each stellar beam contributes directly to the six radiation moments and the mean intensity. The volume solve keeps these sums while moving from source to source.

`illumination.linear_solver` selects the iterative solver used by Cartesian Rayleigh, Mueller and aligned-dipole scattering. The default `"gmres"` keeps up to `illumination.krylov_restart` basis vectors per restart, with a default of 24. A value such as 8 saves memory and can require more restarts. Set `linear_solver = "bicgstab"` under `[illumination]` for a short recurrence with a fixed number of workspace vectors. In that mode, `krylov_restart` scales the operator-application budget. Use [`linear_solver = "source_iteration"`](scattering_scalability.md#source-iteration) to avoid a Krylov basis with at most `maxiter * krylov_restart` sweeps. Compare convergence and execution time on your cloud, especially at high optical depth or albedo. All three methods check the original forward, tangent and adjoint equations independently. [Scattering memory analysis](scattering_scalability.md)

On dense Mueller grids GMRES can reduce basis storage with `mueller_angular_rank`. For high optical depth compare `mueller_preconditioner = "diffusion"` (GMRES or BiCGSTAB) with `mueller_preconditioner = "isotropic"`. With exact zero scattering in part of the grid, GMRES also supports `mueller_active_cells` to reduce basis storage. [Mueller solver controls](scattering_scalability.md#mueller-solver-controls)

For one view with localized scattering, add `mueller_camera_only = true` alongside `mueller_active_cells`. This keeps the configured camera products and skips the full angular output. Use GMRES with diagonal or isotropic preconditioning, no angular rank and no illumination-driven line excitation. [Worked example](tutorials/tabulated-mueller.md#8-render-one-view-of-a-scattering-core)

To try the short recurrence on an existing configuration, use `jaxpolrt forward --config scene.toml --set 'illumination.linear_solver="bicgstab"'`.

### Tabulated polarized scattering

Set `phase_function = "mueller"` under `[illumination]` and keep `optical_model` pointed at the NPZ containing the opacities. Add these arrays to the same file.

| Key | Shape and convention |
| --- | --- |
| `scattering_cosine` | `(n_mu,)`, with strictly increasing $μ = \hat{k}_{\rm in}\cdot\hat{k}_{\rm out}$ from `-1` to `+1` inclusive |
| `mueller_matrix` | `(frequency, n_mu, 4, 4)`, dimensionless, Stokes order IQUV and +Q perpendicular to the scattering plane |

The reader checks physical admissibility for random, mirror-symmetric ensembles and requires $\frac12\int_{-1}^{1} P_{11}(\mu)\,d\mu=1$ at each input frequency under linear angular interpolation. File values are used at their supplied normalization. For scene or Python arrays, use `illumination_scattering_cosine` and `illumination_mueller_matrix` together, with the leading table axis already sampled at the configured bands. Use [the tutorial](tutorials/tabulated-mueller.md) for the complete CLI and JAX examples.

`illumination_angular_conservation_error` is a per-band maximum absolute defect in the outgoing intensity quadrature over incoming ordinates and the four incident Stokes components. Refine `directions` and `weights_sr` and compare the maps, especially for narrowly peaked tables. The scattering residual measures convergence of the discrete transport solve. The angular diagnostic measures the quadrature separately. Temperature, opacities and the phase table are user inputs. [Detailed table format, convention conversion and numerical limits](mueller_cartesian.md)

### Oriented electric-dipole optical tables

Use `phase_function = "aligned_dipole"` with an `optical_model` path under `[illumination]`. Its NPZ supplies `frequency_hz`, `absorption_tensor_m2_kg`, `scattering_jones_real_sqrt_m2_kg` and optional `scattering_jones_imag_sqrt_m2_kg` and `retardance_tensor_rad_m2_kg`. Alternatively, use those coefficient names prefixed with `illumination_` in the scene or Python arrays. Supply `illumination_grain_frame` with columns giving the orthonormal local axes in world XYZ, shared or per voxel. The identity frame is the default.

The solver includes polarized thermal emission, direction-dependent extinction and retardance, and multiple scattering in one continuum calculation. The direct stellar product can carry Q, U and V. Its total continuum mean supplies `excitation_radiation = "illumination"` in the existing local molecular-excitation workflow. The phase mode expects an angular rule that integrates the second direction moments. The default six axes satisfy this condition, and custom product quadratures can check angular convergence. `illumination.ray_batch_size` controls the streamed volume ray blocks. Input shapes, units, tensor passivity and GPU-compatible traced APIs are described with a complete example. [Aligned-grain tutorial](tutorials/aligned-dipole.md) · [Optical and numerical reference](aligned_dipole.md)

## Native array inputs

### Continuous forward parameters

Use a validated configuration to select the static physics, catalogs, shapes and camera geometry. `forward_parameters(config)` provides a PyTree of continuous physical and supported instrument defaults. Pass all or a subset of that mapping as `parameters=` to `render_forward` or `run_forward`. A field such as `dust_temperature_k` overrides the corresponding model temperature, including when that temperature is present in the parameter tree.

A PyTree containing polarized dust opacity requires `magnetic_field`, including when the opacity starts at zero. This preserves the projected grain orientation for opacity derivatives. For CoreFinder files, supply `input.magnetic_field_unit_t` when the snapshot lacks magnetic units. For an unpolarized model, omit the polarized opacity leaf from the parameter subset.

```python
from jaxpolrt import forward_parameters, prepare_line_catalogs, render_forward

parameters = forward_parameters(config)
catalogs = prepare_line_catalogs(config)

def predict(params, data):
    return render_forward(config, data, line_catalogs=catalogs, parameters=params)

image = jax.jit(predict)(parameters, fields)
```

The tree includes active opacities, abundances, alignment, thermal background temperatures, local escape lengths and collider fractions. Beam widths, position angle, distance, receiver edges and supported frequency/velocity grids are included when configured. Hold tree structure, leaf shapes, pixel geometry and beam support fixed during differentiation. For an oblique camera, prepare it outside JIT and supply it to `render_forward` too. Keep parameters within the physical domain and receiver edges ordered. The domain boundaries and changes in overlap topology can have one-sided or undefined derivatives. [Independent gradient and residual audit](../benchmarks/scientific_review.md)

File inputs and direct Python inputs use the same physical names once loaded. Native NPZ data use the array names below and SI units. CoreFinder conversion is applied at its file-loading boundary.

| Key | Shape | Unit and meaning |
| --- | --- | --- |
| `density` | `(nx, ny, nz)` | kg m⁻³. Nonnegative mass density. |
| `magnetic_field` | Broadcastable to `(nx, ny, nz, 3)` | T. Cartesian `(Bx, By, Bz)` in world coordinates. Required for Zeeman transfer and dust with polarized opacity. |
| `velocity` | Broadcastable to `(nx, ny, nz, 3)` | m s⁻¹. Cartesian `(vx, vy, vz)` in world coordinates for line transfer. |
| `cell_size_m` | Scalar or `(3,)` | m. Cell spacing in world XYZ order. Can be supplied by configuration. |
| `temperature_k`, `dust_temperature_k`, `gas_temperature_k` | Scalar or broadcastable to density | K. The model-specific field takes precedence over the shared field, then the scalar model configuration provides the fallback. |
| `dust_alignment` | Scalar or broadcastable to density | Optional grain alignment in $[0,1]$. |

For a named model such as `[lines.co]`, the arrays `co_temperature_k`, `co_abundance_per_h2`, `co_micro_sigma_m_s` and `co_escape_length_m` override the corresponding model values where applicable. Model-specific temperature arrays take precedence over `gas_temperature_k` and `temperature_k`. Supply `<name>_populations_m3` with shape `(..., nlevel)` in `populations` or `zeeman_populations` mode, with leading dimensions broadcastable to the grid. The optional `velocity_variance_m2_s2` ends in world XYZ components and represents diagonal velocity covariance. Named line profiles add the line-of-sight variance, which weights those components by the squared direction cosines. Local excitation uses the mean of the three components. An optional `<name>_boundary_iquv` supplies incident Stokes in the camera basis, broadcastable over the model's spectral axes. The rate balance uses the field selected by `excitation_radiation`. [Non-LTE configuration](#non-lte-polarized-spectra)

For unresolved **correlated** velocities, supply `velocity_covariance_m2_s2` instead of `velocity_variance_m2_s2` in NPZ or the Python fields mapping. Use a real symmetric positive semidefinite matrix in m²/s² with final world XYZ axes `(3, 3)`. A uniform matrix or leading axes broadcastable to the density grid are accepted. Negative cross terms are allowed. For example,

```python
fields["velocity_covariance_m2_s2"] = [[6400., -1800., 800.],
                                      [-1800., 3600., 600.],
                                      [800., 600., 4900.]]
```

For named lines including polarized modes, each unit ray n adds nᵀΣn to the thermal and microturbulent squared width. Exclude those two contributions from Σ. Reversing n leaves this term unchanged. Axis cameras use the corresponding diagonal element, local escape probability uses trace(Σ)/3 and Cartesian non-local rates project each photon direction separately. The standalone `[zeeman]` model keeps its own width prescription. A covariance matches second moments only. It cannot represent multiple velocity peaks or their spatial ordering.

Use `load_config` to read a text file. Call `run_forward(config)` to load the file specified in the configuration and return JAX arrays, or pass an explicit array mapping with `run_forward(config, fields=fields)`. Keep file loading and configuration outside JIT. The array-only `render_forward` can run under JIT and differentiate with respect to its array inputs. The Python process enables JAX FP64 explicitly here. The CLI selects its precision from the configuration.

```python
import jax
import jax.numpy as jnp
from jaxpolrt import config_from_mapping, render_forward

jax.config.update("jax_enable_x64", True)
config = config_from_mapping({
    "dust": {"temperature_k": 15.0, "kappa_i_m2_kg": 0.01, "kappa_p_m2_kg": 0.001},
    "observation": {"los_axis": "+z", "dust_frequencies_hz": [3.526970094e11]},
})
fields = {
    "density": jnp.full((2, 3, 4), 1e-16),
    "magnetic_field": jnp.broadcast_to(jnp.array([1e-9, 0.0, 0.0]), (2, 3, 4, 3)),
    "cell_size_m": jnp.asarray(1e14),
}
images = jax.jit(lambda data: render_forward(config, data))(fields)
print(images["dust_iquv"].shape)
```

For a catalog-backed calculation, `run_forward(config, fields=fields)` or `run_forward(config)` prepares the catalogs automatically. In repeated JIT evaluations, prepare them once outside the traced function.

```python
from jaxpolrt import load_config, prepare_line_catalogs, render_forward

config = load_config("examples/multiline_forward.toml")
catalogs = prepare_line_catalogs(config)
predict = jax.jit(lambda data: render_forward(config, data, line_catalogs=catalogs))
```

## Observer convention

The line-of-sight direction $\hat{\mathbf n}$ points from the observer into the cloud. Think of Earth at depth zero, with the near surface followed by the far surface at increasing depth. The parallel-ray calculation only needs that direction. The CoreFinder grid retains its local spatial origin, and photons travel from the far side to the observer in the direction $-\hat{\mathbf n}$.

The projections $v_\mathrm{los}=\mathbf v\cdot\hat{\mathbf n}$ and $B_\mathrm{los}=\mathbf B\cdot\hat{\mathbf n}$ are **positive away from the observer** and negative toward the observer. With `observation.los_axis="+z"` as in the CoreFinder example, $v_\mathrm{los}=v_z$ and $B_\mathrm{los}=B_z$ in simulation coordinates. The radio convention is $\nu=\nu_0(1-v_\mathrm{los}/c)$, so a positive velocity is redshifted. The magnetic polarity follows the projected-field convention of Crutcher et al. (2010, §1). The configured Zeeman coefficient $C_Z$ also depends on the adopted Stokes V convention, with $V \simeq C_Z B_\mathrm{los}\,\mathrm{d}I/\mathrm{d}\nu$ in the optically thin, weak-splitting limit. [Crutcher et al. (2010)](https://doi.org/10.1088/0004-637X/725/1/466)

The renderer uses a right-handed photon basis whose camera z axis points toward the observer. For `los_axis="+z"`, the camera axes in simulation coordinates are $(-x,+y,-z)$. Positive Q is along the first sky axis and positive U is at +45° toward the second. The output records the full basis as `camera_axes_in_world`.

The legacy `observation.view` key identifies the side of the grid where the observer sits. For example, legacy `view="-z"` is equivalent to `los_axis="+z"`. Supply `los_axis` for new configurations. Omitting both keys selects the legacy `+z` observer side.

### Oblique orthographic camera

Use an oblique table in place of the axis selector. The `los_direction` vector points away from the observer. Optional `sky_up` is projected into the image plane and becomes camera +y. Camera +z points toward the observer and +x completes the right-handed basis. The default sky up reproduces the corresponding legacy basis for an exactly axis-aligned direction. Use `pixel_size_m` and `image_shape` to specify pixel spacing and the number of pixels on each camera axis. With neither set, square pixels at the smallest input grid spacing cover the projected box.

```toml
[observation.oblique]
los_direction = [1, 1, 1]
subpixels = 2
ray_batch_size = 64
column_density = true
```

Each pixel uses `subpixels` squared equal-area midpoint rays. Static Cartesian traversal gives the exact cell lengths for each ray. The radiative solver uses those lengths in far-to-near order, then averages the emergent IQUV across the pixel. Missed rays contribute the incident boundary. Increase `subpixels` to check pixel-area convergence, especially at sharp cloud edges, and adjust `ray_batch_size` to control working memory. A comparison to an endpoint-ray projection should match the sample positions, pixel spacing and field of view before comparing pixels.

For repeated line or dust renders with very different ray lengths, set
`group_by_depth = true` under `[observation.oblique]` before preparing the
camera. The default is false. This groups whole pixels by the largest
segment count among their subrays, runs at most two depth shapes and
restores sky order before any beam or spectral response. A missed ray
still carries the incident boundary. If no split saves slots, the
original tiling runs. Geometry is fixed outside differentiation. Rebuild
the camera when changing these settings.

The extra depth shape increases compilation time and usually peak
memory. Prefer the default for a one-off CLI render. Compare both on
your hardware for repeated JIT calls. This option does not shorten
excitation or illumination paths or change column integration.
[Matched CoreFinder measurements](../benchmarks/core_joint_camera.md#grouping-pixels-by-depth)

With `column_density = true`, the column map is the exact finite-pixel integral of the piecewise-constant grid,

$$
\Sigma_p = \frac{1}{A_p} \sum_i \rho_i\,\operatorname{Vol}(V_i \cap P_p).
$$

Here $V_i$ is a voxel and $P_p$ is the prism defined by the pixel footprint. The sum of $A_p\Sigma_p$ equals the mass covered by the aperture and recovers the full cloud mass in an enclosing image. This operator also supports other scalar volumetric weights through `project_column`. Finite-depth Stokes uses the ordered subray calculation above.

Build and reuse the camera outside JIT when differentiating material fields. Rebuild it when the view, grid shape or spacing changes. The same setup is automatic from `run_forward` and the CLI.

```python
from jaxpolrt import prepare_forward_camera, prepare_line_catalogs, render_forward

camera = prepare_forward_camera(config, fields)
catalogs = prepare_line_catalogs(config)
predict = jax.jit(lambda data: render_forward(config, data, camera=camera, line_catalogs=catalogs))
```

To adapt an existing axis TOML using the CLI, use `--set observation.los_axis=false` together with `--set 'observation.oblique={los_direction=[1,1,1], subpixels=2}'`.

## Read the outputs

The Python result is a mapping of JAX arrays. CLI NPZ files store the same arrays with an additional scalar `metadata_json` string. The metadata records `jaxpolrt_version` when package metadata is available and `jaxpolrt_source_sha256` for the Python sources. The source digest uses the package-relative `.py` paths and their file hashes, so identical sources have the same digest in a checkout and in an installed wheel. Source edits change the digest even when the version stays the same. Enabled products have these keys.

| Output | Shape | Meaning |
| --- | --- | --- |
| `dust_iquv`, `zeeman_iquv` | `(nfreq, nx_camera, ny_camera, 4)` | Absolute emergent specific intensity in W m⁻² Hz⁻¹ sr⁻¹, ordered I, Q, U, V. |
| `dust_contrast_iquv`, `zeeman_contrast_iquv` | `(nfreq, nx_camera, ny_camera, 4)` | Direct Stokes contrast relative to the incident boundary in the same units. |
| `dust_frequency_hz`, `line_frequency_hz` | `(nfreq,)` | Frequencies in Hz for the corresponding product. |
| `line_frequency_offset_hz` | `(nfreq,)` | Native channel offsets in Hz from `zeeman.rest_frequency_hz`. Use for spectral derivatives and channel averaging with edges referenced to the same frequency. |
| `dust_boundary_iquv`, `zeeman_boundary_iquv` | `(nfreq, 4)` | Incident Stokes intensity in the same units. Subtract `boundary[:, None, None, :]` from the corresponding cube for contrast. |
| `line_velocity_receding_m_s` | `(nfreq,)` | Radio velocity in m s⁻¹. Increasing velocity means decreasing frequency. |
| `pixel_size_m` | `(2,)` | Pixel spacing in sky-axis order and metres. |
| `pixel_x_edges_m`, `pixel_y_edges_m` | `(nx_camera + 1,)`, `(ny_camera + 1,)` | Oblique camera pixel boundaries relative to the centre of the projected grid. |
| `column_density_kg_m2` | `(nx_camera, ny_camera)` | Exact pixel-averaged mass column when requested for an oblique camera. |

```python
import json
import numpy as np

with np.load("build/corefinder/products.npz", allow_pickle=False) as product:
    metadata = json.loads(product["metadata_json"].item())
    velocity = product["line_velocity_receding_m_s"]
    frequency_offset = product["line_frequency_offset_hz"]
    stokes = product["zeeman_iquv"]
    contrast = (
        product["zeeman_contrast_iquv"] if "zeeman_contrast_iquv" in product
        else stokes - product["zeeman_boundary_iquv"][:, None, None, :]
    )
    print(metadata["los_axis"], metadata["observer_side"], contrast.shape)
```

The metadata records the schema version, array axes and units, the resolved configuration, and a checksum for the file input. For axis-aligned cameras, `los_axis` points into the cloud and `observer_side` points toward the observer. For an oblique camera, `los_direction` is a normalized world vector and the rows of `camera_axes_in_world` give the numeric photon basis. `positive_los` records the sign convention shared by velocity and $B_\mathrm{los}$.

Named groups write `line_<name>_iquv`, `line_<name>_boundary_iquv`, `line_<name>_frequency_hz`, `line_<name>_frequency_offset_hz`, `line_<name>_velocity_receding_m_s` and `line_<name>_rest_frequency_hz`. Direct contrast appears as `line_<name>_contrast_iquv`. Independent windows add a leading transition axis to the cube, contrast, boundary and both frequency grids. An overlapping group has a single channel axis in these arrays. Local escape results include the world-grid `line_<name>_population_fraction`, `line_<name>_excitation_converged`, `line_<name>_excitation_iterations` and `line_<name>_excitation_relative_balance_error`. Converged vacuum cells report zero fractions, iterations and balance error. Check the convergence mask before interpreting that model's spectra.

When there are several views, a key such as `view_pz__line_oh_iquv` denotes the `+z` depth direction and `view_mx__line_oh_iquv` denotes `-x`. A single view uses unprefixed keys. World-grid excitation is shared by the views and always has unprefixed keys. The `views` and `catalogs` metadata record the camera bases, model file paths and catalog checksums. Enabled observation products use `_beam_iquv` and `_receiver_iquv` suffixes. The receiver velocity edges are recorded as `receiver_velocity_edges_receding_m_s` with the same view prefix as the corresponding cube.

## CoreFinder validation

The benchmark record covers independent ray propagation, SI and CGS agreement, frequency precision and the sensitivity of the Zeeman map to channel sampling. [CoreFinder validation record](../benchmarks/results/corefinder-validation.md)

## Dust polarization and Zeeman maps

Use the tutorial's plotting workflow for signed dust Q and U, linear polarization fraction, and a line-of-sight field estimate from the OH spectra. It shows how to refine the velocity sampling and interpret the residual. [CoreFinder map tutorial](tutorials/corefinder-cloud.md#3-render-dust-and-magnetic-field-maps)

## Unit conversion and precision

The CoreFinder snapshot's `phyinfo` records mass density in $M_\odot\,\mathrm{pc}^{-3}$ and length and time in pc and Myr. The velocity convention for this snapshot is pc/Myr. JAXPolRT converts these astronomical units to SI at load time and uses the supplied magnetic normalization.

The line renderer computes the detuning directly from the receding-positive velocities, $\Delta\nu=(\nu_0/c)(v_\mathrm{los}-v_\mathrm{channel})$. It applies the Zeeman shifts and divides by the Doppler width in this relative coordinate. The absolute frequency is still used for Planck evaluation and recorded in the output. If supplying an external frequency grid, construct accurate offsets from its native velocity or convert its full-precision coordinates before casting.

The CLI defaults to FP64. Use the archived CoreFinder experiment to see the effect of relative detunings at fixed spectral sampling. [Frequency precision benchmark](../benchmarks/results/corefinder-validation.md#frequency-precision)

### Weak radio sources over long paths

In FP32 a per-metre source can fall below the normal range even when
its integral is easily represented. For example, a 1667.359 MHz line
with A = 7.663 × 10⁻¹¹ s⁻¹, velocity sigma 100 m/s, equal upper and
lower weights and populations of 1 m⁻³ gives zero line extinction and a
line-centre emissivity of 4.83 × 10⁻³⁹ W m⁻³ Hz⁻¹ sr⁻¹. Through 10¹⁶ m
the intensity is 4.83 × 10⁻²³ W m⁻² Hz⁻¹ sr⁻¹. The coupled camera forms
segment quantities before combining weak emission and background terms.
Setting line-window dust opacity to zero should recover the line alone.

The [column tests](../tests/test_radio_columns.py) vary length at fixed
prescribed population and mass columns and check each Stokes component
against independent mode solutions. Changing density also changes
collisional excitation in a rate solve, so this invariance applies only
to fixed source physics. Use FP64 if the input coefficients, output or
derivatives themselves exceed the working precision's range.

### Weak-field fits to finite channels

`weak_zeeman_fit` defaults to a finite difference of point-sampled I.
For top-hat channel **means**, use resolved model contrast at the actual
channel edges after the same beam. For a frequency-first cube:

```python
from jaxpolrt import weak_zeeman_fit
import jax.numpy as jnp

# edges_hz are offsets from the rest frequency. edge_i has one extra sample.
width = jnp.diff(edges_hz)
template = jnp.diff(edge_i, axis=0) / width.reshape((-1,) + (1,) * (edge_i.ndim - 1))
fit = weak_zeeman_fit(
    (edges_hz[1:] + edges_hz[:-1]) / 2, receiver_iquv, coefficient_hz_per_t,
    derivative_template=template, weights=channel_weights,
)
```

The template is the channel mean of dI/dν, with the same shape as
receiver I. Keep the signed Hz width even when frequencies descend
(positive receding velocity has negative frequency offset). Do not
include the Zeeman coefficient or B in the template. The leakage
column still uses measured I. For other responses integrate the model
derivative with the actual response. Coarse means alone cannot supply
edge intensities. Mask invalid fits with `fit.valid`. A valid fit
only certifies numerical independence of the two templates.

This Python diagnostic leaves the camera and CLI unchanged.
See the [OH sampling experiment](../benchmarks/receiver_fit.md).

Even a zero residual cannot certify a channel template. For a unit
Gaussian with σ = 400 Hz and edges [−3000, −600, 600, 3000] Hz,
set V to 8 Hz times the mean derivative plus 0.003 times mean I.
Both derivative columns are antisymmetric and proportional. The
point-sample fit gives C B = 2.798760 Hz and the response-matched fit
gives 8 Hz. Both are full rank with effectively zero residual. This
manufactured test requires the resolved Gaussian as external information.

## Comparing position–velocity diagrams

Use the receding velocity array in m/s. For a Gaussian written as
`exp(-(v/b)**2)` with `b² = 2 k T / m + v_turb²` (the POLARIS Doppler
width convention), set the named line's `micro_sigma_m_s = v_turb / sqrt(2)`.
For a legacy total `sigma_velocity_m_s`, use `b / sqrt(2)`.
FWHM is `sqrt(8 ln 2)` times the total standard deviation. Include an
additional projected variance only for unresolved motions not already
counted in those widths. Resolved cell velocities shift the centroid.

Compare absolute native intensity and background contrast separately.
Convert contrast to Rayleigh–Jeans K with `c² ΔIν / (2 k ν²)`. Apply
the inverse Planck function only to positive absolute intensities.
For K km/s multiply each channel mean by its width in km/s before summing.
Match the beam, aperture, velocity edges and exterior convention first.

For passive scalar lines without continuum, channel contrast is bounded
by the largest absolute source contrast on the ray times
`1 - exp(-sum(tau))`. Inspect cell contributions to that channel's
optical depth before attributing wings to broadening. A controlled check
can move only fast cell centroids while holding populations and integrated
opacity fixed. Interpolating velocity along the path changes this model,
even at fixed column density.
