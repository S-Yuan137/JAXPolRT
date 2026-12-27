# Three-dimensional non-local molecular excitation

English · [简体中文](nonlocal-3d.zh-CN.md)

This tutorial solves molecular level populations in a moving three-dimensional cloud and uses the same populations for two camera views. It uses a small generated CO-like scene, a two-level LAMDA-format catalog and a blackbody incident field. The catalog is a teaching model with illustrative collision rates. For quantitative work, supply a published catalog and resolve all relevant radiative transitions.

## 1. Run the example

[Install JAXPolRT and fetch the matching examples](../../README.md#quick-start), then run from the repository root. The base installation suffices for the CLI and NumPy inspection. [Example configuration](../../examples/nonlocal_cartesian.toml) · [Scene generator](../../examples/nonlocal_cartesian_scene.py)

```sh
python examples/nonlocal_cartesian_scene.py
jaxpolrt forward --config examples/nonlocal_cartesian.toml --print-config
jaxpolrt forward --config examples/nonlocal_cartesian.toml
```

The generator writes `build/nonlocal_cartesian/cloud.npz` and `build/nonlocal_cartesian/co_tutorial.dat`. A successful forward run writes `build/nonlocal_cartesian/products.npz`. The generated cloud has 24 voxels, a nonuniform density and temperature, and velocity gradients in all three axes. The population solver uses open boundaries on each face. The camera reports Stokes I through two sides of the same cloud.

Relative input, catalog and output paths resolve from the TOML file's directory. The generator's default location is anchored to the checkout. `--print-config` displays resolved settings. To run the same example again with a different output file or different settings, use TOML literals in `--set` arguments. The CLI protects existing products unless `run.overwrite=true` is given. [Forward file conventions](../forward.md#configure-a-scene)

```sh
jaxpolrt forward --config examples/nonlocal_cartesian.toml \
  --set 'run.output="../build/nonlocal_cartesian/repeat.npz"'
```

### Files and model settings

| Field or setting | Meaning |
| --- | --- |
| `density` | Gas mass density in kg m⁻³, with world axes `(nx, ny, nz)`. |
| `velocity` | World-frame gas velocity in m s⁻¹, with axes `(nx, ny, nz, 3)` and components `(vx, vy, vz)`. A single XYZ vector sets the same velocity everywhere. |
| `gas_temperature_k` | Kinetic temperature in kelvins. Use a spatial field or a model-wide `temperature_k`. |
| `cell_size_m` | Scalar spacing or three regular Cartesian spacings in metres. `input.cell_size_m` can supply or override this field. |
| `co_abundance_per_h2` | Optional field for a model named `co`. It overrides `[lines.co].abundance_per_h2`. JAXPolRT converts gas mass density to H₂ number density with a gas mass of $2.8m_\mathrm{H}$ per H₂ molecule. |
| `catalog` | Path to a LAMDA-format gas catalog, including collision data for any selected partners. `levels` keeps that many of its first energy levels. |
| `transitions` | One-based catalog IDs and their order in the camera. Population balance includes **all** radiative transitions among the retained levels. |
| `collider_fractions` | Map from quoted LAMDA partner IDs to number fractions relative to H₂. Read the IDs from the chosen catalog. The tutorial's single illustrative H₂ partner has ID `1`. |
| `micro_sigma_m_s` | One-dimensional microturbulent standard deviation in m s⁻¹. Thermal broadening follows from the kinetic temperature and molecular mass. |
| `velocity_variance_m2_s2` | Optional NPZ array ending in three diagonal velocity variances in m² s⁻². Each photon direction projects those variances into its own squared Doppler width. |
| `velocity_covariance_m2_s2` | Alternative to the diagonal array. A symmetric positive semidefinite world XYZ matrix in m²/s² per cell or shared, ending in (3, 3). |
| `background_temperature_k` | Temperature of the blackbody incident on the open faces of the excitation calculation. It also supplies the default camera background. |

For a real CO run, replace the example catalog path with your LAMDA file, change `levels`, `transitions` and `collider_fractions` together, and use the SI fields from your scene. For example, a catalog might distinguish para-H₂ and ortho-H₂ with IDs `2` and `3`. The corresponding model might use `collider_fractions = { "2" = 0.95, "3" = 0.05 }`. Check the actual partner entries in the file. A down-rate table uses the catalog's usual cm³ s⁻¹ convention. The reader converts the rates to m³ s⁻¹. [LAMDA](https://home.strw.leidenuniv.nl/~moldata/)

## 2. Separate the excitation grid and camera grid

`[lines.co.nonlocal_excitation]` controls the internal frequency and angle integrals. `[observation]` controls the requested camera channels and viewing geometry. You can render a narrow band around the line while using a broader grid to account for every moving cell in the radiation field.

| Grid | Coordinate and sign | Use |
| --- | --- | --- |
| Excitation | $u=c(\nu-\nu_0)/\nu_0$. Positive $u$ is a higher frequency. In world coordinates the profile for a photon traveling along $\hat{n}$ is centered at $u=\boldsymbol{v}\cdot\hat{n}$. | `velocity_min_m_s`, `velocity_max_m_s` and `channels` under `lines.co.nonlocal_excitation`. The same relative velocity grid is applied at each retained transition's rest frequency. |
| Camera | $v_\mathrm{rec}=c(\nu_0-\nu)/\nu_0$. Positive velocity means motion away from the observer. | `line_velocity_min_m_s`, `line_velocity_max_m_s` and `line_channels` in `[observation]` or on an individual line group. |

`los_axis="+z"` points **away from the observer** along world `+z`. Photons in that camera travel in the `-z` direction. A positive world `v_z` is receding for this view. Reversing the observer to `-z` reverses the projected velocity and changes the order of the cells traversed by the camera. The angular solution for the populations belongs to the scene and is shared by all views. [Observer basis and conventions](../forward.md#observer-convention)

### Choose the spectral grid

Start by covering the largest projected bulk speed plus several Gaussian standard deviations on both sides. For a quick estimate, the maximum bulk speed magnitude bounds every projection. A grid extending to about `max_speed + 5 * max_width` in both directions is a starting point. Include multiple samples across the **narrowest** local Doppler width. With the limits fixed, increase the number of channels until the level populations and camera intensity stabilize.

The solver evaluates the Gaussian profile area on the excitation grid for each cell and angle. A truncated wing can make the area too small. A coarse grid can also make the computed area too large. The default `minimum_profile_coverage=0.995` requires the sampled area to lie within `0.995` to `1.005`. This diagnostic checks profile integration. A separate resolution comparison checks the resulting observables.

### Choose the angular rule

`polar_order` sets the number of Gauss–Legendre direction cosines on `[-1,1]`. `azimuth_count` sets the equally spaced azimuthal samples in `[0,2π)`. The example uses `2 × 6` directions for a quick run. Refine both counts and inspect how the population fields and line maps change. Thin structures and velocity gradients can require additional angles.

To specify a custom rule, provide `directions` as unit world XYZ photon-propagation vectors and `weights_sr` as a matching list of positive solid-angle weights that sum to $4\pi$. For example, use the following compact rule for a six-direction test. It supplies incident directions to the excitation solve and leaves the camera viewing geometry independent.

```toml
[lines.co.nonlocal_excitation]
velocity_min_m_s = -1100.0
velocity_max_m_s = 1100.0
channels = 89
directions = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
weights_sr = [2.0943951023931953, 2.0943951023931953, 2.0943951023931953, 2.0943951023931953, 2.0943951023931953, 2.0943951023931953]
```

## 3. Inspect convergence and the spectrum

```sh
python - <<'PY'
import json
import numpy as np

with np.load("build/nonlocal_cartesian/products.npz", allow_pickle=False) as data:
    assert bool(data["line_co_excitation_converged"])
    print("iterations", int(data["line_co_excitation_iterations"]))
    print("largest rate-balance error", data["line_co_excitation_relative_balance_error"].max())
    print("profile area range", float(data["line_co_excitation_minimum_profile_coverage"]),
          float(data["line_co_excitation_maximum_profile_coverage"]))

    fractions = data["line_co_population_fraction"]
    occupations = data["line_co_excitation_mean_photon_occupation"]
    ids = data["line_co_excitation_transition_ids"]
    print("world-grid fraction shape", fractions.shape)
    print("excitation transition IDs", ids)
    print("world-grid occupation shape", occupations.shape)
    print("upper-level fraction range", fractions[..., 1].min(), fractions[..., 1].max())

    metadata = json.loads(data["metadata_json"].item())
    for view in ("pz", "px"):
        prefix = f"view_{view}__line_co"
        contrast = data[f"{prefix}_contrast_iquv"]
        velocity = data[f"{prefix}_velocity_receding_m_s"]
        line_intensity = contrast[0, ..., 0]
        integrated = np.trapezoid(line_intensity, velocity, axis=0)
        print(view, metadata["products"][f"{prefix}_contrast_iquv"]["axes"])
        print("integrated Stokes I contrast map", integrated)
PY
```

The populations live on the world grid, with axes `(x, y, z, level)` and a zero-based level axis ordered as in the catalog. The excitation mean photon occupation is dimensionless with axes `(x, y, z, excitation_transition)`. It is the profile and angular average of $c^2 I_\nu/(2h\nu_0^3)$. Read `line_co_excitation_transition_ids` and `line_co_excitation_rest_frequency_hz` to identify its last axis. The camera and excitation each have one transition in this example. In a multilevel run their transition lists can have different lengths.

The scalar camera cube has axes `(transition, channel, camera_x, camera_y, stokes)` and specific intensity in W m⁻² Hz⁻¹ sr⁻¹. The `transition` axis follows `lines.co.transitions`. The array suffix `_iquv` denotes absolute emergent intensity, and `_contrast_iquv` subtracts the incident camera field. The scalar continuum-free camera has only Stokes I for an unpolarized incident field. The integral above is specific intensity integrated over a velocity variable in m s⁻¹. Apply your observational convention explicitly if you need integrated brightness in K km s⁻¹.

`line_co_excitation_converged` is a single flag for the coupled solution. The rate error has one entry per cell. The output also retains the global minimum and maximum profile areas. These are numerical diagnostics. In a vacuum with zero molecule density and zero collision rates, the solver reports zero fractions by convention. The ray still transports radiation through vacuum.

For the checked-in basic grids on CPU with JAX 0.12.1 FP64, the example converges in 13 iterations. The largest rate-balance error is about $8.7\times10^{-12}$ and the upper-level fraction spans about 0.387 to 0.507. Minor rounding differences across platforms are expected.

## 4. Refine the model and diagnose failures

This command increases angle and spectral resolution at fixed material inputs and saves the finer result separately. It leaves the two cameras on their original spectral grid.

```sh
jaxpolrt forward --config examples/nonlocal_cartesian.toml \
  --set 'lines.co.nonlocal_excitation.polar_order=4' \
  --set 'lines.co.nonlocal_excitation.azimuth_count=8' \
  --set 'lines.co.nonlocal_excitation.channels=177' \
  --set 'run.output="../build/nonlocal_cartesian/refined.npz"'
```

Compare the refined and basic `line_co_population_fraction` and `view_pz__line_co_contrast_iquv` arrays. To isolate angular and spectral errors, refine only one grid at a time. The cell-centered excitation rule uses exact transport along the central homogeneous chord of each voxel for each ordinate. The transverse variation of the mean intensity within a voxel is sampled by that chord, so spatial refinement is also necessary for a large gradient across one cell.

To isolate within-cell quadrature, keep the angular rule and cameras fixed. Omit the layout override to compare the flattened compact representation at the same order.

```bash
jaxpolrt forward --config examples/nonlocal_cartesian.toml \
  --set lines.co.nonlocal_excitation.chord_order=2 \
  --set 'lines.co.nonlocal_excitation.chord_layout="grouped"' \
  --set 'run.output="../build/nonlocal_cartesian/chords.npz"'
```

To compare with the local escape-probability closure, keep the material and camera settings and supply a local velocity-coherent length. The one-cell length below is a controlled comparison for this fixture. The choice of length affects the local result.

```sh
jaxpolrt forward --config examples/nonlocal_cartesian.toml \
  --set 'lines.co.mode="escape_probability"' \
  --set 'lines.co.nonlocal_excitation=false' \
  --set 'lines.co.escape_length_m=1e14' \
  --set 'run.output="../build/nonlocal_cartesian/local.npz"'
```

Compare the upper-level fraction at each voxel and the velocity-integrated camera maps. This comparison measures how the choice of excitation physics affects the observables. For a numerical validation of the non-local solve, use the angular, channel and spatial refinement comparisons or the matched independent reference on the milestone page.

```sh
python - <<'PY'
from pathlib import Path
import numpy as np

directory = Path("build/nonlocal_cartesian")
prefix = "view_pz__line_co"

def map_and_upper_fraction(filename):
    with np.load(directory / filename, allow_pickle=False) as data:
        intensity = data[f"{prefix}_contrast_iquv"][0, ..., 0]
        velocity = data[f"{prefix}_velocity_receding_m_s"]
        return np.trapezoid(intensity, velocity, axis=0), data["line_co_population_fraction"][..., 1]

basic_map, basic_upper = map_and_upper_fraction("products.npz")
for filename in ("refined.npz", "local.npz"):
    intensity, upper = map_and_upper_fraction(filename)
    peak_error = np.max(np.abs(intensity - basic_map)) / np.max(np.abs(basic_map))
    print(filename, "peak-normalized map difference", peak_error,
          "largest upper-fraction difference", np.max(np.abs(upper - basic_upper)))
PY
```

For this fixture, the simultaneous frequency and angle refinement changes the `+z` integrated map by 2.5% of its basic peak intensity. The local length choice changes it by 19.8%. Use a finer angular rule when the 2.5% difference matters for the science question.

| Symptom | What to check |
| --- | --- |
| The reported minimum profile area is low | Broaden the excitation limits and keep channel spacing fine enough to represent the narrowest Gaussian. The camera velocity range can remain unchanged. |
| The maximum profile area is high, or widening the grid makes the error worse | Increase the excitation channel count. A narrow line may be under-resolved by the current channel spacing. |
| The nonlinear solver reaches its iteration limit | Check the profile diagnostics and the case's optical depths and radiation. Increase `max_iterations` for a slowly converging passive case and check the rate residual before using the result. The default is 500. |
| Changing angle or channel resolution changes the answer despite a small rate residual | Continue the resolution comparison. The rate residual measures the discrete equations at the chosen resolution. |
| A gradient is non-finite while the solution converges | Check the physical perturbation, the fixed vacuum mask and the linear solve. The tangent and adjoint independently test their equation residuals. Increase `linear_max_iterations`, which controls the Krylov iteration budget, for difficult linear systems and check gradients against finite differences. |
| A preparation step needs more memory | Start with a smaller crop and fewer angular ordinates. `ray_batch_size` changes the number of cells in a transport tile. The prepared Cartesian ray paths still store geometry for all directions. |

The CLI reports an unconverged non-local solution as a failure. The Python result retains convergence and balance diagnostics. The rate model requires passive lines and valid spectral coverage. Its accepted solution can have a transition with zero net opacity and finite spontaneous emission.

## 5. Differentiate a camera observable

The same configuration can be used in a traced Python workflow. Prepare the catalogs and non-local geometry once outside JIT. The example varies the CO abundance field by a scalar factor and differentiates an integrated Stokes I contrast. The geometry, velocity quadrature and vacuum topology are held fixed. [Continuous parameters](../forward.md#continuous-forward-parameters)

```sh
python - <<'PY'
import jax
import jax.numpy as jnp
from jaxpolrt import (
    load_config, load_forward_fields, prepare_line_catalogs,
    prepare_nonlocal_geometry, render_forward,
)

jax.config.update("jax_enable_x64", True)
config = load_config("examples/nonlocal_cartesian.toml")
fields = load_forward_fields(config)
catalogs = prepare_line_catalogs(config)
geometry = prepare_nonlocal_geometry(config, fields)

def integrated_intensity(abundance_scale):
    perturbed = {**fields, "co_abundance_per_h2": fields["co_abundance_per_h2"] * abundance_scale}
    products = render_forward(config, perturbed, line_catalogs=catalogs, nonlocal_geometry=geometry)
    prefix = "view_pz__line_co"
    mean_spectrum = products[f"{prefix}_contrast_iquv"][0, ..., 0].mean(axis=(1, 2))
    return jnp.trapezoid(mean_spectrum, x=products[f"{prefix}_velocity_receding_m_s"])

value_and_gradient = jax.jit(jax.value_and_grad(integrated_intensity))
value, gradient = value_and_gradient(1.0)
print("integrated Stokes I contrast", float(value))
print("derivative per unit abundance scale", float(gradient))

for step in (1e-3, 1e-4):
    above, _ = value_and_gradient(1.0 + step)
    below, _ = value_and_gradient(1.0 - step)
    finite_difference = (above - below) / (2 * step)
    print("step", step, "relative derivative difference", float(abs(finite_difference / gradient - 1)))
PY
```

The automatic derivative includes the change of the converged coupled level populations and their effect on the ordered camera transfer. The example's derivative is about $2.14\times10^{-15}$ in integrated-intensity units per unit abundance scale. Compare it with the centered finite differences. Decrease the step until the difference stabilizes. Crossing from an empty cell into a populated cell changes the vacuum topology. This tutorial varies the positive abundance field on an unchanged grid.

To check a weak gradient, add `linear_tolerance = 1e-12` to `[lines.co.nonlocal_excitation]` and rerun the Python calculation in FP64 with the same abundance steps and nonlinear tolerance. Compare the gradient and its finite differences with the first run. This setting controls the implicit derivative solves. A forward-only CLI run evaluates no gradients. The [automatic rate-block preconditioner](../nonlocal_cartesian.md#local-rate-blocks-in-the-implicit-solve) can reduce repeated 3D transport in a multilevel calculation. It adds one small matrix per voxel during differentiation.

## Adapt a polarized line configuration

Start with a collision-enabled M19 `zeeman_escape_probability` line, its matching `zeeman_catalog`, and the scene's XYZ `magnetic_field` in tesla. Change the mode to `zeeman_nonlocal`, remove `escape_length_m`, and set `excitation_radiation = "blackbody"` or omit that key to use the default. Add `[lines.<name>.nonlocal_excitation]` with a resolved excitation velocity grid and suitable angular quadrature. Keep the camera velocity grid, selected transitions and Zeeman patterns under the same line group. The camera combines the selected polarized transitions in one window and returns axes `(channel, camera_x, camera_y, stokes)`. Its excitation diagnostics retain the complete radiative-transition list used for the scalar rate equations. The M19 guide provides OH gas and Zeeman catalog settings. [M19 non-LTE Zeeman examples](../forward.md#non-lte-polarized-spectra)

## Physical scope

- M20 solves steady scalar multilevel statistical equilibrium with line photons exchanged between cells, velocity-shifted Gaussian profiles, and complete redistribution within each retained transition. Each transition has a separate transfer window for the rate balance.
- `zeeman_nonlocal` uses these scalar parent-level populations in the polarized Zeeman camera. It uses the `zeeman_catalog`, component patterns and statistical populations within each magnetic sublevel manifold described in the M19 guide. It is appropriate when the excitation can be modeled with scalar unsplit lines. Strong splitting or a polarized pump may require magnetic-sublevel rate equations.
- The non-local excitation stage uses open blackbody boundaries. Dust or stellar continuum transport, transition overlap and maser feedback inside that rate balance are outside this implementation. The camera's line-window thermal dust settings can still be supplied as separate inputs after solving the populations.
- Geometry is prepared for a regular Cartesian grid. Use new geometry when changing the grid shape, cell spacing or angular rule. To model a molecular cloud with more levels or directions, check the rate residual, profile area, finite differences, spatial resolution and memory together.

[M19 non-LTE Zeeman camera and inputs](../forward.md#non-lte-polarized-spectra) · [Milestones and acceptance cases](../../benchmarks/milestones.md#forward-roadmap)
