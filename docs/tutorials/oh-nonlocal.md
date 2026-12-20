# How gas outside a sightline changes the OH Zeeman spectrum

English · [简体中文](oh-nonlocal.zh-CN.md)

Run two forward models. First compute Stokes V on one sightline. Then raise the gas density in one cell on an adjacent sightline by 1%. How can the spectrum change when the target ray misses the perturbed cell?

Molecules absorb line radiation arriving from other directions. A change nearby can therefore alter the excitation along the ray. JAXPolRT solves for statistical equilibrium and the radiation field across the cloud, then transports all four Stokes components through those populations in depth order. At fixed temperature, velocity, magnetic field and OH/H₂ abundance, the density perturbation changes both the collider and OH number densities.

## 1. Generate a spectrum from files

[Install JAXPolRT and get the matching examples](../../README.md#quick-start), then work from the repository root. The generator uses NumPy and the base install suffices for the forward runs. All inputs are generated locally.

```sh
python examples/oh_nonlocal_scene.py
jaxpolrt forward --config examples/oh_nonlocal.toml --print-config
jaxpolrt forward --config examples/oh_nonlocal.toml
```

The [generator](../../examples/oh_nonlocal_scene.py) writes SI fields in `cloud.npz`, a LAMDA-format gas table `gas.dat` and a magnetic component table `splitting.dat` under `build/oh_nonlocal/`. A successful run writes `products.npz` there. Relative paths in the [TOML](../../examples/oh_nonlocal.toml) resolve from the configuration directory. To use another cloud, pass `--set 'input.path="/path/to/cloud.npz"'`. On a repeat run choose a new filename with `--set 'run.output="../build/oh_nonlocal/repeat.npz"'` or explicitly replace the previous output with `--set run.overwrite=true`.

| Setting in this example | Physical meaning |
| --- | --- |
| `density`, `gas_temperature_k`, `velocity`, `magnetic_field` | The 2×2×3 world grid has cubic cells of side 2×10¹⁴ m. Density is in kg m⁻³, gas temperature is 10 K, velocities are in m s⁻¹ and fields are in T. Vector components occupy the last axis in (x,y,z) order. |
| `lines.oh.mode = "zeeman_nonlocal"` | Two parent levels and transition 3 at 1667.359 MHz. Thermal and microturbulent variances add, with a microturbulent standard deviation of 42 m/s. |
| `lines.oh.nonlocal_excitation` | The incoming radiation on all six faces is a 2.725 K blackbody. The scalar, unsplit Gaussian line sets excitation using 12 directions and 81 samples over ±850 m/s. |
| `observation` | The camera has a separate grid of 51 channels over ±500 m/s. The transverse field turns with depth, producing Q and U. The longitudinal component is +14.4 μG. Transfer includes finite optical depth, natural damping and dispersion. |

## 2. Check camera orientation and convergence first

```python
import json
import numpy as np

with np.load("build/oh_nonlocal/products.npz", allow_pickle=False) as data:
    meta = json.loads(data["metadata_json"].item())
    assert data["line_oh_excitation_converged"].item()
    print(meta["camera_axes_in_world"], meta["stokes_order"])
    print("max residual", data["line_oh_excitation_relative_balance_error"].max())
    print("populations", data["line_oh_population_fraction"].shape)
    velocity = data["line_oh_velocity_receding_m_s"]
    contrast = data["line_oh_contrast_iquv"]
    print("cube", contrast.shape)
    print("peak |I,Q,U,V| at (0,0)", np.max(np.abs(contrast[:, 0, 0, :]), axis=0))
```

`los_axis="+z"` points from the observer into the cloud. Positive velocity and magnetic field point away from the observer. Photons travel along −z to the camera. Its basis is (−x,+y,−z), so zero-based image pixel `(0,0)` crosses world column `(1,0,z)` in order z = 2, 1, 0. World cell `(0,0,1)` lies one column over. Check the basis in the metadata again if you change views.

`line_oh_population_fraction` has world axes (x,y,z,level). The last axis of `line_oh_excitation_mean_photon_occupation` indexes transitions. The camera cube has shape `(51,2,2,4)` with axes (channel,image x,image y,IQUV) and units of W m⁻² Hz⁻¹ sr⁻¹. `line_oh_iquv` includes incident radiation. `line_oh_contrast_iquv` gives the difference from that boundary. Only I differs physically for this unpolarized background. Read the contrast directly for weak signals.

## 3. Change one cell and solve the entire cloud again

Run this snippet independently from the repository root. The two solves share catalogs and fixed geometry. Each computes its own excitation. They require no loss function, backpropagation or parameter fitting.

```python
import jax
import jax.numpy as jnp
import numpy as np
import jaxpolrt as rt

jax.config.update("jax_enable_x64", True)
cfg = rt.load_config("examples/oh_nonlocal.toml")
fields = rt.load_forward_fields(cfg)
catalogs = rt.prepare_line_catalogs(cfg)
geometry = rt.prepare_nonlocal_geometry(cfg, fields)
density = jnp.asarray(fields["density"])

@jax.jit
def spectrum(scale):
    rho = density.at[0, 0, 1].multiply(scale)
    result = rt.render_forward(
        cfg, dict(fields, density=rho),
        line_catalogs=catalogs, nonlocal_geometry=geometry,
    )
    return result["line_oh_contrast_iquv"][:, 0, 0, 3], result["line_oh_excitation_converged"]

v0, ok0 = spectrum(1.0)
v1, ok1 = spectrum(1.01)
assert bool(ok0 & ok1)
delta = np.asarray(v1 - v0)
print("peak |delta V| / peak |V| (%)", 100 * np.max(np.abs(delta)) / np.max(np.abs(v0)))
```

Compare the absolute peak of the difference spectrum with the absolute peak of the original V spectrum. They can occur in different channels. This ratio quantifies the response to this particular perturbation. Dividing by V channel by channel would be ill-defined at a zero crossing. A local model with a fixed escape length uses only local inputs to set excitation, so the target spectrum should stay unchanged. [Independent reference, local control and spectra](../../benchmarks/milestones.md#m22-oh)

**Refine the excitation angles.** The 12 directions in this example are useful for checking the implementation. The small off-ray signal is more sensitive to quadrature. Neither the balance residual nor the peak of V alone establishes angular convergence. This command uses 8×24 = 192 directions on the same cloud. To compare the two-run response, also pass these two overrides to `load_config` in the Python snippet and prepare the geometry again.

```sh
jaxpolrt forward --config examples/oh_nonlocal.toml \
  --set lines.oh.nonlocal_excitation.polar_order=8 \
  --set lines.oh.nonlocal_excitation.azimuth_count=24 \
  --set 'run.output="../build/oh_nonlocal/fine.npz"'
```

## 4. Recognize failure and model limits

Deliberately limit the solver to one iteration and use a fresh output path. Expect a nonzero exit, a non-local excitation failure message and no output file for this example. For production inputs inspect the maximum balance residual and the range of integrated profiles. For missing wings widen the excitation window and increase its channel count to preserve resolution.

```sh
jaxpolrt forward --config examples/oh_nonlocal.toml \
  --set lines.oh.nonlocal_excitation.max_iterations=1 \
  --set 'run.output="../build/oh_nonlocal/rejected.npz"'
```

The [pinned POLARIS OH tables](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas) `oh@hfs.dat` and `oh@hfs_zeeman.dat` supply the spectroscopy. Levels 2 and 4 become 1 and 2 with separation set by the rest frequency. OH/H₂ = 10⁻⁵ and the illustrative downward collision coefficient of 3×10⁻¹² cm³ s⁻¹ at 10 K give appreciable optical depth. Magnetic sublevels have statistical populations. Splitting enters only the camera. Real OH clouds require checks on level truncation, collision data, pumping and angular and spectral refinement. The example excludes magnetic sublevel alignment, maser amplification and feedback of the split profiles on excitation. [Excitation assumptions and equations](../nonlocal_cartesian.md) · [Multiview CO tutorial](nonlocal-3d.md)
