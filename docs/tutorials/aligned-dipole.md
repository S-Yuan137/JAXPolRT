# Render polarization from an aligned-grain cloud

English · [简体中文](aligned-dipole.zh-CN.md)

This example propagates two continuum bands through a cloud with a grain frame that twists along the line of sight. A compact source behind the cloud illuminates it and appears in the camera. The model combines polarized absorption and thermal emission, birefringence, and repeated electric-dipole scattering. Here the optical coefficients illustrate the transport, and the density, temperature and grain frame are prescribed. [Optical format and equations](../aligned_dipole.md)

## Generate and run a scene

Use Python 3.12 or later. From the repository root, install the package if it is new to your environment. JAXPolRT uses JAX 0.12.1.

```sh
python -m pip install -e .
python examples/aligned_dipole_scene.py
jaxpolrt forward --config examples/aligned_dipole.toml --print-config
jaxpolrt forward --config examples/aligned_dipole.toml
```

The generator writes `cloud.npz` and `optical_model.npz` under `build/aligned_dipole`. The last command produces `products.npz` in the same directory. The scene is a $3^3$ rectangular SI voxel grid, with nonuniform density and temperature and a biaxial grain frame that tilts and twists. For an initially unpolarized test beam, the effective column optical depth $-\log(I_\mathrm{out}/I_\mathrm{in})$ spans 0.70–1.07 at 230 GHz and 0.95–1.45 at 345 GHz without local emission. The photon's travel direction is $-z$ because `los_axis = "+z"` points away from the observer. The source enters from the +z side. Direct stellar light starts unpolarized and the twisting foreground produces Q, U and V. [Example TOML](../../examples/aligned_dipole.toml) · [Scene generator](../../examples/aligned_dipole_scene.py) · [Observer convention](../forward.md#observer-convention)

## Supply different optical data

The shared `[illumination]` section selects the model. Supply an optical model file through `optical_model` and set the observation band grid in Hz. Input paths are relative to the TOML directory. For example, these are the settings that select the generated files.

```toml
[input]
format = "npz"
path = "../build/aligned_dipole/cloud.npz"

[illumination]
phase_function = "aligned_dipole"
frequencies_hz = [2.30e11, 3.45e11]
optical_model = "../build/aligned_dipole/optical_model.npz"
ray_batch_size = 8
```

CLI overrides are TOML values. Use a different output path when trying a model and keeping previous products.

```sh
jaxpolrt forward --config examples/aligned_dipole.toml \
  --set 'illumination.optical_model="/absolute/path/to/my_dipoles.npz"' \
  --set 'run.output="../build/aligned_dipole/custom.npz"'
```

The model archive requires `frequency_hz`, `absorption_tensor_m2_kg` and `scattering_jones_real_sqrt_m2_kg`. Supply `retardance_tensor_rad_m2_kg` and `scattering_jones_imag_sqrt_m2_kg` when present in your optical model. Use the same mass basis as the scene density. The absorption tensor has axes `(frequency, 3, 3)` and the Jones amplitudes have axes `(frequency, channel, 3, 3)`. Each channel is a complex scattering amplitude. Complete angular scattering and its associated loss are derived from the same amplitudes. A model with no elastic scattering uses an all-zero channel. [Units, tensors and validation](../aligned_dipole.md#optical-model-and-grain-frame)

The scene contains `density` in kg m⁻³, `cell_size_m` in m and `dust_temperature_k` in K. Supply grain frames as `illumination_grain_frame`, either a single proper rotation or a rotation per voxel with axes `(world_x, world_y, world_z, 3, 3)`. The columns contain the body axes in world coordinates. The input also permits cell-wise optical coefficients through the `illumination_`-prefixed native arrays. Set stellar positions in world XYZ metres through `[illumination.sources.<name>]`. This example gives a luminosity per configured band in W Hz⁻¹. The same workflow supports a source spectrum file, blackbody inputs, multiple named sources and directional face illumination. [Sources and boundary files](../forward.md#illumination-from-toml-and-model-files)

## Inspect the Stokes products

Every image has axes `(band, camera_x, camera_y, stokes)` in IQUV order and units W m⁻² Hz⁻¹ sr⁻¹. The total image `illumination_iquv` is the sum of the diffuse and direct images. The diffuse part includes thermal emission, scattered light and transmitted boundary illumination. The direct part includes polarized attenuation of unresolved stellar images along their own foreground paths. The contrast image subtracts the unattenuated diffuse boundary. Camera $+x$ defines positive Q.

```sh
python - <<'PY'
import json
import numpy as np

with np.load("build/aligned_dipole/products.npz", allow_pickle=False) as archive:
    assert archive["illumination_converged"].all()
    assert archive["illumination_camera_valid"].all()
    print("bands in GHz", archive["illumination_frequency_hz"] / 1e9)
    print("solve residual", archive["illumination_relative_residual"])
    print("angular conservation defect", archive["illumination_angular_conservation_error"])
    i, q, u, v = np.moveaxis(archive["illumination_diffuse_iquv"], -1, 0)
    p_linear = np.divide(np.hypot(q, u), i, out=np.full_like(i, np.nan), where=i > 0)
    p_circular = np.divide(v, i, out=np.full_like(i, np.nan), where=i > 0)
    print("largest linear fraction", np.nanmax(p_linear, axis=(1, 2)))
    print("signed circular fraction ranges", np.nanmin(p_circular, axis=(1, 2)),
          np.nanmax(p_circular, axis=(1, 2)))
    print("sky basis in world XYZ", json.loads(archive["metadata_json"].item())["camera_axes_in_world"])
PY
```

At each frequency, the solve residual measures agreement with the discrete multiple-scattering equation. The angular diagnostic measures the quadrature identity for integrated dipole scattering loss and emission. The default six-axis rule can satisfy the energy identity while object structure still changes when more paths are sampled. [Diagnostic definitions](../aligned_dipole.md#iteration-angular-quadrature-and-diagnostics)

With the six-axis rule, the two example bands have peak diffuse linear fractions of 12.85% and 9.47%. Signed diffuse V/I spans +7.19% to +12.91% at 230 GHz and +6.96% to +13.00% at 345 GHz. These values describe the illustrative material and source in this scene.

For a quick view of signed polarization, plot the second band's diffuse Q, U and V using the same color scale. The image stores x first, so transpose each map to put camera x along the horizontal axis. With Matplotlib installed, run

```sh
python -m pip install -e '.[prototype]'
python - <<'PY'
import matplotlib.pyplot as plt
import numpy as np

with np.load("build/aligned_dipole/products.npz", allow_pickle=False) as archive:
    maps = archive["illumination_diffuse_iquv"][1, ..., 1:]
    frequency = archive["illumination_frequency_hz"][1] / 1e9
limit = np.max(np.abs(maps))
fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout="constrained")
for index, (ax, label) in enumerate(zip(axes, ("Q", "U", "V"), strict=True)):
    plotted = ax.imshow(maps[..., index].T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set(title=f"Stokes {label}", xlabel="Camera x pixel", ylabel="Camera y pixel")
fig.colorbar(plotted, ax=list(axes), label="W m⁻² Hz⁻¹ sr⁻¹")
fig.suptitle(f"Diffuse polarization at {frequency:g} GHz")
fig.savefig("build/aligned_dipole/diffuse_quv.png", dpi=140)
PY
```

## Refine the angle rule

Use custom unit photon directions in XYZ and positive weights in steradians that sum to $4\pi$. The following command replaces the default six axes with two Gauss–Legendre polar nodes and eight azimuths. It also selects four volume rays per working block. Changing the block size controls memory and execution time for a fixed discretization.

```sh
python - <<'PY'
import json
import subprocess

import numpy as np

mu, w_mu = np.polynomial.legendre.leggauss(2)
phi = 2 * np.pi * np.arange(8) / 8
directions = [[np.sqrt(1-m*m)*np.cos(p), np.sqrt(1-m*m)*np.sin(p), m] for m in mu for p in phi]
weights = np.repeat(w_mu, phi.size) * (2*np.pi/phi.size)
subprocess.run([
    "jaxpolrt", "forward", "--config", "examples/aligned_dipole.toml",
    "--set", f"illumination.directions={json.dumps(directions)}",
    "--set", f"illumination.weights_sr={json.dumps(weights.tolist())}",
    "--set", "illumination.ray_batch_size=4",
    "--set", 'run.output="../build/aligned_dipole/refined.npz"',
], check=True)

with np.load("build/aligned_dipole/products.npz") as coarse, np.load("build/aligned_dipole/refined.npz") as fine:
    c = coarse["illumination_diffuse_iquv"]
    f = fine["illumination_diffuse_iquv"]
    relative = np.max(np.abs(f - c), axis=(1, 2)) / np.max(np.abs(f), axis=(1, 2))
    print("maximum change over respective Stokes peaks", relative)
PY
```

In the example the 16-angle rule changes the 345 GHz diffuse I, Q, U and V maps by up to 3.5%, 37%, 21% and 6.9% of their respective refined peaks. The conservation diagnostics remain near roundoff at both resolutions. Compare individual Stokes maps, the angular diagnostic and the solve residual. Continue to finer rules until the observables of interest are stable. For a resolved cloud, vary the voxel size separately. A narrow external boundary beam also needs directions within its angular support.

## Differentiate a physical parameter

Build fixed geometry once from the same TOML. Then use a positive factor to scale the absorption tensor at both bands. The derivative of mean diffuse I includes thermal emission, attenuation of direct and diffuse light, and the change in the solved scattering field.

```sh
JAX_ENABLE_X64=1 python - <<'PY'
import jax
import jax.numpy as jnp
import numpy as np
from jaxpolrt import load_config, load_forward_fields, prepare_forward_illumination, render_forward

config = load_config("examples/aligned_dipole.toml")
fields = load_forward_fields(config)
geometry = prepare_forward_illumination(config, fields)
with np.load(config.illumination.optical_model, allow_pickle=False) as optics:
    absorption = jnp.asarray(optics["absorption_tensor_m2_kg"])

@jax.jit
def mean_diffuse_i(factor):
    scene = {**fields, "illumination_absorption_tensor_m2_kg": factor * absorption}
    products = render_forward(config, scene, illumination=geometry)
    return products["illumination_diffuse_iquv"][0, ..., 0].mean()

value, derivative = jax.value_and_grad(mean_diffuse_i)(1.0)
step = 1e-4
difference = (mean_diffuse_i(1 + step) - mean_diffuse_i(1 - step)) / (2 * step)
print("value, JAX derivative and centered difference", float(value), float(derivative), float(difference))
np.testing.assert_allclose(derivative, difference, rtol=3e-5)
PY
```

The example gives a mean diffuse I of $5.466\times10^{-17}$ W m⁻² Hz⁻¹ sr⁻¹ and an absorption-scale derivative of $2.530\times10^{-17}$ in the same units. The centered difference agrees to about $2.8\times10^{-10}$ relative in FP64. `mean_diffuse_i` takes a continuous coefficient with the optical bands and topology fixed. To vary a grain orientation, use a rotation parameterization that maintains proper orthogonal axes. [Aligned-dipole reference](../aligned_dipole.md) · [Tutorials by module](README.md)
