# Polarized scattering from tabulated dust models

English · [简体中文](tabulated-mueller.zh-CN.md)

This tutorial renders a small cloud with prescribed dust temperatures, an external compact continuum source and a two-band Mueller phase table. It uses the same `jaxpolrt forward` command as the Rayleigh and molecular-line examples. The scene and dust table are generated locally. [Forward configuration](../forward.md#illumination-from-toml-and-model-files)

## 1. Generate the scene and run the camera

Use Python 3.12 or later. Install from the repository root if the checkout is new. The package selects JAX 0.12.1. Continue from the generator command if JAXPolRT is already installed. [Example TOML](../../examples/mueller_scattering.toml) · [Scene generator](../../examples/mueller_scattering_scene.py)

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/mueller_scattering_scene.py
jaxpolrt forward --config examples/mueller_scattering.toml --print-config
jaxpolrt forward --config examples/mueller_scattering.toml
```

The generator creates `cloud.npz`, `optical_model.npz` and `compact_source.npz` under `build/mueller_scattering`. The last command writes `products.npz` in the same directory. `--print-config` displays the resolved paths and settings. File paths in the TOML are relative to that file. For a new run, choose a separate `run.output` or set `run.overwrite = true` for an existing product you intend to replace.

The cloud is a regular $3^3$ grid with nonuniform density and temperature. Its total optical depth along the camera columns spans 0.36–0.71 at 230 GHz and 0.64–1.26 at 345 GHz. `los_axis = "+z"` means that positive world $z$ points away from the observer. Photons reach the camera along $-z$. The compact source is behind the cloud along this view. Use an optical model and source spectrum for your material and target when interpreting an observation.

`cloud.npz` stores `density` in kg m⁻³ and `dust_temperature_k` in K on `(world_x, world_y, world_z)`. `cell_size_m` gives one spacing per world axis in metres. To move the source, change `illumination.sources.compact.position_m`, also in world XYZ metres. To change its spectrum, supply an NPZ with one-dimensional `frequency_hz` and `spectral_luminosity_w_hz`. For a cluster, declare more named sources with their own positions and spectra. [Source and boundary settings](../forward.md#illumination-from-toml-and-model-files)

## 2. Supply a dust model

Set `phase_function = "mueller"` and point `optical_model` to a NumPy NPZ file in `[illumination]`. To swap models while keeping the scene and source, override that file and the output on the command line. [Scene and file conventions](../forward.md#illumination-from-toml-and-model-files)

```sh
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'illumination.optical_model="/path/to/dust_optics.npz"' \
  --set 'run.output="../build/mueller_scattering/custom.npz"'
```

The `optical_model` archive contains these arrays.

| Key | Shape | Units and ordering |
| --- | --- | --- |
| `frequency_hz` | `(n_frequency,)` | Hz, strictly increasing, covering the requested `illumination.frequencies_hz` bands. |
| `kappa_abs_m2_kg` | `(n_frequency,)` | Nonnegative absorption in m² kg⁻¹. |
| `kappa_sca_m2_kg` | `(n_frequency,)` | Nonnegative total scattering in m² kg⁻¹. |
| `scattering_cosine` | `(n_mu,)` | Dimensionless $\mu=\hat n_{\rm in}\cdot\hat n_{\rm out}$, strictly increasing from exactly −1 to +1. |
| `mueller_matrix` | `(n_frequency, n_mu, 4, 4)` | Dimensionless phase matrix in IQUV order. Rows index outgoing Stokes, columns index incoming Stokes. Entries are signed. |

Use the same mass basis for both mass opacities and `density` in the scene. For example, using a gas-plus-dust mass density requires opacities per unit gas-plus-dust mass. The scalar extinction coefficient is $\rho(\kappa_{\rm abs}+\kappa_{\rm sca})$. Thermal emission uses $\rho\kappa_{\rm abs} B_\nu(T_{\rm dust})$. The example supplies `dust_temperature_k` in the scene archive. An `illumination_temperature_k` field can override it. `[illumination].temperature_k` supplies a fallback when the scene has no matching temperature field.

The array interface also accepts `illumination_scattering_cosine` and `illumination_mueller_matrix` in the scene mapping or NPZ. The matrix may be shared across bands with shape `(n_mu, 4, 4)` or supplied in configured band order with shape `(n_band, n_mu, 4, 4)`. Supply the absorption and scattering opacities as scalars or per-band values in TOML when using this route without `optical_model`.

### Normalization and polarization basis

The phase table applies to randomly oriented, mirror-symmetric particles. It depends on the scattering angle only. The table uses **positive Q perpendicular to the scattering plane** for both rays. Each ray's second sky axis is its propagation direction crossed with its first sky axis. The solver rotates from the incoming sky basis to the scattering basis, applies the table, and rotates into the outgoing sky basis. The camera still uses positive Q along camera x. `camera_axes_in_world` in `metadata_json` records that basis.

Use the mirror-symmetric form below, with one-based indices. In particular, $P_{34}$ maps incident V into outgoing U and $P_{43}=-P_{34}$ maps incident U into outgoing V.

$$
P(\mu)=
\begin{pmatrix}
P_{11}&P_{12}&0&0\\
P_{12}&P_{22}&0&0\\
0&0&P_{33}&P_{34}\\
0&0&-P_{34}&P_{44}
\end{pmatrix}.
$$

At $\mu=\pm1$, the scattering plane is arbitrary. Supply $P_{12}=P_{34}=0$ and $P_{22}=\pm P_{33}$ at the respective ends. The loader checks those limits, the block structure, and whether each matrix represents a physical mixture of polarization transformations. For a source table with positive Q parallel to the plane and the same V convention, rotate both bases by 90 degrees. This changes the table as $P_\perp = D P_\parallel D$ with $D=\operatorname{diag}(1,-1,-1,1)$. Check the circular-polarization convention of your source data before converting.

The solver uses the phase table with angular weights divided by $4\pi$. Normalize every band to

$$
\frac{1}{2}\int_{-1}^{1}P_{11}(\mu)\,d\mu=1.
$$

Compute the integral with `0.5 * np.trapezoid(mueller_matrix[..., 0, 0], scattering_cosine, axis=-1)`. It is exact for the piecewise-linear interpolant. The loader checks this normalization with a tolerance of $10^{-6}$ and retains the supplied values. It interpolates linearly in frequency within the file range. Ray directions use linear interpolation in $\mu$ within each band. If a model gives an angle differential cross-section matrix, the corresponding dimensionless table is $4\pi$ times that matrix divided by the total scattering cross section for the same band.

The generated table combines a Rayleigh matrix and an isotropic depolarizer. The phase mixture fractions assigned to Rayleigh scattering are 0.80 at 230 GHz and 0.55 at 345 GHz. The generator normalizes its sampled Rayleigh component with the trapezoid rule before mixing. The table sets $P_{34}=0$, so the unpolarized source and thermal field produce zero Stokes V in this example. The full transport carries V when the input phase matrix couples it to the other Stokes components.

## 3. Read the Stokes images and convergence diagnostics

Each continuum image has axes `(frequency, x, y, stokes)` and SI units W m⁻² Hz⁻¹ sr⁻¹. `illumination_iquv` sums the direct stellar image and `illumination_diffuse_iquv`. The diffuse image includes scattered and thermal light and any transmitted diffuse boundary. `illumination_direct_iquv` collects rays from the point sources to the observer with extinction applied. Polarization fraction from the diffuse image therefore includes dilution by thermal emission. `illumination_contrast_iquv` subtracts the unattenuated boundary and is enabled in the example.

```sh
python - <<'PY'
import json
import numpy as np

with np.load("build/mueller_scattering/products.npz", allow_pickle=False) as data:
    assert np.all(data["illumination_converged"])
    assert np.all(data["illumination_camera_valid"])
    print("bands in GHz", data["illumination_frequency_hz"] / 1e9)
    print("radiation solve residuals", data["illumination_relative_residual"])
    print("angular conservation defects", data["illumination_angular_conservation_error"])

    diffuse = data["illumination_diffuse_iquv"]
    i, q, u, v = np.moveaxis(diffuse, -1, 0)
    polarization = np.divide(np.hypot(q, u), i, out=np.zeros_like(i), where=i > 0)
    print("diffuse polarization maxima", polarization.max(axis=(1, 2)))
    print("largest absolute diffuse V", np.abs(v).max())
    print("source pixels with direct flux", np.count_nonzero(data["illumination_direct_iquv"][0, ..., 0]))
    metadata = json.loads(data["metadata_json"].item())
    print("camera axes in world coordinates", metadata["camera_axes_in_world"])
    print("image metadata", metadata["products"]["illumination_diffuse_iquv"])
PY
```

The radiation solve residual measures agreement with the discrete transfer equation. The angular conservation defect measures how well the discrete *outgoing* solid-angle rule integrates the rotated phase matrix's first row. For each incident ordinate the integrated row should approach $(1,0,0,0)$, so energy is conserved independently of the incident polarization. The diagnostic takes the largest absolute row deviation over incoming ordinates and Stokes components. A small solve residual and a normalized continuous phase table can coexist with a larger discrete defect. The diagnostic describes angular quadrature, rather than a cloud's full boundary energy budget.

If a band fails, the CLI reports the first failing frequency, its equation residual and its angle integration defect. A strongly forward-peaked table can produce invalid Stokes values at coarse angular resolution even when its equation residual is small. Use the angular refinement below and recheck the Stokes images. [Solver acceptance checks](../mueller_cartesian.md#angular-conservation-and-solver-residual)

### Plot the signed linear polarization

With Matplotlib installed, plot the second band's diffuse Q and U on a common signed scale and show the linear polarization fraction. The archive stores x before y. The transpose puts camera x on the horizontal axis.

```sh
python -m pip install -e '.[prototype]'
python - <<'PY'
import matplotlib.pyplot as plt
import numpy as np

with np.load("build/mueller_scattering/products.npz", allow_pickle=False) as data:
    frequency_ghz = data["illumination_frequency_hz"][1] / 1e9
    i, q, u, v = np.moveaxis(data["illumination_diffuse_iquv"][1], -1, 0)

linear = np.divide(np.hypot(q, u), i, out=np.full_like(i, np.nan), where=i > 0)
limit = np.max(np.abs([q, u]))
fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
for ax, stokes, label in zip(axes[:2], (q, u), ("Q", "U"), strict=True):
    signed = ax.imshow(stokes.T, origin="lower", cmap="RdBu_r", vmin=-limit, vmax=limit)
    ax.set_title(label)
fig.colorbar(signed, ax=list(axes[:2]), label="W m⁻² Hz⁻¹ sr⁻¹")
fraction = axes[2].imshow(100 * linear.T, origin="lower", cmap="viridis", vmin=0)
axes[2].set_title("Linear polarization")
fig.colorbar(fraction, ax=axes[2], label="%")
for ax in axes:
    ax.set(xlabel="Camera x pixel", ylabel="Camera y pixel")
fig.suptitle(f"Diffuse emission at {frequency_ghz:g} GHz")
fig.savefig("build/mueller_scattering/polarization.png", dpi=140)
PY
```

## 4. Refine the angles and compare a physical model

The default uses the six axial photon directions with equal solid-angle weights. To compare the diffuse angular solution at finer resolution, pass both `illumination.directions` and `illumination.weights_sr`. Unit vectors represent photon propagation directions in world XYZ. Weights are positive and sum to $4\pi$. This example uses two Gauss–Legendre nodes in polar cosine and eight points in azimuth.

```sh
python - <<'PY'
import json
import subprocess
import numpy as np

mu, weight = np.polynomial.legendre.leggauss(2)
phi = 2 * np.pi * np.arange(8) / 8
directions = [
    [np.sqrt(1 - m*m) * np.cos(p), np.sqrt(1 - m*m) * np.sin(p), m]
    for m in mu for p in phi
]
weights = np.repeat(weight, phi.size) * (2 * np.pi / phi.size)
subprocess.run([
    "jaxpolrt", "forward", "--config", "examples/mueller_scattering.toml",
    "--set", 'illumination.volume_geometry="sweep"',
    "--set", f"illumination.directions={json.dumps(directions)}",
    "--set", f"illumination.weights_sr={json.dumps(weights.tolist())}",
    "--set", 'run.output="../build/mueller_scattering/refined.npz"',
], check=True)
PY
```

Here `"sweep"` propagates the full grid for each of the 16 diffuse directions while the camera stays fixed. To check the implementation, keep those 16 directions and weights, switch to `"streamed"` and save as `refined_streamed.npz`. Compare `illumination_diffuse_iquv` and `illumination_relative_residual` in both files. To check angular convergence, compare the six- and 16-direction solutions. [Sweep algorithm and memory cost](../scattering_scalability.md#oblique-sweeps)

Compare the angular conservation errors and the separate diffuse I, Q and U images. These are the approximate results for the supplied scene in FP64.

| Band | Angular defect, six directions | Angular defect, 16 directions | Peak diffuse linear polarization, six → 16 directions |
| --- | ---: | ---: | ---: |
| 230 GHz | $6.10\times10^{-6}$ | $9.79\times10^{-7}$ | 6.65% → 6.75% |
| 345 GHz | $4.20\times10^{-6}$ | $6.73\times10^{-7}$ | 4.38% → 4.74% |

The small angular defects coexist with visible changes in the peak polarization. Use successively finer angle grids and repeat the spatial comparison if gradients across cells are large. A forward peak in the phase table calls for enough points in both the tabulated angles and the angular quadrature. Refining the angle quadrature alone leaves interpolation error in a coarse phase table.

To isolate the choice of phase function, run the existing analytic Rayleigh model with the same scene, opacities and incident field. The table in the example contains an isotropic depolarizing contribution, so its polarization and intensity can differ physically from this Rayleigh comparison.

```sh
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'illumination.phase_function="rayleigh"' \
  --set 'run.output="../build/mueller_scattering/rayleigh.npz"'
```

| Symptom | What to check |
| --- | --- |
| The loader reports a phase normalization error | Check whether the input was a normalized phase matrix, a differential cross section, or a table tabulated per unit angle. Use the trapezoid integral in cosine and the same normalization for all matrix entries. |
| The loader reports invalid mirror symmetry, endpoint covariance or coherency | Inspect the table's IQUV order, plane convention and endpoint rows. Confirm that the underlying particle model is compatible with the angle-only mirror-symmetric interface. |
| The run converges but polarization changes when adding angles | Compare the individual Stokes maps at finer angular grids and check the phase table sampling near rapid angular structure. |
| The solver reports a failed band | Verify optical depths, opacities and the table's angular normalization. Use the retained diagnostics in Python when investigating a failed calculation. The CLI rejects failed bands before writing products. |

## 5. Differentiate the camera in Python

The shared Python interface accepts the same TOML. Prepare the illumination outside `jit`, then vary a continuous material input while holding the paths and table grid fixed. Here the parameter scales the scattering mass opacity at both bands. The observable is spatially averaged diffuse Stokes I in the first band. The derivative includes the change in the coupled multiple-scattering solution, attenuation of the incident light and camera transport.

```sh
JAX_ENABLE_X64=1 python - <<'PY'
import jax
import jax.numpy as jnp
import numpy as np
from jaxpolrt import load_config, load_forward_fields, prepare_forward_illumination, render_forward

config = load_config("examples/mueller_scattering.toml")
fields = load_forward_fields(config)
geometry = prepare_forward_illumination(config, fields)
with np.load(config.illumination.optical_model, allow_pickle=False) as optics:
    scattering = jnp.asarray(optics["kappa_sca_m2_kg"])

def mean_diffuse_i(scale):
    scene = {**fields, "illumination_kappa_sca_m2_kg": scale * scattering}
    products = render_forward(config, scene, illumination=geometry)
    return jnp.mean(products["illumination_diffuse_iquv"][0, ..., 0])

observable = jax.jit(mean_diffuse_i)
value, derivative = jax.value_and_grad(observable)(1.0)
step = 1e-4
finite_difference = (observable(1.0 + step) - observable(1.0 - step)) / (2 * step)
print(float(value), float(derivative), float(finite_difference))
PY
```

The FP64 example gives approximately $2.88843\times10^{-17}$ W m⁻² Hz⁻¹ sr⁻¹ for the observable and $7.80881\times10^{-18}$ in the same units for the derivative with respect to the dimensionless scale. The centered finite difference checks this derivative independently. When varying physical table entries in JAX, keep the prepared cosine nodes fixed and preserve the normalization, endpoint and coherency constraints in the parameterization.

This solver uses scalar extinction on a fixed Cartesian grid, steady elastic scattering, and a common angle-only phase matrix per band. The separate dust-polarization model uses supplied alignment and produces its own `dust_iquv` product. The three-dimensional solution stores diffuse IQUV at every cell and ordinate. Increasing the angular rule increases both the radiation state and the number of incident-to-outgoing direction pairs. Model grain temperatures and dust properties externally, then supply their material fields to the transport. [Tutorials by module](README.md) · [Milestone and validation cases](../../benchmarks/milestones.md#m21a-validation-for-tabulated-polarized-scattering)

## 6. Reduce the scattering workspace

Complete step 1 first. All 27 cells of the original scene scatter. Create a separate cloud with a vacuum layer, then solve that same new scene twice. Both table bands have positive scattering opacity, so the nonzero density count supplies the bound in this example. Count even very weak nonzero scattering in a physical model.

```sh
python - <<'PY'
from pathlib import Path
import numpy as np

root = Path("build/mueller_scattering")
with np.load(root / "cloud.npz") as source:
    cloud = dict(source)
cloud["density"][0] = 0.
np.savez(root / "masked.npz", **cloud)
print(np.count_nonzero(cloud["density"]))
PY
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'input.path="../build/mueller_scattering/masked.npz"' \
  --set 'run.output="../build/mueller_scattering/full.npz"'
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'input.path="../build/mueller_scattering/masked.npz"' \
  --set 'illumination.mueller_preconditioner="isotropic"' \
  --set illumination.mueller_active_cells=18 \
  --set 'run.output="../build/mueller_scattering/restricted.npz"'
python - <<'PY'
import numpy as np

images = []
for name in ("full", "restricted"):
    with np.load(f"build/mueller_scattering/{name}.npz") as result:
        assert result["illumination_converged"].all()
        print(name, result["illumination_relative_residual"])
        images.append(result["illumination_diffuse_iquv"])
print(np.max(np.abs(images[0] - images[1])) / np.max(np.abs(images[0])))
PY
```

Compare diffuse IQUV to keep the direct stellar signal from masking errors. The peak-relative difference on CPU in FP64 was about $4.6\times10^{-12}$. With a fresh output path and a bound of 17 the CLI refuses to write a product. For dense clouds omit `mueller_active_cells`. At high optical depth try `mueller_preconditioner = "isotropic"` alone, then test `krylov_restart = 4` and verify convergence. Refine the mesh if local escape and absorption are unresolved in every direction. [Equations and limits](../scattering_scalability.md#mueller-solver-controls)

## 7. Keep the full angular field with a smaller GMRES basis

Use the original dense scene from step 1. The command below combines two optional settings so you can check the output against the original file. To tune a larger model, change one at a time. You can also put these keys in `[illumination]` without the `illumination.` prefix.

```sh
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'illumination.mueller_preconditioner="diffusion"' \
  --set illumination.mueller_angular_rank=9 \
  --set 'run.output="../build/mueller_scattering/dense-modes.npz"'
python - <<'PY'
import numpy as np

images = []
for name in ("products", "dense-modes"):
    with np.load(f"build/mueller_scattering/{name}.npz") as result:
        assert result["illumination_converged"].all()
        print(name, result["illumination_relative_residual"])
        images.append(result["illumination_diffuse_iquv"])
print(np.max(np.abs(images[0] - images[1])) / np.max(np.abs(images[0])))
PY
```

Both bands converged on CPU in FP64. The diffuse image changed by $1.66\times10^{-11}$ of the reference peak. This small example checks the configuration and the observable. For performance, compare the [larger synthetic clouds](../../benchmarks/extreme_mueller.md).

* If memory is tight, try `krylov_restart = 4` first. If a short restart stalls, restore the original restart and try `mueller_angular_rank = 9`. With six directions this stores 9 of 24 coefficients per cell in each GMRES vector. The solution still returns all six IQUV directions.
* For a high-albedo, optically thick cloud, compare `"diffusion"` with `"isotropic"` using the same iteration budget. The diffusion correction couples adjacent cells. It can add overhead in transparent regions.
* Keep the tolerance fixed. If the full residual fails, raise the rank or omit it and recheck the reference. Check each weak polarization component and the gradients you intend to use. [Solver equations and limitations](../scattering_scalability.md#dense-angular-fields-and-high-optical-depth)

## 8. Render one view of a scattering core

Complete step 6 first to create `masked.npz` and `full.npz`. This example has 18 scatterers in a grid of 27 cells. For your own scene count cells with nonzero `density * kappa_sca_m2_kg` per band, including weak scatterers. Use the largest count across bands. Keep all original absorbing and emitting cells in the file.

```sh
jaxpolrt forward --config examples/mueller_scattering.toml \
  --set 'input.path="../build/mueller_scattering/masked.npz"' \
  --set illumination.mueller_active_cells=18 \
  --set illumination.mueller_camera_only=true \
  --set 'illumination.mueller_preconditioner="isotropic"' \
  --set 'run.output="../build/mueller_scattering/camera.npz"'
python - <<'PY'
import numpy as np

images = []
for name in ("full", "camera"):
    with np.load(f"build/mueller_scattering/{name}.npz") as d:
        assert d["illumination_converged"].all() and d["illumination_camera_valid"].all()
        print(name, d["illumination_relative_residual"])
        images.append(d["illumination_diffuse_iquv"])
print(np.max(abs(images[1] - images[0])) / np.max(abs(images[0])))
PY
```

The peak-relative difference in this FP64 CPU example was about $4.63\times10^{-12}$. The compact result checks the residual on selected cells. The full result uses the entire angular grid, so the reported residuals can differ. Both must converge. The direct stellar image and boundary treatment are unchanged.

Use this mode with GMRES and one viewing direction when the scattering volume is small. Omit `mueller_angular_rank` and choose `"diagonal"` or `"isotropic"`. If you need a diffuse mean intensity for excitation, several views, or higher derivatives across changes in scattering support, remove `mueller_camera_only`. A new scatterer can exceed the declared capacity even if its opacity is tiny. Increase the capacity before changing the scene. [How first derivatives at zero scattering are preserved](../scattering_scalability.md#one-camera-with-localized-scattering)
