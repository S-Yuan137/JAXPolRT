# Forward workflow

Install JAXPolRT from a checkout with Python 3.12 or later. The installed `jaxpolrt forward` command and the Python API share a validated TOML configuration. The forward workflow renders finite-depth thermal dust and a normal Zeeman triplet with prescribed or LTE opacity.

```sh
python -m pip install -e .
jaxpolrt forward --help
```

## Run the CoreFinder example

The example renders thermal dust at 450 and 850 μm and the OH 1667.359 MHz main line. It uses the CoreFinder snapshot at revision `e28ef77c03b624b548e5e9427e202e055755042a`. The fixture includes a $135\times189\times90$ grid, a cell size of 0.005 pc, density in solar masses per cubic parsec, and Cartesian velocity in pc/Myr. The loader converts these to SI. The file lacks temperature and magnetic-field conversion metadata. The example explicitly prescribes 15 K for dust, 12 K for gas and a demonstration scale of $10^{-10}$ T per stored magnetic-field unit. Dust opacities, alignment and the OH abundance are model choices in the text file. Use the actual magnetic unit and appropriate physical parameters for scientific estimates from your own simulation. [Example TOML](../examples/corefinder_forward.toml) · [CoreFinder fixture](https://github.com/S-Yuan137/CoreFinder/blob/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle) · [OH catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs.dat) · [Zeeman catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs_zeeman.dat)

```sh
curl -fL -o /tmp/core_snap042id001.pickle \
  https://raw.githubusercontent.com/S-Yuan137/CoreFinder/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle
echo 'cdf19d42f962c032ca03e00bc0194311f5e5835f1907d1003a34e1aea642e1ef  /tmp/core_snap042id001.pickle' | sha256sum -c -

jaxpolrt forward --config examples/corefinder_forward.toml \
  --set 'input.path="/tmp/core_snap042id001.pickle"' \
  --set 'run.output="/tmp/core_forward.npz"'
```

Relative paths are resolved from the TOML file's directory. Repeat `--set section.key=value` to override any setting and use TOML literals for the values. For example, `--set 'observation.view="-x"'` changes the view, and `--set 'observation.line_channels=33'` changes the spectral sampling. With command-line settings alone, paths are relative to the current directory. Add `--print-config` to inspect the resolved configuration before running.

The default uses the entire stored cuboid. Set `input.core_mask_only=true` to use the stored threshold mask, with zero density outside the selected region. If a file contains several masks, use `input.core_mask_threshold` to select one. The example fixture has one mask at threshold `-2`. The CoreFinder reader uses a restricted decoder for the stored CoreCube state and numeric NumPy data. [CoreFinder reader](../jaxpolrt/corefinder.py)

## Configure a scene

| Section | Settings |
| --- | --- |
| `[input]` | Choose `arrays` in Python or `npz` or `corefinder` for a file path. Specify `cell_size_m` if the data omit it or to override the geometry. Unit conversion factors and mask settings apply to CoreFinder inputs. |
| `[dust]` | Set `temperature_k`, scalar or per-band `kappa_i_m2_kg` and `kappa_p_m2_kg`, `alignment`, and the incident blackbody `background_temperature_k`. The dust opacities are per unit mass of the supplied material density. |
| `[zeeman]` | Set `temperature_k`, `rest_frequency_hz`, signed `coefficient_hz_per_t`, and the incident blackbody temperature. Supply either a total Gaussian velocity width `sigma_velocity_m_s` or `micro_sigma_m_s` and `molecular_mass_kg` for thermal plus microturbulent broadening. For prescribed opacity use `integrated_extinction_hz_m2_kg`. For LTE opacity supply `abundance_per_h2`, `einstein_a_s`, `level_energies_k`, `level_weights`, and zero-based `upper_level` and `lower_level`. The abundance conversion uses 2.8 hydrogen masses of gas per H₂ molecule. |
| `[observation]` | Use `view` from `+x`, `-x`, `+y`, `-y`, `+z`, or `-z`. Set `dust_frequencies_hz` for dust. The line uses an inclusive velocity grid from `line_velocity_min_m_s` through `line_velocity_max_m_s`, with `line_channels` points. |
| `[run]` | Set `precision`, `channel_batch_size`, the NPZ `output` path for CLI runs, and `overwrite` to permit replacement of a previous output. Use `float64` for closely spaced radio channels. |

Each physics section enables its corresponding product. Omit the section or set the top-level key to false to disable that product. For example, `--set 'zeeman=false'` runs only dust with the CoreFinder example configuration. A CLI call can use only `--set` to supply the complete configuration. This command renders dust from a native SI data file with a scalar cell size supplied on the command line.

```sh
jaxpolrt forward \
  --set 'input.format="npz"' \
  --set 'input.path="my_core.npz"' \
  --set 'input.cell_size_m=1e14' \
  --set 'dust.temperature_k=15.0' \
  --set 'dust.kappa_i_m2_kg=0.01' \
  --set 'observation.dust_frequencies_hz=[3.526970094e11]' \
  --set 'run.output="my_dust.npz"'
```

## Native array inputs

File inputs and direct Python inputs use the same physical names once loaded. Native NPZ data use the array names below and SI units. CoreFinder conversion is applied at its file-loading boundary.

| Key | Shape | Unit and meaning |
| --- | --- | --- |
| `density` | `(nx, ny, nz)` | kg m⁻³. Nonnegative mass density. |
| `magnetic_field` | Broadcastable to `(nx, ny, nz, 3)` | T. Cartesian `(Bx, By, Bz)` in world coordinates. Required for Zeeman transfer and dust with polarized opacity. |
| `velocity` | Broadcastable to `(nx, ny, nz, 3)` | m s⁻¹. Cartesian `(vx, vy, vz)` in world coordinates for Zeeman transfer. |
| `cell_size_m` | Scalar or `(3,)` | m. Cell spacing in world XYZ order. Can be supplied by configuration. |
| `temperature_k`, `dust_temperature_k`, `gas_temperature_k` | Scalar or broadcastable to density | K. The model-specific field takes precedence over the shared field, then the scalar model configuration provides the fallback. |
| `dust_alignment` | Scalar or broadcastable to density | Optional grain alignment in $[0,1]$. |

Use `load_config` to read a text file. Call `run_forward(config)` to load the file specified in the configuration and return JAX arrays, or pass an explicit array mapping with `run_forward(config, fields=fields)`. Keep file loading and configuration outside JIT. The array-only `render_forward` can run under JIT and differentiate with respect to its array inputs. The Python process enables JAX FP64 explicitly here. The CLI selects its precision from the configuration.

```python
import jax
import jax.numpy as jnp
from jaxpolrt import config_from_mapping, render_forward

jax.config.update("jax_enable_x64", True)
config = config_from_mapping({
    "dust": {"temperature_k": 15.0, "kappa_i_m2_kg": 0.01, "kappa_p_m2_kg": 0.001},
    "observation": {"view": "+z", "dust_frequencies_hz": [3.526970094e11]},
})
fields = {
    "density": jnp.full((2, 3, 4), 1e-16),
    "magnetic_field": jnp.broadcast_to(jnp.array([1e-9, 0.0, 0.0]), (2, 3, 4, 3)),
    "cell_size_m": jnp.asarray(1e14),
}
images = jax.jit(lambda data: render_forward(config, data))(fields)
print(images["dust_iquv"].shape)
```

## Observer convention

The view is the world direction **toward the observer**. Both the public line-of-sight velocity $v_\mathrm{los}$ and the Zeeman field $B_\mathrm{los}$ are **positive away from the observer** and negative toward the observer. They are the negatives of the velocity and magnetic field projected along the view direction. A `+z` camera gives $v_\mathrm{los}=-v_z$ and $B_\mathrm{los}=-B_z$. The radio convention is $\nu=\nu_0(1-v_\mathrm{los}/c)$, so positive velocity is redshifted. The configured Zeeman coefficient $C_Z$ uses the same magnetic polarity, with $V \simeq C_Z B_\mathrm{los}\,\mathrm{d}I/\mathrm{d}\nu$ in the optically thin, weak-splitting limit.

The sky plane axes for `+x`, `+y` and `+z` are $(y,z)$, $(z,x)$ and $(x,y)$, respectively. For a negative view, the corresponding first sky axis is reversed to keep the camera right-handed. Positive Q is along the first sky axis and positive U is at +45° toward the second. The renderer traverses cells from the far boundary toward the observer.

## Read the outputs

The Python result is a mapping of JAX arrays. CLI NPZ files store the same arrays with an additional scalar `metadata_json` string. Enabled products have these keys.

| Output | Shape | Meaning |
| --- | --- | --- |
| `dust_iquv`, `zeeman_iquv` | `(nfreq, nx_camera, ny_camera, 4)` | Absolute emergent specific intensity in W m⁻² Hz⁻¹ sr⁻¹, ordered I, Q, U, V. |
| `dust_frequency_hz`, `line_frequency_hz` | `(nfreq,)` | Frequencies in Hz for the corresponding product. |
| `dust_boundary_iquv`, `zeeman_boundary_iquv` | `(nfreq, 4)` | Incident Stokes intensity in the same units. Subtract `boundary[:, None, None, :]` from the corresponding cube for contrast. |
| `line_velocity_receding_m_s` | `(nfreq,)` | Radio velocity in m s⁻¹. Increasing velocity means decreasing frequency. |
| `pixel_size_m` | `(2,)` | Pixel spacing in sky-axis order and metres. |

```python
import json
import numpy as np

with np.load("/tmp/core_forward.npz", allow_pickle=False) as product:
    metadata = json.loads(product["metadata_json"].item())
    velocity = product["line_velocity_receding_m_s"]
    stokes = product["zeeman_iquv"]
    contrast = stokes - product["zeeman_boundary_iquv"][:, None, None, :]
    print(metadata["positive_los"], contrast.shape)
```

The metadata records the schema version, array axes and units, viewing and Stokes conventions, the resolved configuration, and a checksum for the file input.

## CoreFinder validation

The full fixture produced dust IQUV with shape `(2, 135, 189, 4)` and OH IQUV with shape `(49, 135, 189, 4)` on JAX 0.12.1 FP64 CPU. On 16 sampled rays using all 90 cells in depth, independently integrated dust and OH spectra agreed with the emitted arrays to $1.62\times10^{-13}$ and $6.06\times10^{-13}$ respectively, normalized by each nonzero Stokes peak. A separate two-layer analytic test uses both opposite views to check propagation order, the velocity sign and the signed circular components.
