# Render dust polarization and OH Zeeman from a CoreFinder cloud core

English · [简体中文](corefinder-cloud.zh-CN.md)

This walkthrough renders thermal dust at 450 and 850 μm and the LTE OH line at 1667.359 MHz from a CoreFinder CoreCube pickle. It uses an ideal, axis-aligned camera. The outputs are native Stokes arrays, dust polarization maps and a signed effective line-of-sight field map. [Example TOML](../../examples/corefinder_forward.toml) · [Example catalog](../../examples/README.md)

## 1. Download and render the snapshot

[Install JAXPolRT and fetch the matching examples](../../README.md#quick-start), then run from the repository root. The plot script uses Matplotlib, which is included in the `prototype` extra. The pinned snapshot is a $135\times189\times90$ grid with 0.005 pc cells. [CoreFinder snapshot](https://github.com/S-Yuan137/CoreFinder/blob/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle)

```sh
python -m pip install 'JAXPolRT[prototype]'
curl -fL --create-dirs -o examples/data/core_snap042id001.pickle \
  https://raw.githubusercontent.com/S-Yuan137/CoreFinder/e28ef77c03b624b548e5e9427e202e055755042a/tests/core_snap042id001.pickle
echo 'cdf19d42f962c032ca03e00bc0194311f5e5835f1907d1003a34e1aea642e1ef  examples/data/core_snap042id001.pickle' | sha256sum -c -
jaxpolrt forward --config examples/corefinder_forward.toml
```

The file reader converts density in $M_\odot\,\mathrm{pc}^{-3}$ and velocity in pc/Myr to SI. The TOML calibrates 5.044982 stored field units to 14.4 μG, giving $2.854321383108998\times10^{-10}$ T per stored unit. It adopts the simulated gas temperature of 10 K, an estimated dust temperature of 12 K, and prescribed dust opacities, alignment and OH abundance. The OH transition parameters in the TOML come from the pinned POLARIS catalogs. [Reader implementation](../../jaxpolrt/corefinder.py) · [OH catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs.dat) · [Zeeman catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs_zeeman.dat)

The default run renders the entire stored cuboid. Set `input.core_mask_only=true` to zero the density outside the saved mask. Set `input.core_mask_threshold` to select a specific threshold if a snapshot contains several masks. This snapshot has one mask at threshold `-2`. For a different camera, set `observation.los_axis` to a signed world axis. For example, `--set 'observation.los_axis="-x"'` points into the cloud along negative x. [Configuration options](../forward.md#configure-a-scene) · [Observer convention](../forward.md#observer-convention)

## 2. Read the native Stokes arrays

The forward command writes `build/corefinder/products.npz`. The default output has two dust bands and 49 OH channels. The last axis of each cube is `(I, Q, U, V)`. Subtract the specified incident boundary if you want contrast against that background.

```python
import numpy as np

with np.load("build/corefinder/products.npz", allow_pickle=False) as data:
    dust = data["dust_iquv"] - data["dust_boundary_iquv"][:, None, None, :]
    oh = data["zeeman_iquv"] - data["zeeman_boundary_iquv"][:, None, None, :]
    frequency_offset_hz = data["line_frequency_offset_hz"]

q, u = dust[..., 1], dust[..., 2]
stokes_v = oh[..., 3]
print(dust.shape, oh.shape)
```

The dust and line arrays have shapes `(2, 135, 189, 4)` and `(49, 135, 189, 4)`. For weak signals on a bright background, add `--set observation.output_contrast=true` and read the directly computed `dust_contrast_iquv` and `zeeman_contrast_iquv` arrays to avoid subtracting nearly equal intensities. Positive line-of-sight velocity and magnetic field point away from the observer. The default `los_axis="+z"` makes the camera sky axes $(-x,+y)$ in simulation coordinates. [Output keys and units](../forward.md#read-the-outputs)

## 3. Render dust and magnetic-field maps

Use more channels to estimate the spectral derivative in the weak-Zeeman fit. This command writes the 385-channel calculation separately and passes it to the plotting example. Output paths inside `--set` resolve relative to the TOML directory. If you moved the archive between checkouts, pass `--core examples/data/core_snap042id001.pickle` to the plot script. It verifies that the source file matches the input checksum stored in the archive.

```sh
jaxpolrt forward --config examples/corefinder_forward.toml \
  --set 'observation.line_channels=385' \
  --set 'run.output="../build/corefinder/products_fine.npz"'
python examples/corefinder_maps.py build/corefinder/products_fine.npz --output-dir build/corefinder/maps
```

The continuum maps show signed Stokes Q and U, and the fractional linear polarization $\sqrt{Q^2+U^2}/(I-I_\mathrm{bg})$ wherever the denominator is positive. Sticks trace the electric-vector angle $\tfrac12\operatorname{atan2}(U,Q)$ in the camera basis, with its $180^\circ$ ambiguity.

The OH fit uses the background-subtracted spectrum and fits $V=C_Z B_\mathrm{los}\,\mathrm{d}I/\mathrm{d}\nu+aI$, including the nuisance coefficient $a$. Use `line_frequency_offset_hz` for frequency derivatives. It decreases as receding velocity increases. The fitted field is an effective field for the emergent finite-depth spectrum. The output shows it alongside the simulation's column mass-weighted field, their signed difference and the relative residual in Stokes V. Check the residual and channel refinement before interpreting a fit. [Map example source](../../examples/corefinder_maps.py) · [Archived maps and validation](../../benchmarks/results/corefinder-validation.md)
