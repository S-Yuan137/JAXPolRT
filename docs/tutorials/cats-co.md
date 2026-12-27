# CO line maps of a fixed CATS volume

English · [简体中文](cats-co.zh-CN.md)

Compute CO(1–0) and CO(2–1) from three sightlines using one three-dimensional non-local excitation solution. Then vary the resolution while holding the cloud boundary fixed. The example uses scalar line transfer at finite optical depth and returns native arrays.

## 1. Prepare the cloud and verify the gas catalog

Use a checkout containing `examples/cats_co.toml`. Run every command from its root. In a fresh Python 3.12+ environment, `python -m pip install .` installs the matching solver and CLI. [Installation options](../../README.md#quick-start)

The [scene generator](../../examples/cats_co_scene.py) uses the bundled CATS Cho-ENO `b1p.1` snapshot `t_900`, indices `[120:136]` on each world axis. Cite [Burkhart et al. (2020)](https://doi.org/10.3847/1538-4357/abc484) and the [Cho-ENO catalog](https://www.mhdturbulence.com/cho) references in the [data record](../../examples/data/README.md#cats-cho-eno-crop), which also lists the original FITS files and unit conversions.

```sh
python -m examples.cats_co_scene --fetch-catalog
```

This writes `build/cats_co/cloud.npz`. With `--fetch-catalog` the generator downloads the [pinned LAMDA-format CO file from RADMC-3D](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp) if `molecule_co.inp` is absent in that directory and verifies its SHA-256. An existing copy is checked in place and preserved on a mismatch. For offline use place the pinned table there first. To use your own catalog omit the flag, pass `--set 'lines.co.catalog="/path/to/co.dat"'` when running the camera, and check the levels, transition and collider IDs.

## 2. Solve the populations and render both lines

```sh
jaxpolrt forward --config examples/cats_co.toml --print-config
jaxpolrt forward --config examples/cats_co.toml
```

Paths in the [configuration](../../examples/cats_co.toml) and `--set` overrides resolve relative to the TOML directory. The default output is `build/cats_co/products.npz`. Use a new output path for each experiment. The CLI protects existing products by default.

- The cloud is 0.125 pc on each side at 10 K. The parent simulation is periodic. Here the six faces have open radiative boundaries with a 2.725 K incident blackbody. Gas density and velocity use [illustrative SI scales](../../examples/cats_data.py).
- The prescribed CO/H₂ abundance is 10⁻⁴. Collider IDs `2` and `3` in this file denote para-H₂ and ortho-H₂ with assumed fractions 0.95 and 0.05. The file credits Flower (2001) and Wernli et al. (2006) with extrapolation. All radiative transitions among the first six levels enter statistical equilibrium. The camera selects catalog IDs `[1, 2]`.
- Excitation uses 8 polar nodes, 12 azimuths and 97 frequency samples expressed in velocity units over ±2100 m/s. Each camera uses 129 channels over ±2000 m/s. The sightline points away from the observer. Along `-z` the receding velocity is `-v_z` and photons travel along `+z`. [Coordinate conventions](../forward.md#observer-convention)

## 3. Inspect convergence and integrate the maps

Each camera contrast cube has axes `(transition, channel, camera_x, camera_y, stokes)`. The last axis is IQUV. The scalar model with unpolarized boundaries produces only I. The `_contrast_iquv` suffix gives the difference from the incident spectrum, while `_iquv` includes the background.

```python
import numpy as np

maps = {}
with np.load("build/cats_co/products.npz", allow_pickle=False) as data:
    if not data["line_co_excitation_converged"].item():
        raise RuntimeError("CO excitation failed")
    print("iterations", data["line_co_excitation_iterations"].item())
    print("max rate residual", data["line_co_excitation_relative_balance_error"].max())
    print("profile area range", data["line_co_excitation_minimum_profile_coverage"].item(),
          data["line_co_excitation_maximum_profile_coverage"].item())
    print("population shape", data["line_co_population_fraction"].shape)
    print("excitation IDs", data["line_co_excitation_transition_ids"])
    for axis in "xyz":
        prefix = f"view_m{axis}__line_co_"
        velocity = data[prefix + "velocity_receding_m_s"]
        intensity = data[prefix + "contrast_iquv"][..., 0]
        w = np.trapezoid(intensity, x=velocity, axis=1)
        maps["-" + axis] = w
        print("-" + axis, "mean W for CO(1-0), CO(2-1)", w.mean(axis=(-2, -1)))

print("CO(2-1) map along -z", maps["-z"][1])
```

Here $W=\int (I_\nu-I_{\nu,\mathrm{bg}})\,dv_{\mathrm{rec}}$ has units of (W m⁻² Hz⁻¹ sr⁻¹)(m s⁻¹). Integrated brightness in K km s⁻¹ requires an explicit temperature convention and velocity conversion. Each `maps` entry has shape `(2, 4, 4)` in the default run. Equal-area pixels give the field mean by simple averaging. Populations retain the world axes `(x, y, z, level)` shared by all three views.

## 4. Refine one choice at a time

Refine the angular rule from 8×12 to 12×16, matching the 192-direction benchmark. Keep the input files fixed and compare both lines in every view.

```sh
jaxpolrt forward --config examples/cats_co.toml \
  --set lines.co.nonlocal_excitation.polar_order=12 --set lines.co.nonlocal_excitation.azimuth_count=16 \
  --set 'run.output="../build/cats_co/angles192.npz"'
```

Repeat with polar order 16 and azimuth count 24 to check another angular step before interpreting the 192-direction result. Compare the spectra as well as the integrals. To measure spatial sensitivity, repeat the same angular rule on both grids. [Paired angular and spatial study](../../benchmarks/cats_co_angular.md)

In separate runs, try `--set lines.co.levels=9`, `--set lines.co.nonlocal_excitation.channels=193` or `--set observation.line_channels=257`. A small rate residual checks statistical equilibrium on the chosen grid. Check the profile areas for clipped wings or unresolved cores, then compare $W$ and the spectra across refinements. [Excitation and camera grids](nonlocal-3d.md)

For spatial refinement, generate the same volume on an 8³ grid. Keeping each input in its own directory avoids replacing the original cloud.

```sh
python -m examples.cats_co_scene --size 8 --output-dir build/cats_co/grid8
jaxpolrt forward --config examples/cats_co.toml \
  --set 'input.path="../build/cats_co/grid8/cloud.npz"' \
  --set 'run.output="../build/cats_co/grid8/products.npz"'
```

Repeat with `--size 16` and a fresh `grid16` directory to use the native crop. For pixel comparisons, first average aligned blocks of the finer map over the coarser sky pixels. For example, an 8³ run gives a two-line map `w8` for one view. Use `w8.reshape(2, 4, 2, 4, 2).mean(axis=(2, 4))` to match 4×4 pixels.

Coarsening preserves mass, momentum and each diagonal second velocity moment. The generator supplies mass-weighted mean velocities and unresolved variances `velocity_variance_m2_s2`. The solver projects these onto each ray and adds thermal and 85 m/s microturbulent broadening in quadrature. This Gaussian model omits cross-covariances, non-Gaussian velocity structure and the order of gas within coarse cells. Optical depth and excitation can therefore change after averaging. The optional `--model smooth` uses exact cell moments of a continuous separable density and linear velocity field over the same volume. Use it as a second spatial test. [Resolution study and limitations](../../benchmarks/milestones.md#m23-co)

To retain all six independent velocity moments, use the same pinned catalog and run

```sh
python -m examples.cats_co_scene --full-covariance --output-dir build/cats_co/tensor
jaxpolrt forward --config examples/cats_co.toml \
  --set 'input.path="../build/cats_co/tensor/cloud.npz"' \
  --set 'run.output="../build/cats_co/tensor/products.npz"'
```

The generator uses the mass-weighted outer product of the velocity residual about each cell mean. It writes `velocity_covariance_m2_s2` in place of the three variances. Each axial camera still sees the same projected width. The 96 excitation directions include oblique rays, so the populations and images can change.

In a 4³ CPU FP64 run with these settings (JAX 0.12.1), both cases took 33 updates with balance below 2.3e−11 and minimum coverage above 0.9999999. The largest absolute population difference divided by the global diagonal-case peak was 0.329%. For the integrated contrast, the worst peak-relative difference across the six maps was 0.791%. These measure sensitivity to cross terms at fixed discretization. The Gaussian approximation still omits the [subcell line shapes](../../benchmarks/cats_co_subcell.md).

For a derivative check, write the field as D + t(Σ − D), where D is the diagonal matrix of Σ. Differentiate `render_forward` at t = 0.5 and compare with fresh centered solves. Steps 0.002 and 0.001 gave maximum map derivative errors of 4.36e−7 and 1.09e−7 relative to each JVP peak. The perturbation varies only the covariance.

To separate sampling from changes in gas structure, see the [spatial subdivision controls](../../benchmarks/cats_co_spatial.md). One experiment copies each parent into eight children before solving for the populations again. This measures sensitivity of the excitation to spatial resolution with unchanged gas. The [quadrature and surface study](../../benchmarks/cats_co_p0.md) compares accuracy, runtime and abundance derivatives. Surface subdivision remains experimental. TOML defaults to central chords and supports [optional volume quadrature](nonlocal-3d.md). For cut placement, memory and derivative convergence see [Surface reference and multilayer grids](../../benchmarks/cats_co_layers.md).

### Memory during differentiation

For larger 3D runs, use `--set lines.co.nonlocal_excitation.krylov_restart=16` or put `krylov_restart = 16` in that TOML section to limit basis storage per GMRES cycle. Omit it to keep the default solver. Check derivative convergence after changing the budget. See the [solver guide](../nonlocal_cartesian.md) and [interior and material controls](../../benchmarks/cats_co_depth.md).
