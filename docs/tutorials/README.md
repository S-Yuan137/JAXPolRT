# JAXPolRT tutorials

English · [简体中文](README.zh-CN.md)

The shared `jaxpolrt forward` command and `run_forward` Python function use the same TOML schema. Begin with the guide that matches your data and observable. The examples use SI arrays and JAX 0.12.1, and identify the physical assumptions alongside the commands. [Installation and first array example](../../README.md#install-and-run)

## Run the generated examples

From the repository root with Python 3.12 or later, install the package once and run any generator and its matching TOML. These three examples generate their scene and model inputs locally. A successful run writes `products.npz` in the corresponding subdirectory of `build/`.

```sh
python -m pip install -e .

python examples/nonlocal_cartesian_scene.py
jaxpolrt forward --config examples/nonlocal_cartesian.toml

python examples/mueller_scattering_scene.py
jaxpolrt forward --config examples/mueller_scattering.toml

python examples/aligned_dipole_scene.py
jaxpolrt forward --config examples/aligned_dipole.toml
```

## Choose a workflow

| Goal | Hands-on guide |
| --- | --- |
| Load an SI scene or a CoreFinder pickle and choose a view | [Scene configuration](../forward.md#configure-a-scene) · [CoreFinder example](../forward.md#run-the-corefinder-example) · [Oblique camera](../forward.md#oblique-orthographic-camera) |
| Run a bundled MHD snapshot crop | [CATS dust and Zeeman tutorial](cats-cloud.md) · [Data and references](../../examples/data/README.md) |
| Render polarized dust continuum and OH Zeeman maps | [CoreFinder dust and Zeeman maps](../forward.md#dust-polarization-and-zeeman-maps) · [Thermal dust API and examples](../../README.md#optically-thin-thermal-dust) |
| Supply stellar spectra and directional illumination | [Sources, dust optical tables and boundary maps](../forward.md#illumination-from-toml-and-model-files) · [Cartesian Rayleigh example](../../README.md#rayleigh-scattering-on-a-cartesian-grid) |
| Render polarized scattering with a custom dust model | [Generate a two-band table, illuminate a cloud with a star and refine the angular rule](tabulated-mueller.md) · [Exact table format and solver reference](../mueller_cartesian.md) |
| Model aligned grains and foreground stellar polarization | [Run a cloud with a twisting grain frame and differentiate its camera](aligned-dipole.md) · [Electric-dipole tensor reference](../aligned_dipole.md) |
| Supply level populations or solve local molecular excitation | [OH and CN non-LTE TOML examples](../forward.md#non-lte-polarized-spectra) · [CO escape-probability benchmark](../../README.md#non-lte-co-excitation-and-imaging) |
| Solve a cloud's three-dimensional non-local excitation | [Generate a cloud, run two views and trace abundance](nonlocal-3d.md) · [Solver reference](../nonlocal_cartesian.md) |
| Solve a temperature or population equilibrium in Python | [Dust equilibrium and plane-parallel excitation](../forward.md#equilibrium-temperatures-and-populations) |
| Apply a beam, spectral channels or interferometric sampling | [Beam and receiver configuration](../forward.md#catalog-backed-models-and-receiver-products) · [Stokes images and visibilities](../../README.md#stokes-images-and-interferometric-visibilities) |

For configuration precedence, array shapes and archive metadata, use the [forward workflow](../forward.md). For comparisons with analytic calculations and pinned external codes, use the [milestone reports](../milestones.md). The non-local 3D tutorial's scene generator and TOML run in the regression suite, including a check that an insufficient excitation window fails before writing an archive.
