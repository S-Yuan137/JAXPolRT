# JAXPolRT

English · [简体中文](README.zh-CN.md)

JAXPolRT is a differentiable polarized radiative transfer prototype for astrophysics. It computes emergent Stokes radiation from thermal dust, molecular lines and multiple scattering in model clouds. The JAX array API and the TOML command-line workflow share the same physical models.

[Documentation](docs/README.md) · [Examples](examples/README.md) · [Tutorials](docs/tutorials/README.md) · [Benchmarks](benchmarks/README.md)

## Quick start

Install the Python API and command-line tool from [PyPI](https://pypi.org/project/JAXPolRT/) with Python 3.12 or later. For NVIDIA GPUs, see the [CUDA instructions](docs/cuda.md).

```sh
python -m pip install JAXPolRT
jaxpolrt forward --help
```

### Get the examples

The repository includes the example scripts, TOML files and CATS data. To try them with your installed package, fetch the matching Git tag in a new directory.

```sh
version=$(python -c 'from importlib.metadata import version; print(version("JAXPolRT"))')
git clone --depth 1 --branch "v$version" https://github.com/S-Yuan137/JAXPolRT.git
cd JAXPolRT
```

### Run the examples

From the repository root, run a synthetic cloud calculation to obtain a dust Stokes map, a Zeeman spectral cube and derivatives with respect to density and magnetic field scales.

```sh
JAX_ENABLE_X64=1 python examples/molecular_cloud.py
```

For a finite-optical-depth calculation, render the bundled CATS MHD crop from two viewing directions. The scene generator converts the simulation arrays to SI. The CLI writes emergent and background-subtracted Stokes arrays to `build/cats/products.npz`.

```sh
python -m examples.cats_scene
jaxpolrt forward --config examples/cats_forward.toml
```

The tutorial walks through the physical assumptions and how to read $Q$, $U$, polarization fraction and Zeeman $V$. [CATS tutorial](docs/tutorials/cats-cloud.md) · [Data provenance and citations](examples/data/README.md)

## Models and interfaces

- **Continuum and lines.** Thermal dust emission and dichroic extinction, finite-depth Zeeman transfer, overlapping magnetic components with dispersion, and joint line–dust propagation. [Transport API](docs/transport.md)
- **Molecular excitation.** LTE, supplied populations, local escape probability and three-dimensional scalar non-local statistical equilibrium. The polarized camera can use the resulting populations. [Excitation reference](docs/nonlocal_cartesian.md)
- **Continuum illumination and scattering.** Physical boundary illumination, unresolved stars and multiple scattering with Rayleigh, tabulated Mueller and aligned electric-dipole optics. [Illumination settings](docs/forward.md#illumination-sources)
- **Parallel transport.** Use a JAX mesh for oblique pixel tiles, beam planes, nonlocal excitation or dipole scattering directions. Differentiate a global loss. [Python example and placement rules](docs/parallel.md)
- **Inputs and outputs.** Supply SI arrays, NPZ or a supported CoreFinder pickle. Choose an axial or oblique camera, with receding-positive velocity and line-of-sight magnetic field. The forward workflow defaults to FP64. [Configuration and array formats](docs/forward.md)

## Scientific validation

Reproduction commands, pinned reference-code revisions and recorded comparisons with analytic solutions, RADMC-3D, POLARIS and LOC live in the developer benchmarks. Each comparison documents the tested physical setup and its limits. [Benchmark guide](benchmarks/README.md) · [Archived results](benchmarks/results/README.md) · [GitHub releases](https://github.com/S-Yuan137/JAXPolRT/releases)
