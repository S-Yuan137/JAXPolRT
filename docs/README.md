# JAXPolRT documentation

English · [简体中文](README.zh-CN.md)

Follow the [quick start](../README.md#quick-start) to install from PyPI and get matching examples. To develop JAXPolRT, run `python -m pip install -e '.[test,prototype]'` from your working tree so edits take effect in the same environment.

Use the forward workflow for a complete scene calculation. Use the array APIs to supply your own coefficients or differentiate a selected part of the model.

| Reference | What it covers |
| --- | --- |
| [Scientific references](references/README.md) | Literature, derivations, sign conventions and numerical choices by model. |
| [Forward workflow](forward.md) | Supported scene files and arrays, TOML and CLI settings, physical models, camera axes, archive keys and the differentiable parameter tree. |
| [NVIDIA CUDA](cuda.md) | Installation, strict device selection and the scientific regression suite on a GPU. |
| [Low-level transport API](transport.md) | Stokes transfer with prescribed coefficients, thermal dust, normal and overlapping Zeeman lines, local line excitation, and Rayleigh source and transport functions. |
| [Numerical design](numerical_design.md) | SI and FP64, relative spectral coordinates, and stable arithmetic for weak observables and extreme optical depths. |
| [Three-dimensional molecular excitation](nonlocal_cartesian.md) | Statistical equilibrium, angular and spectral quadrature, convergence, differentiation and solver configuration. |
| [Spectra from shared populations](population_camera.md) | Oblique OH and CO spectra, continuum subtraction and receiver channels. |
| [Overlapping lines and FIR pumping](oh_fir.md) | Shared-frequency excitation, HCN and OH benchmarks. |
| [Para-ammonia spectra](nh3.md) | (1,1) and (2,2) inversion groups, hyperfine collisions, overlap and velocity gradients. |
| [Magnetic alignment of a J = 1 → 0 line](dipole.md) | Rapid precession, polarized feedback and angular tests. |
| [CO rotational alignment](rotor.md) | Multiple J levels, magnetic sublevels, PyRaTE comparison and oblique spectra. |
| [Tabulated Mueller scattering](mueller_cartesian.md) | Optical table conventions, angular conservation, the transport equation and the Python API. |
| [Aligned electric-dipole transport](aligned_dipole.md) | Grain-frame optics, anisotropic absorption, retardance and multiple scattering. |
| [Scattering numerical design](scattering_scalability.md) | Residuals, weak physical responses, cell-scale trapping and path storage. |

[Example configurations](../examples/README.md) provide ready-to-adapt cases. [Tutorials](tutorials/README.md) explain inputs, assumptions and output interpretation for selected cases. [Developer benchmarks](../benchmarks/README.md) provide reproduction commands and archived scientific comparisons.
