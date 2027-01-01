# JAXPolRT tutorials

English · [简体中文](README.zh-CN.md)

Follow a worked case from its input data and physical assumptions to the output arrays and their interpretation. Each tutorial runs a matching configuration from `examples/`. Use the example catalog to find additional configurations and run commands. [Example catalog](../../examples/README.md)

| Goal | Hands-on guide |
| --- | --- |
| Start with a bundled MHD crop | [Render dust polarization and an OH Zeeman triplet from two views of the CATS cloud](cats-cloud.md) |
| Read a CoreFinder cloud core | [Set the model's units and produce dust polarization and OH field maps](corefinder-cloud.md) |
| Solve non-local molecular excitation | [Generate a synthetic CO cloud, compare two views, check convergence and differentiate abundance](nonlocal-3d.md) |
| Connect non-local excitation to polarized spectra | [Change the density outside a ray and compare two OH Zeeman spectra](oh-nonlocal.md) |
| Check the spatial and spectral sampling of a real MHD crop | [Generate CATS CO maps from three views and refine the same volume](cats-co.md) |
| Supply an angle-dependent dust optical table | [Compute two-band polarized scattering with a star and refine the angular rule](tabulated-mueller.md) |
| Model oriented grains | [Run a cloud with a twisting grain frame and differentiate the emergent polarization](aligned-dipole.md) |

Use the forward reference for the TOML schema, file inputs, camera conventions and archive metadata. The transport reference covers the lower-level Python functions. Benchmark records provide the independent numerical comparisons and their reproduction commands. [Forward reference](../forward.md) · [Transport reference](../transport.md) · [Benchmarks](../../benchmarks/README.md)
