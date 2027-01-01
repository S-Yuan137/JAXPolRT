# JAXPolRT examples

English · [简体中文](README.zh-CN.md)

Choose a configuration by data source, physical model and output. [Install JAXPolRT and fetch the matching examples](../README.md#quick-start), then run the commands from the repository root. Generated input and output files go under `build/` for the ready-to-run workflows.

| Case | Prepare the input | Run or adapt the configuration | Walkthrough |
| --- | --- | --- | --- |
| Finite-depth dust at 850 μm and an OH Zeeman triplet from two views of a CATS crop | `python -m examples.cats_scene` | `jaxpolrt forward --config examples/cats_forward.toml` · [TOML](cats_forward.toml) | [CATS cloud](../docs/tutorials/cats-cloud.md) |
| Dust from an oblique view of the CATS crop, with a conservative column-density map | `python -m examples.cats_scene` | `jaxpolrt forward --config examples/cats_oblique_dust.toml` · [TOML](cats_oblique_dust.toml) | [Oblique camera options](../docs/forward.md#oblique-orthographic-camera) |
| Dust at 450 and 850 μm and LTE OH Zeeman on a CoreFinder cloud core | Download the pinned [CoreFinder snapshot](data/README.md#corefinder-snapshot). | `jaxpolrt forward --config examples/corefinder_forward.toml` · [TOML](corefinder_forward.toml) | [CoreFinder cloud](../docs/tutorials/corefinder-cloud.md) |
| Three-dimensional non-local CO excitation and two ideal camera views | `python examples/nonlocal_cartesian_scene.py` generates the cloud and a small illustrative CO catalog. | `jaxpolrt forward --config examples/nonlocal_cartesian.toml` · [TOML](nonlocal_cartesian.toml) | [Three-dimensional non-LTE](../docs/tutorials/nonlocal-3d.md) |
| Non-local OH excitation, a tilted field and Zeeman IQUV | `python examples/oh_nonlocal_scene.py` writes the cloud and two illustrative catalogs. | `jaxpolrt forward --config examples/oh_nonlocal.toml` · [TOML](oh_nonlocal.toml) | [Off-ray density response](../docs/tutorials/oh-nonlocal.md) |
| Two CO lines on a fixed CATS aperture | Run `python -m examples.cats_co_scene --fetch-catalog` and [verify the CO table](../docs/tutorials/cats-co.md). | `jaxpolrt forward --config examples/cats_co.toml` · [TOML](cats_co.toml) | [CATS CO maps and refinement](../docs/tutorials/cats-co.md) |
| Two-band tabulated Mueller scattering with a star | `python examples/mueller_scattering_scene.py` generates the cloud and optical table. | `jaxpolrt forward --config examples/mueller_scattering.toml` · [TOML](mueller_scattering.toml) | [Tabulated Mueller scattering](../docs/tutorials/tabulated-mueller.md) |
| Aligned-grain scattering and stellar transmission | `python examples/aligned_dipole_scene.py` generates the cloud, grain frames and optical table. | `jaxpolrt forward --config examples/aligned_dipole.toml` · [TOML](aligned_dipole.toml) | [Oriented grains](../docs/tutorials/aligned-dipole.md) |
| CO, OH and CN from one user-supplied SI cloud | Supply `cloud_si.npz` and the catalog files named in the TOML, or override their paths with `--set`. | `jaxpolrt forward --config examples/multiline_forward.toml --print-config` · [TOML template](multiline_forward.toml) | [Line catalog and model options](../docs/forward.md#catalog-backed-models-and-receiver-products) |
| Shared three-level populations and a global loss | Generated tutorial rates and two receiver windows | `JAX_PLATFORMS=cpu JAX_NUM_CPU_DEVICES=4 JAX_ENABLE_X64=1 python examples/nonlocal_mesh.py` · [Example](nonlocal_mesh.py) | [JAX meshes](../docs/parallel.md) |
| Python arrays and gradients in the optically thin limit | The script defines a small grid in memory. | `JAX_ENABLE_X64=1 python examples/molecular_cloud.py` · [Python example](molecular_cloud.py) | [Native array input](../docs/forward.md#native-array-inputs) |

## Change models and views from the CLI

Reuse the generated CATS input for a line-only calculation with the depth direction reversed. Paths resolve relative to the example TOML.

```sh
python -m examples.cats_scene
jaxpolrt forward --config examples/cats_forward.toml \
  --set 'dust=false' \
  --set 'observation.los_axes=false' \
  --set 'observation.los_axis="-z"' \
  --set 'run.output="../build/cats/zeeman_mz.npz"'
```

Add `--print-config` to inspect the resolved configuration before running. Change `run.output` to make a separate archive or set `run.overwrite=true` to replace an existing one. [Observer convention](../docs/forward.md#observer-convention) · [Data provenance and citations](data/README.md) · [Tutorials](../docs/tutorials/README.md) · [Validation results](../benchmarks/results/README.md)
