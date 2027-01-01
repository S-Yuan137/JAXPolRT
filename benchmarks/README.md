# Scientific benchmarks

English · [简体中文](README.zh-CN.md)

Use these drivers to compare JAXPolRT's forward observables and derivatives with analytic solutions, independent numerical calculations and external codes. The [results index](results/README.md) lists archived JSON reports and PNG diagnostics by scientific case. For user workflows, start with the [forward guide](../docs/forward.md), [tutorials](../docs/tutorials/README.md) or [example configurations](../examples/README.md). [Input data, reference solvers and published test cases](provenance.md)

Before changing transport, solvers or I/O, find the relevant cases in the [regression playbook](regressions.md). Start with `python -m pytest -q -m smoke`, then run the full suite.

[Four overlapping CN lines](cn_camera.md) checks prescribed populations, native oblique IQUV and component-wise gradients against independent ordered transfer.

[Embedded Rayleigh source](stellar_rayleigh.md) separates first-interaction conservation from diffuse power and polarization errors.

## Run from a checkout

Use Python 3.12 or later and the package-pinned JAX 0.12.1. The drivers below enable FP64. The `prototype` extra provides SciPy and Matplotlib. Add `benchmark` for external comparisons that read FITS, including POLARIS.

```sh
python -m pip install -e '.[test,prototype,benchmark]'
python benchmarks/rayleigh_slab.py \
  --output-dir benchmarks/results/local/rayleigh-slab \
  --plot benchmarks/results/local/rayleigh-slab/diagnostics.png
python benchmarks/scientific_stress.py --strict \
  --report benchmarks/results/local/scientific_stress_report.json
```

The slab driver compares against a continuous polarized transfer solution. The stress driver checks forward solutions, tangent derivatives and projected adjoints against independent references. Keep local reruns under the ignored `benchmarks/results/local/` directory or in a temporary directory. Use a fresh working directory for each external run so its inputs and provenance stay together. Select reports and figures for version control after reviewing the comparison. [Stress coverage and retained failures](scientific_review.md#stress-coverage-and-retained-discrepancies)

[Extreme branch benchmarks and reproduction commands](extreme.md) · [Source iteration](extreme.md#source-iteration) · [Explicit path differentiation](extreme_paths.md) · [Oblique and axial scattering sweeps](extreme_sweeps.md) · [Thick and sparse Mueller clouds](extreme_mueller.md)

Recent results cover [scattering workspace](extreme.md#scattering-workspace), [channel batching and multilevel CO excitation](extreme.md#channel-batching-and-multilevel-excitation) and [resolved CN](extreme_resolved.md). The [OH and CN branch audit](polaris_normalization.md#cn-and-oh-branch-audit) preserves raw same-column POLARIS measurements, with separate checks of component strengths and polarization at finite optical depth.

See [grouped CN profiles](extreme.md#grouped-cn-profiles) and [streamed CO transfer](extreme.md#streamed-co-transport) for earlier comparisons. The CO section includes independent excitation checks and a [scaling driver](nonlocal_cartesian_scaling.py) for NPZ populations, spectra and gradients.

[Two catalog OH windows](oh_pair.md) checks 1665 and 1667 MHz non-LTE polarization, collision mixtures, hidden inversion and FP32 radio emissivity.
[Mixed OH camera cost](oh_camera_cost.md) measures native dispersed LTE plus dust transfer and both AD directions.

[M22 non-local OH](milestones.md#m22-oh) checks the coupled populations and IQUV against a separate SciPy solution. A density perturbation off the camera ray tests whether radiative exchange affects its Zeeman V spectrum.

[Ordered Zeeman transfer](zeeman_layers.md) separates circular-mode signs, foreground absorption and weak-field fit bias on a fixed sightline.

[Oblique camera costs](cats_camera_cost.md) measures native dust images and both derivative directions at fixed sampling.

[CATS dust and OH polarimetry](cats_polarimetry.md) checks a local magnetic perturbation in three oblique views, sky rotation, circular polarity and the installed CLI.

[M23 CATS CO](milestones.md#m23-co) compares three-view integrated intensity and its abundance response under refinement of the energy levels, angles, frequency grids and spatial resolution. · [Grid size, accuracy and hardware costs](cats_co_scale.md)

[Aligned-star refinement](aligned_refinement.md) separates angular and spatial errors in native polarized images and their derivatives using a homogeneous FFT reference. [Two-star shadow and embedded-source checks](aligned_shadow.md)

## External comparisons

| Reference | What to run | What the comparison tests |
| --- | --- | --- |
| RADMC-3D | With the pinned executable, run `python -m benchmarks.radmc_rayleigh_slab --radmc3d /path/to/radmc3d --output-dir benchmarks/results/local/radmc-rayleigh`. | Compares emergent Stokes from a plane-parallel Rayleigh slab against Monte Carlo images from multiple seeds. [Case and sampling](milestones.md#self-consistent-rayleigh-slab) · [Report](results/radmc_rayleigh_slab_report.json) · [Thin CATS comparison](milestones.md#thin-cats-dust-and-zeeman-reference) |
| POLARIS | Use the pinned executable and corresponding scalar and Zeeman OH catalogs with `python benchmarks/polaris_normalization_audit.py`. The audit page lists the full command and catalog names. | Tests raw integrated opacity at identical OH columns against the Einstein-A calculation. The raw split-opacity discrepancy remains in the archive. [Audit and reproduction](polaris_normalization.md#executable-audit-on-identical-columns) · [Report](results/polaris_normalization_report.json) |
| LOC | Use an unmodified pinned `LOC_OT.py`, public two-partner LAMDA CO data and a Python environment with PyOpenCL and a CPU OpenCL platform. Run `python benchmarks/nonlocal_loc.py` for the camera and `python benchmarks/loc_reference_checks.py` for the collision and thermal reference checks. | The synchronized camera tests propagation at fixed final populations. The separate full-box thermal test records a failed reference criterion. [Commands and scope](scientific_review.md) · [Camera](results/loc_synchronized_camera_report.json) · [Reference checks](results/loc_reference_checks_report.json) |

See the [pinned reference revisions](scientific_review.md#reproducibility-and-resources), [milestones](milestones.md) and [derivative audit](audit_derivatives.md) for the full comparison scope and remaining discrepancies.

## Continuous integration

Pushes to `extreme` run Ruff and FP32 checks with JAX x64 disabled and enabled. Pull requests targeting `main` run CPU regression and the full `--strict` scientific stress suite. Pushes to `main` run CPU regression. Manual runs of **Numerical regression** select CPU regression by default or stress alone with `strict_stress` enabled. Download the respective `cpu-benchmark-reports` and `scientific-stress-report` artifacts. [Workflow](../.github/workflows/numerical-regression.yml)
