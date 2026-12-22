# Archived benchmark results

English · [简体中文](README.zh-CN.md)

These records preserve the inputs and comparison metrics reported for specific validation runs. The JSON reports describe the tested configurations, and the PNG figures visualize selected cases. The reports include unresolved discrepancies, failed criteria, and convention-matched comparisons alongside raw comparisons. See the [benchmark instructions](../README.md) for reruns and the [scientific review](../scientific_review.md) for the scope of the evidence.

| Case | Reports and figures |
| --- | --- |
| [Oblique and axial scattering sweeps](../extreme_sweeps.md) | [Oblique](extreme_sweep_report.json) · [Axial](extreme_axial_report.json) |
| 3D scattering memory | [Source iteration](extreme_source_iteration_report.json) · [Explicit path differentiation](extreme_paths_report.json) · [Methods](../extreme_paths.md) |
| Finite-depth CATS prototype and multiview | [Prototype report](prototype_report.json) · [Prototype figure](prototype_diagnostics.png) · [Multiview report](cats_multiview_report.json) · [Multiview figure](cats_multiview_diagnostics.png) |
| Unified forward workflow, oblique projection and coupled line–dust transfer | [Workflow](forward_workflow_report.json) · [Oblique](oblique_forward_report.json) · [Coupled](coupled_forward_report.json) |
| CoreFinder continuum and OH maps | [Case and comparison scope](corefinder-validation.md) · [Metrics](corefinder_maps_report.json) · [Dust map](corefinder_dust_polarization.png) · [Zeeman map](corefinder_zeeman.png) |
| Zeeman across optical depths and molecular OH | [Optical-depth report](zeeman_depth_report.json) · [Optical-depth figure](zeeman_depth_diagnostics.png) · [OH report](oh_observation_report.json) · [OH figure](oh_diagnostics.png) · [OH with local non-LTE illumination](nonlte_oh_illumination_report.json) |
| Overlapping anomalous CN lines | [Report](anomalous_cn_report.json) · [Figure](anomalous_cn_diagnostics.png) |
| POLARIS OH normalization and dispersion | [Historical raw and matched OH](polaris_oh_report.json) · [Same-column opacity audit](polaris_normalization_report.json) · [Oblique dispersion audit](polaris_dispersion_report.json) |
| POLARIS H I Zeeman | [Historical propagation report](polaris_zeeman_report.json) · [Historical figure](polaris_zeeman_diagnostics.png) · [Same-column statistical-weight audit](polaris_hi_catalog_report.json) |
| Local and non-local CO excitation | [Local report](co_nonlte_report.json) · [Local figure](co_nonlte_diagnostics.png) · [Non-local slab](nonlocal_co_report.json) · [Independent Cartesian excitation](nonlocal_cartesian_report.json) |
| [Non-local OH excitation and Zeeman transfer](../milestones.md#m22-oh) | [Balance, spectra and off-ray response](oh_nonlocal_report.json) · [Spectra and controls](oh_nonlocal.png) · [Angular refinement](oh_nonlocal_angles.json) |
| [CATS CO resolution](../milestones.md#m23-co) | [Independent solve](cats_co_reference.json) · [Refinements and response](cats_co_report.json) · [Levels](cats_co_levels.png) · [Spatial grid](cats_co_spatial_cats.png) · [Local escape](cats_co_closure_cats.png) |
| [CO spatial subdivision controls](../cats_co_spatial.md) | [Signed changes](cats_co_spatial.json) · [Intensity and abundance response](cats_co_spatial.png) |
| [CO quadrature and surface refinement](../cats_co_p0.md) | [Accuracy, derivatives and cost](cats_co_p0.json) · [Four methods](cats_co_p0.png) |
| LOC CO camera | [Historical comparison](loc_comparison_report.json) · [Synchronized fixed-population comparison](loc_synchronized_camera_report.json) · [Fixed-population spectral refinement](loc_camera_refinement_report.json) |
| LOC CO reference checks | [Collision input and full-box thermal gate](loc_reference_checks_report.json) · [JAXPolRT same-input thermal target](loc_jax_thermal_report.json) |
| Rayleigh plane-parallel and Cartesian slabs | [Independent slab report](rayleigh_slab_report.json) · [Slab figure](rayleigh_slab_diagnostics.png) · [RADMC-3D slab report](radmc_rayleigh_slab_report.json) · [Cartesian slab](cartesian_rayleigh_slab_report.json) |
| Three-dimensional Gaussian dust cylinder | [RADMC-3D comparison report](gaussian_cylinder_report.json) · [Figure](gaussian_cylinder_diagnostics.png) |
| Tabulated and aligned scattering | [Mueller Cartesian](mueller_cartesian_report.json) · [Aligned dipole Cartesian](aligned_cartesian_report.json) · [Aligned-cloud scaling](aligned_cloud_scaling_report.json) · [Geometry streaming](scattering_streaming_report.json) |
| Dust radiative equilibrium | [Fixed-temperature camera and RADMC-3D comparison](dust_equilibrium_report.json) · [Spatial refinement](dust_equilibrium_spatial_report.json) |
| Scientific stress and computing resources | [FP64 stress report](scientific_stress_report.json) · [Scattering validation and scaling](scattering-validation.md) · [High-precision Rayleigh audit](scattering_decimal_report.json) · [Rayleigh CPU resources](rayleigh_resources_cpu.json) · [Solver CPU resources](solver_resources_cpu.json) · [Transport performance](transport_performance_report.json) |
| Extreme branch versus v0.1.1 | [Geometry, CO and aligned scattering report](extreme_initial_report.json) · [Measurement scope and reproduction](../extreme.md) · [Volume scattering and spectral tiles](extreme_volume_report.json) · [Scattering solvers, stellar sources and axial CO](extreme_throughput_report.json) |
| Extreme camera forward and reverse transport | [CATS coupling and scalar CO resource report](extreme_camera_report.json) · [GPU run instructions](../cuda_handoff.md) |
| Extreme CN weak-field and mixed-field camera | [CPU resources and independent transfer checks](extreme_cn_report.json) · [Voigt memory and derivatives](extreme_voigt_report.json) · [Reproduction](../extreme.md#weak-field-cn-camera) |
| Grouped profiles and 3D CO | [CN resources and spectra](extreme_cn_blocks_report.json) · [3D CO transport and gradients](extreme_co_transport_report.json) · [Measurement and reproduction](../extreme.md#grouped-cn-profiles) |
| Scattering, channel batching and multilevel CO | [GMRES workspace and independent solutions](extreme_krylov_report.json) · [Camera compilation and boundary derivatives](extreme_channel_report.json) · [Multilevel excitation](extreme_multiline_report.json) · [Reproduction](../extreme.md#scattering-workspace) |
| Resolved CN and OH/CN branch audit | [Strong-field spectra and gradients](extreme_resolved_report.json) · [Branch weights and same-column POLARIS runs](polaris_branch_report.json) · [Physical interpretation](../polaris_normalization.md#cn-and-oh-branch-audit) |
| Legacy observation-operator validation | [Analytic report](analytic_observation_report.json) · [CATS report](observation_report.json) · [CATS figure](observation_diagnostics.png) |

Write new runs to the ignored `benchmarks/results/local/` directory or a temporary directory. When adding an archived result, record the comparison scope, data provenance, external revision when applicable, precision, discretization, error metric and outcome. Retain the raw comparison and any failed thresholds when recording a convention-matched result. Publish transient CI reports through the workflow's artifacts. [Numerical regression workflow](../../.github/workflows/numerical-regression.yml)
