# Scientific review and numerical hardening

English · [简体中文](scientific_review.zh-CN.md)

This review records audits of the shipped forward models and their derivatives on JAX 0.12.1 in FP64 on CPU, including M16, M17 and later transport additions. The acceptance criteria are forward physics, residuals, derivative equations and reproducible observables. Inversion success is outside these acceptance criteria.

## Convergence and derivatives

Local excitation, slab non-local excitation and dust equilibrium retain their nonlinear convergence diagnostics. Their physical results become NaN when the population or energy solution fails the stated criterion. Implicit tangent and adjoint solutions additionally check their own original linear equations. A small nonlinear residual alone does not accept a failed linear solve. The CLI rejects a named local-excitation result containing failed cells before writing an archive. Rayleigh scattering checks unpreconditioned primal, tangent and transpose residuals and propagates invalid moments to invalid camera Stokes. [Population tests](../tests/test_population_integrity.py) · [Scattering tests](../tests/test_scattering_integrity.py)

These tests force insufficient nonlinear iterations and unsuccessful derivative solves, including a converged primal with an invalid linearization. Valid solutions are compared with independently assembled balance matrices, finite differences and transpose equations. The convergence masks and iteration counts are diagnostics with no physical derivative. [Derivative inventory](audit_derivatives.md)

Residual acceptance certifies the equations represented in floating point. The scattering stress audit separately measures whether a very small response survives cancellation in the operator and tangent forcing.

Tabulated Mueller scattering also checks the physical Stokes cone and local intensity feedback. A normalized forward lobe with six ordinates produced negative intensity at a residual of $1.11\times10^{-16}$ in the independent audit. The regression covers both illuminated and dark versions and rejects the result in each. Angular refinement remains a separate check. [Regression](../tests/test_mueller_workflow.py) · [Tabulated solver reference](mueller_cartesian.md)

## Differentiable inputs

The forward interface accepts a continuous parameter PyTree with opacities, alignment, abundances, background temperatures, local escape lengths and supported beam and channel parameters. Spectroscopy selection, grid topology, prepared ray geometry, array shapes and kernel support stay fixed while tracing. Scene array overrides take precedence over the parameter defaults. Values must remain in the physical domain, including ordered receiver edges and passive opacities. [API example](forward.md#continuous-forward-parameters) · [PyTree gradient test](../tests/test_forward_parameters.py)

The test compares the PyTree path with the existing configuration path and checks a physical directional derivative and its adjoint. It includes the full forward and instrument calculation. Additive perturbations of individual cells, zero field and vacuum are also audited. A vacuum perturbation that creates material is distinct from holding an empty cell fixed during a multiplicative density change. [Stress driver](../benchmarks/scientific_stress.py)

For named local excitation, an empty cell's emissivity derivative uses the zero-density fractional-population limit. Radiative balance fixes populations within a radiatively connected group when that group's rate matrix has a unique stationary population. Leading-order collisional exchange fixes relative populations of disconnected radiative groups. An exactly dark vacuum can have several terminal states within a single connected group. The current limit solver flags this case as unconverged when the radiative balance is singular. Displayed vacuum fractions remain zero, while valid coefficients use the limiting fractions before multiplication by number density.

## Independent opacity normalization

At the pinned POLARIS revision, the raw OH scalar opacity agrees with the Einstein-A coefficient. The split camera produces twice the frequency-integrated Stokes I opacity for the same column, including zero field. The derivation and a new executable comparison locate the extra factor in its dipole projection coefficients. The historical matched overlays therefore validate propagation conditional on a matched opacity and convention. They do not establish equal-column physical opacity agreement. Both raw and matched historical reports remain available. [Normalization derivation and executable evidence](polaris_normalization.md) · [Raw audit report](polaris_normalization_report.json)

The two-layer oblique OH audit uses paired polarized backgrounds to isolate the propagation matrix. At the same molecular columns the source-derived POLARIS coefficients reproduce the transmitted polarized differential to $3.30\times10^{-6}$ of the corresponding Stokes peaks, including the imaginary profile factor and dispersion signs. The production JAX model follows the independently projected full complex Voigt profiles. Its additive one-layer field JVP agrees with the SciPy reference to about $2.03\times10^{-10}$ of peak. [Dispersion audit](polaris_normalization.md#oblique-dispersion-and-stokes-conventions) · [Full report](polaris_dispersion_report.json)

In H I, the pinned catalog gives both levels weight 3. The physical hyperfine levels have weights 1 and 3. At the same column and 80 K the measured POLARIS scalar and split integrated opacities are 0.666525 and 1.333050 times the physical value. Both agree with the predicted effect of the catalog and camera coefficients to $2.14\times10^{-10}$ relative. [Derivation](polaris_normalization.md#h-i-statistical-weights-at-fixed-column) · [H I report](polaris_hi_catalog_report.json)

## Stress coverage and retained discrepancies

The stress driver evaluates forward values, JVPs and projected VJPs against independent references using fixed thresholds. It covers zero and additive field perturbations, vacuum opacity, velocity offsets of 150 line widths, strong magnetic splitting, Voigt damping over several decades, large Faraday rotation and thick polarized modes. `--strict` enforces the forward and derivative checks. `--strict-historical` also enforces the archived probe and reference criteria. Both modes report the original discrepancies. [Driver](../benchmarks/scientific_stress.py) · [Derivative audit](audit_derivatives.md)

The audit repaired the normal Gaussian triplet's nearly transparent mode. Its small absorption eigenvalue now uses a positive profile factorization instead of subtracting two large rounded coefficients. At nominal optical depths $10^6$ and $10^{10}$, the structured triplet and its direct-contrast forward path pass the original circular-mode checks, including JVPs and VJPs. This factorization does not cover a general mixed dust matrix or arbitrary incident polarized boundary at those extreme parameters.

For the Rayleigh slab at optical depth $10^5$ and albedo $1-10^{-10}$, the source-moment flux formulation preserves the weak additive scattering response. The 76-digit reference gives a response norm of $4.95\times10^{-13}$; the relative JVP and projected VJP errors are $2.94\times10^{-6}$ and $2.86\times10^{-11}$ against the existing $3\times10^{-5}$ threshold. The dense FP64 reference response differs from the Decimal result by 70.7%, and its historical comparison still fails. The response is sensitive to the chosen angular quadrature. [High-precision reproduction](../benchmarks/scattering_decimal_audit.py) · [Flux balance and conditioning](scattering_scalability.md#accuracy-beyond-equation-convergence)

The fixed finite probe for additive vacuum density still differs from the analytic zero-density limit by $3.22\times10^{-5}$ at the original $3\times10^{-5}$ threshold. A one-sided Richardson extrapolation removes the leading finite-step error and agrees with the same analytic limit within $6.48\times10^{-10}$. The JVP and VJP agree to $2.00\times10^{-12}$. The original finite-probe failure remains reproducible. [Complete stress report](scientific_stress_report.json)

## Scattering memory

For an $N^3$ grid, fixed angular count $A$ and $O(N)$ segments per ray, storing a padded path for every angle and target cell requires $O(AN^4)$ memory. The conservative bound with int32 cell indices and FP64 lengths is $12AN^3(3N-2)$ bytes. At $N=64$ and $A=128$ this is about 76.5 GB before coefficients and differentiation workspaces.

The aligned electric-dipole solver generates and consumes paths by direction or stellar source and target-cell block. It preserves piecewise-constant ray integrals and has been benchmarked through a finite-depth $12^3$ cloud with 16 directions. The tabulated Mueller and Cartesian Rayleigh solvers still use padded path arrays. [Scalability measurements and limits](scattering_scalability.md) · [Aligned-cloud scaling report](aligned_cloud_scaling_report.json)

## Physics and prescribed quantities

| Process | Current physical scope | Inputs or missing couplings |
| --- | --- | --- |
| Dust emission and dichroic absorption | Ordered finite-depth IQUV, including line-window coupling | Grain optical properties and alignment are prescribed |
| Dust equilibrium | Non-gray absorption and thermal re-emission on a Cartesian grid with direction-dependent open-boundary illumination | No scattering in the heating solve, stochastic heating or self-consistent alignment |
| Normal and anomalous Zeeman | LTE and non-LTE parent-level populations, statistical magnetic-sublevel populations, overlapping anomalous components and optional dispersion | Magnetic-sublevel alignment, coherences and maser saturation remain outside the model |
| Local molecular excitation | Finite local escape-probability closure with collisions and a blackbody, prescribed mean intensity or propagated continuum | Molecular line radiation exchange is handled by the separate non-local solvers |
| Non-local molecular excitation | Scalar multilevel excitation in plane-parallel and open Cartesian geometries, including velocity-resolved intercell line exchange and checked implicit derivatives | The Cartesian excitation uses blackbody boundaries, Gaussian profiles and separate transition windows. Polarized formal transfer uses the resulting parent-level populations. |
| Rayleigh scattering | Self-consistent polarized slab and Cartesian moments, with unpolarized directional boundaries and attenuated direct point sources in Cartesian geometry | Scalar extinction, prescribed dust properties and Rayleigh phase function |
| Tabulated Mueller scattering | Self-consistent Cartesian IQUV transport for angle-dependent, mirror-symmetric phase matrices, including direct stellar beams and checked implicit derivatives | Random grain orientation, scalar extinction and prescribed optical properties and thermal sources. Validate angular quadrature for the supplied table. |
| Aligned dipole scattering | Self-consistent Cartesian continuum with projected reciprocal optical tensors, polarized thermal emission, dichroic extinction, birefringence and repeated scattering. Uses nine coherency components per voxel and streamed volume paths. | User-prescribed grain frames, temperature and tensors. Electric-dipole scattering covers the small-grain approximation. |
| Oblique observation | Exact voxel ray segments and conservative finite-pixel column integrals | Material derivatives at fixed geometry, subpixel Stokes requires quadrature convergence |
| Instrument operators | Gaussian beam, finite spectral channels and scalar primary-beam complex Stokes visibilities | No full antenna Jones calibration or noise likelihood |

The non-local slab output can supply populations to a camera that includes dust. This combination holds those populations fixed during the camera transport and does not add dust feedback to the excitation equations.

## Reproducibility and resources

The regular CPU regression runs in GitHub Actions with Python 3.12 and the package-pinned JAX 0.12.1. It includes the strict 76-digit scattering comparison. The manually selected stress job retains its JSON even on failure. External solver comparisons use pinned reference revisions. Vendor constants and lookup conventions are derived from source and reported alongside the original discrepancies. [CPU regression workflow](../.github/workflows/numerical-regression.yml)

The resource driver reports tracing/lowering, compilation, first execution and synchronized warm execution separately. Linux peak RSS is a measured cumulative process high-water mark, including imports and runtime. Compiler buffers are estimates, and device allocator counters are reported only if supplied by the device. The available execution environment exposes CPU only. GPU numerical correctness, execution time and device peak memory are unmeasured. [Resource driver](../benchmarks/solver_resources.py) · [CPU measurements](solver_resources_cpu.json)

```sh
python -m pytest -q
python benchmarks/scientific_stress.py --strict --report /tmp/stress.json
python benchmarks/solver_resources.py --co-catalog /path/to/molecule_co.inp \
  --platform cpu --report /tmp/cpu-resources.json
python benchmarks/solver_resources.py --fixture rayleigh \
  --platform cpu --report /tmp/rayleigh-resources.json
```

The strict stress run passes. The resource driver accepts `--platform gpu` on a machine with a compatible JAX device.

For the M16 fixed-temperature camera, an independent closed-form ray integral predicts the signed SI versus RADMC-3D difference pixel by pixel using the pinned Planck constants and opacity lookup. The unexplained component is at most $1.64\times10^{-13}$ of contrast peak. The raw error of $3.66\times10^{-4}$ still fails its original $10^{-5}$ threshold and can be enforced with `--strict-raw-camera`. The original RADMC temperatures, maps and opacities are retained. [M16 report](dust_equilibrium_report.json)

| Reference | Pinned revision |
| --- | --- |
| RADMC-3D | `669afb6063f8052c9d0f8a95e590a96afc3563a5` |
| POLARIS | `03280f5a555952bd5c6c3dcd7c881454ed637c24` |
| LOC | `4fec8e76f0545ad14ec7760c4c1494e27e20d948` |

M16 and M17 are documented with their external and independent comparisons. Local residual, global energy balance, mesh convergence, Monte Carlo variance and closure error are separate reported quantities. [Milestone evidence](milestones.md#dust-radiative-equilibrium)
