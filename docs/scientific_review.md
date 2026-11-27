# Scientific review and numerical hardening

This review covers the shipped forward models, the M16 and M17 implementations in this change, and their derivatives on JAX 0.12.1 in FP64 on CPU. The acceptance criteria are forward physics, residuals, derivative equations and reproducible observables. Inversion success is outside these acceptance criteria.

## Convergence and derivatives

Local excitation, slab non-local excitation and dust equilibrium retain their nonlinear convergence diagnostics. Their physical results become NaN when the population or energy solution fails the stated criterion. Implicit tangent and adjoint solutions additionally check their own original linear equations. A small nonlinear residual alone does not accept a failed linear solve. The CLI rejects a named local-excitation result containing failed cells before writing an archive. Rayleigh scattering checks unpreconditioned primal, tangent and transpose residuals and propagates invalid moments to invalid camera Stokes. [Population tests](../tests/test_population_integrity.py) · [Scattering tests](../tests/test_scattering_integrity.py)

These tests force insufficient nonlinear iterations and unsuccessful derivative solves, including a converged primal with an invalid linearization. Valid solutions are compared with independently assembled balance matrices, finite differences and transpose equations. The convergence masks and iteration counts are diagnostics with no physical derivative. [Derivative inventory](audit_derivatives.md)

Residual acceptance certifies the equations represented in floating point. It does not certify that a very small observable response survives cancellation in the operator or its differentiated right-hand side. The stress results below retain failures in that regime.

## Differentiable inputs

The forward interface accepts a continuous parameter PyTree with opacities, alignment, abundances, background temperatures, local escape lengths and supported beam and channel parameters. Spectroscopy selection, grid topology, prepared ray geometry, array shapes and kernel support stay fixed while tracing. Scene array overrides take precedence over the parameter defaults. Values must remain in the physical domain, including ordered receiver edges and passive opacities. [API example](forward.md#continuous-forward-parameters) · [PyTree gradient test](../tests/test_forward_parameters.py)

The test compares the PyTree path with the existing configuration path and checks a physical directional derivative and its adjoint. It includes the full forward and instrument calculation. Additive perturbations of individual cells, zero field and vacuum are also audited. A vacuum perturbation that creates material is distinct from holding an empty cell fixed during a multiplicative density change. [Stress driver](../benchmarks/scientific_stress.py)

For named local excitation, an empty cell's emissivity derivative uses the zero-density fractional-population limit. Radiative balance fixes populations within a radiatively connected group. Leading-order collisional exchange fixes relative populations of disconnected radiative groups. If that limiting problem is still indeterminate, the result is invalidated. Displayed vacuum fractions remain zero, while coefficients use the limiting fractions before multiplication by number density.

## Independent opacity normalization

At the pinned POLARIS revision, the raw OH scalar opacity agrees with the Einstein-A coefficient. The split camera produces twice the frequency-integrated Stokes I opacity for the same column, including zero field. The derivation and a new executable comparison locate the extra factor in its dipole projection coefficients. The historical matched overlays therefore validate propagation conditional on a matched opacity and convention. They do not establish equal-column physical opacity agreement. Both raw and matched historical reports remain available. [Normalization derivation and executable evidence](polaris_normalization.md) · [Raw audit report](polaris_normalization_report.json)

## Stress coverage and open failures

The stress driver evaluates independently computed forward values, JVPs and projected VJPs using fixed thresholds. It covers zero and additive field perturbations, vacuum opacity, velocity offsets of 150 line widths, strong magnetic splitting, Voigt damping over several decades, large Faraday rotation and thick polarized modes. Failed cases stay in the report, and `--strict` returns failure when any gate fails. [Driver](../benchmarks/scientific_stress.py) · [Derivative audit](audit_derivatives.md)

The audit repaired the normal Gaussian triplet's nearly transparent mode. Its small absorption eigenvalue now uses a positive profile factorization instead of subtracting two large rounded coefficients. At nominal optical depths $10^6$ and $10^{10}$, the structured triplet and its direct-contrast forward path pass the original circular-mode checks, including JVPs and VJPs. This factorization does not cover a general mixed dust matrix or arbitrary incident polarized boundary at those extreme parameters.

An extreme slab with total optical depth $10^5$ and scattering albedo $1-10^{-10}$ still has an unresolved derivative failure. A 76-digit solution of the independent moment equations gives a scattering response norm near $4.95\times10^{-13}$, while floating-point subtraction in the production implicit equation loses accuracy on that scale. The small primal and linear residuals do not bound the relative error of this tiny response. The material and angular discretization also limit the physical interpretation of such a thick individual zone. This case remains outside demonstrated derivative accuracy. [High-precision reproduction](../benchmarks/scattering_decimal_audit.py)

The strict stress run retains two failed flags. The scattering failure above is unresolved. The original vacuum case also retains a compound gate failure because its fixed finite probe has truncation error $3.22\times10^{-5}$ against the original $3\times10^{-5}$ threshold. The repaired analytic JVP and VJP agree with the limiting response to $2\times10^{-12}$ relative, and the finite-probe error halves when the step halves. The probe or threshold was not changed to turn the original flag green. [Complete stress report](scientific_stress_report.json)

## Scattering memory

For an $N^3$ grid, fixed angular count $A$ and $O(N)$ segments per ray, storing a padded path for every angle and target cell requires $O(AN^4)$ memory. The conservative bound with int32 cell indices and FP64 lengths is $12AN^3(3N-2)$ bytes. At $N=64$ and $A=128$ this is about 76.5 GB before coefficients and differentiation workspaces.

An investigated transport sweep that generates and consumes geometry by direction and target-cell blocks reduces simultaneously stored geometry. It preserves the same piecewise-constant ray integrals. This remains a prototype evaluation, and a large-cloud scattering performance claim requires an integrated implementation and matched numerical checks. [Scalability measurements and limits](scattering_scalability.md)

## Physics and prescribed quantities

| Process | Current physical scope | Inputs or missing couplings |
| --- | --- | --- |
| Dust emission and dichroic absorption | Ordered finite-depth IQUV, including line-window coupling | Grain optical properties and alignment are prescribed |
| Dust equilibrium | Non-gray absorption and thermal re-emission on a Cartesian grid with isotropic open-boundary illumination | No scattering in the heating solve, stochastic heating or self-consistent alignment |
| Normal and anomalous Zeeman | LTE isotropic magnetic sublevels, overlapping anomalous components and optional dispersion | No magnetic-sublevel statistical-equilibrium solve |
| Local molecular excitation | Finite local escape-probability closure with collisional and blackbody rates | No intercell radiation exchange |
| Non-local molecular excitation | Plane-parallel, stratified scalar multilevel CO with two-sided line radiation | No general 3D non-local solver, dust in excitation, line overlap or maser saturation |
| Rayleigh scattering | Self-consistent polarized slab and Cartesian moments | Scalar extinction and the stated boundary conditions, no general aligned-grain Mueller transport |
| Oblique observation | Exact voxel ray segments and conservative finite-pixel column integrals | Material derivatives at fixed geometry, subpixel Stokes requires quadrature convergence |
| Instrument operators | Gaussian beam, finite spectral channels and scalar primary-beam complex Stokes visibilities | No full antenna Jones calibration or noise likelihood |

The non-local slab output can supply populations to a camera that includes dust. This combination holds those populations fixed during the camera transport and does not add dust feedback to the excitation equations.

## Reproducibility and resources

The regular CPU regression runs in GitHub Actions with Python 3.12 and the package-pinned JAX 0.12.1. The manually selected strict stress job retains its JSON even on failure. External solver comparisons are explicit benchmark commands with pinned reference revisions. No tolerance or reference solution is changed to turn a failed case into a passing case. Vendor constant and lookup conventions are derived from source and reported alongside the original discrepancies. [CPU regression workflow](../.github/workflows/numerical-regression.yml)

The resource driver reports tracing/lowering, compilation, first execution and synchronized warm execution separately. Linux peak RSS is a measured cumulative process high-water mark, including imports and runtime. Compiler buffers are estimates, and device allocator counters are reported only if supplied by the device. The available execution environment exposes CPU only. GPU numerical correctness, execution time and device peak memory are unmeasured. [Resource driver](../benchmarks/solver_resources.py) · [CPU measurements](solver_resources_cpu.json)

```sh
python -m pytest -q
python benchmarks/scientific_stress.py --strict --report /tmp/stress.json
python benchmarks/solver_resources.py --co-catalog /path/to/molecule_co.inp \
  --platform cpu --report /tmp/cpu-resources.json
```

The strict stress command currently exits with failure while retaining its complete JSON. The same resource driver accepts `--platform gpu` on a machine with a compatible JAX device.

The M16 benchmark still returns failure at its original raw fixed-temperature camera threshold of $10^{-5}$. The raw error is $3.66\times10^{-4}$. A separate source-derived convention check reaches $1.61\times10^{-13}$ and does not replace the raw failure. The preserved report includes both criteria and the original numerical thresholds. [M16 report](dust_equilibrium_report.json)

| Reference | Pinned revision |
| --- | --- |
| RADMC-3D | `669afb6063f8052c9d0f8a95e590a96afc3563a5` |
| POLARIS | `03280f5a555952bd5c6c3dcd7c881454ed637c24` |
| LOC | `4fec8e76f0545ad14ec7760c4c1494e27e20d948` |

M16 and M17 are documented with their external and independent comparisons. Local residual, global energy balance, mesh convergence, Monte Carlo variance and closure error are separate reported quantities. [Milestone evidence](milestones.md#dust-radiative-equilibrium)
