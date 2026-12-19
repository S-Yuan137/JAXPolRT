# Scientific review and numerical hardening

English · [简体中文](scientific_review.zh-CN.md)

This review records audits of the shipped forward models and their derivatives on JAX 0.12.1 in FP64 on CPU, including M16, M17 and later transport additions. The acceptance criteria are forward physics, residuals, derivative equations and reproducible emergent observables. Ideal-camera products sample those observables in direction, position and frequency.

## Convergence and derivatives

Local excitation, slab non-local excitation and dust equilibrium retain their nonlinear convergence diagnostics. Their physical results become NaN when the population or energy solution fails the stated criterion. Implicit tangent and adjoint solutions additionally check their own original linear equations. A small nonlinear residual alone does not accept a failed linear solve. The CLI rejects a named local-excitation result containing failed cells before writing an archive. Rayleigh scattering checks unpreconditioned primal, tangent and transpose residuals and propagates invalid moments to invalid camera Stokes. [Population tests](../tests/test_population_integrity.py) · [Scattering tests](../tests/test_scattering_integrity.py)

These tests force insufficient nonlinear iterations and unsuccessful derivative solves, including a converged primal with an invalid linearization. Valid solutions are compared with independently assembled balance matrices, finite differences and transpose equations. The convergence masks and iteration counts are diagnostics with no physical derivative. [Derivative inventory](audit_derivatives.md)

Residual acceptance certifies the equations represented in floating point. The scattering stress audit separately measures whether a very small response survives cancellation in the operator and tangent forcing.

In opaque, near-conservative Cartesian cells, Rayleigh and aligned-dipole solvers also check whether escape or absorption resolves local scattering feedback in the working precision. If the check fails, the solve returns invalid moments and gradients. The command line rejects any nonfinite archive product, including a camera failure after a successful volume solve. Strict scientific audits test each forward, tangent and adjoint error independently for finiteness and tolerance. [Opaque scattering regression](../tests/test_thick_scattering.py) · [CLI regression](../tests/test_aligned_workflow.py) · [Strict stress checks](scientific_stress.py)

A blackbody bath around a uniform, opaque absorbing voxel supplies an exact temperature and temperature derivative. The LTE camera also retains the absolute transmitted and emitted Stokes intensity when direct contrast is requested. The regression uses a cold layer in front of a bright boundary. [Thermal regression](../tests/test_dust_equilibrium_thick.py) · [Native radiance regression](../tests/test_native_radiance.py)

Tabulated Mueller scattering also checks the physical Stokes cone and local intensity feedback. A normalized forward lobe with six ordinates produced negative intensity at a residual of $1.11\times10^{-16}$ in the independent audit. The regression covers both illuminated and dark versions and rejects the result in each. Angular refinement remains a separate check. [Regression](../tests/test_mueller_workflow.py) · [Tabulated solver reference](../docs/mueller_cartesian.md)

## Differentiable inputs

The forward interface accepts a continuous parameter PyTree with opacities, alignment, abundances, background temperatures, local escape lengths and supported beam and channel parameters. Spectroscopy selection, grid topology, prepared ray geometry, array shapes and kernel support stay fixed while tracing. Scene array overrides take precedence over the parameter defaults. Values must remain in the physical domain, including ordered receiver edges and passive opacities. [API example](../docs/forward.md#continuous-forward-parameters) · [PyTree gradient test](../tests/test_forward_parameters.py)

The test compares the PyTree path with the existing configuration path and checks a physical directional derivative and its adjoint. It includes the full forward and instrument calculation. Additive perturbations of individual cells, zero field and vacuum are also audited. A vacuum perturbation that creates material is distinct from holding an empty cell fixed during a multiplicative density change. [Stress driver](scientific_stress.py)

For named local excitation, emission and extinction responses in an empty cell depend on the fractional populations as density approaches zero from above. The solver finds closed classes of directed radiative transitions. Even in a single Λ system with multiple dark states, radiative cascade probabilities and first-order collisional exchange can select their relative populations. For a unique limit, vacuum diagnostics display zero fractions and the coefficients use the limiting fractions before multiplication by number density. If the limit remains underdetermined at this order or the inputs are invalid, the solve fails and the fractions and affected spectra retain NaNs. [Dark vacuum test](../tests/test_dark_vacuum.py) · [Population and derivative tests](../tests/test_population_integrity.py)

## Independent opacity normalization

At the pinned POLARIS revision, the raw OH scalar opacity agrees with the Einstein-A coefficient. The split camera produces twice the frequency-integrated Stokes I opacity for the same column, including zero field. The derivation and a new executable comparison locate the extra factor in its dipole projection coefficients. The historical matched overlays therefore validate propagation conditional on a matched opacity and convention. They do not establish equal-column physical opacity agreement. Both raw and matched historical reports remain available. [Normalization derivation and executable evidence](polaris_normalization.md) · [Raw audit report](results/polaris_normalization_report.json)

The two-layer oblique OH audit uses paired polarized backgrounds to isolate the propagation matrix. At the same molecular columns the source-derived POLARIS coefficients reproduce the transmitted polarized differential to $3.30\times10^{-6}$ of the corresponding Stokes peaks, including the imaginary profile factor and dispersion signs. The production JAX model follows the independently projected full complex Voigt profiles. Its additive one-layer field JVP agrees with the SciPy reference to about $2.03\times10^{-10}$ of peak. [Dispersion audit](polaris_normalization.md#oblique-dispersion-and-stokes-conventions) · [Full report](results/polaris_dispersion_report.json)

In H I, the pinned catalog gives both levels weight 3. The physical hyperfine levels have weights 1 and 3. At the same column and 80 K the measured POLARIS scalar and split integrated opacities are 0.666525 and 1.333050 times the physical value. Both agree with the predicted effect of the catalog and camera coefficients to $2.14\times10^{-10}$ relative. [Derivation](polaris_normalization.md#h-i-statistical-weights-at-fixed-column) · [H I report](results/polaris_hi_catalog_report.json)

<a id="co-loc-reference-audit"></a>

## CO–LOC reference audit

The M17 comparison driver originally read LOC's periodic population checkpoint and labelled the replay as using the same populations. The archived logs show checkpoints at iteration 24 and cameras at iterations 25 or 27. The audit takes a snapshot at the camera hand-off in the pinned LOC reference and records its identity separately from the periodic checkpoint. It compares continuous propagation and the LOC camera discretization at fixed populations. This tests the camera step. The independent M20 dense reference still supplies the test of coupled excitation in a nonuniform three-dimensional cloud. [LOC checkpoint and early stop](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L3653-L3669) · [Archived M17 comparison](results/loc_comparison_report.json) · [M20 reference](results/nonlocal_cartesian_report.json)

In the two historical 121-channel cases, the stale checkpoint accounts for at most 0.00924% of the LOC contrast peak. Continuous Doppler shifts give 1.39–1.59% peak residuals with the verified final populations. Integer shifts alone reduce them to 0.10–0.16%. Matching LOC's width table and profile truncation gives about 0.0022% on exact cell lengths. Matching LOC's axial ray steps as well gives at most $2.02\times10^{-7}$ of peak across the historical and host-solver repeats. The LOC rules are implemented in the comparison helper. The JAXPolRT camera continues to use continuous detunings. [Synchronized camera report](results/loc_synchronized_camera_report.json) · [Discrete camera helper](loc_camera.py)

The spectral refinement repeats the $33\times33\times9$ camera with 121, 241, 481 and 961 channels, zero population iterations, and byte-identical input from step 27. The largest velocity rounding change falls from 9.17 to 1.30 m/s. The peak-normalized CO(2–1) difference from continuous propagation falls from 1.58% at 121 channels to 0.91% at 481, then rises to 1.08% at 961. The fully matched camera differs by at most $2.53\times10^{-7}$ of peak across the four grids. The refinement keeps excitation and geometry fixed. [Fixed-population refinement report](results/loc_camera_refinement_report.json)

New spectral refinements require the original run directory and its provenance report. The driver verifies the catalog, reference source and kernel, camera inputs, final population snapshot and original spectra against their recorded hashes. It replays the entire original camera at the original channel count before testing finer grids. To refine a run made before these hashes were recorded, regenerate the base comparison with `benchmarks/nonlocal_loc.py`. [Refinement driver](loc_camera_refinement.py)

LOC's Cartesian `clsolve 1` branch seeks through float32 collision fractions using an offset in elements. The M17 inputs repeated the same para/ortho-H₂ pair and the archived batch starts preserve that pair's parity. A spatially varying mixture requires a checked reader. The `clsolve 0` reader is suitable for the fully occupied validation boxes. It skips low-density or low-abundance cells before reading the next row, so a future vacuum test with a collision-partner file requires a separate reader check. `nside 0` is a six-direction debug path and its blackbody equilibrium is a diagnostic failure case. The physical reference checks use positive NSIDE and evaluate the entire box. [LOC collision reader](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L2678-L2691) · [Host reader](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L2424-L2431) · [Boundary weighting](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L1090-L1102)

In an independent 24-cell fixture with the public LAMDA catalog and spatially varying collision fractions, the largest CO(1–0) excitation-temperature difference between the device and host solvers falls from 3.03 K to about 17 μK after correcting the device byte offset in a temporary LOC copy. In a separate 24-cell thermal fixture with gas and background at 2.725 K, the maximum full-box CO(1–0) errors are about 200, 20.3, 3.93, 1.93 and 1.96 mK at NSIDE 0, 2, 4, 8 and 16. All cases reach LOC's population-update stop. The finest grid fails the fixture's 1 mK thermal gate, so this fixture cannot yet serve as a validated LOC reference for nonuniform three-dimensional excitation. These errors depend on the physical fixture and angular rule. [Collision and full-box report](results/loc_reference_checks_report.json) · [Public CO data](https://home.strw.leidenuniv.nl/~moldata/CO.html)

JAXPolRT also ran the same thermal fixture using its gas and collision-partner arrays, the same spectroscopy and 48 JAX angular directions. The maximum full-box equilibrium errors were 0.023 μK for CO(1–0) and 0.118 μK for CO(2–1). The maximum relative rate-balance residual was $2.91\times10^{-13}$. This comparison uses the analytic thermal target for both codes. [JAX same-input report](results/loc_jax_thermal_report.json)

Run the spectral refinement from the case directory produced by `benchmarks/nonlocal_loc.py`. The full-box driver writes its JSON even when the thermal gate fails. Both commands require a Python environment with PyOpenCL and a CPU OpenCL platform.

```sh
python benchmarks/loc_camera_refinement.py --loc /path/to/LOC_OT.py \
  --loc-python /path/to/python-with-opencl --case /tmp/jaxpolrt-loc/w33_n2_c121 \
  --workdir /tmp/jaxpolrt-loc-camera
python benchmarks/loc_reference_checks.py --loc /path/to/LOC_OT.py \
  --loc-python /path/to/python-with-opencl --catalog /path/to/co.dat \
  --workdir /tmp/jaxpolrt-loc-reference-checks
```

## Stress coverage and retained discrepancies

The stress driver evaluates forward values, JVPs and projected VJPs against independent references using fixed thresholds. It covers zero and additive field perturbations, vacuum opacity, velocity offsets of 150 line widths, strong magnetic splitting, Voigt damping over several decades, large Faraday rotation and thick polarized modes. `--strict` enforces the forward and derivative checks. `--strict-historical` also enforces the archived probe and reference criteria. Both modes report the original discrepancies. [Driver](scientific_stress.py) · [Derivative audit](audit_derivatives.md)

The audit repaired the normal Gaussian triplet's nearly transparent mode. Its small absorption eigenvalue now uses a positive profile factorization instead of subtracting two large rounded coefficients. At nominal optical depths $10^6$ and $10^{10}$, the structured triplet and its direct-contrast forward path pass the original circular-mode checks, including JVPs and VJPs. This factorization does not cover a general mixed dust matrix or arbitrary incident polarized boundary at those extreme parameters.

For the Rayleigh slab at optical depth $10^5$ and albedo $1-10^{-10}$, the source-moment flux formulation preserves the weak additive scattering response. The 76-digit reference gives a response norm of $4.95\times10^{-13}$; the relative JVP and projected VJP errors are $2.94\times10^{-6}$ and $2.86\times10^{-11}$ against the existing $3\times10^{-5}$ threshold. The dense FP64 reference response differs from the Decimal result by 70.7%, and its historical comparison still fails. The response is sensitive to the chosen angular quadrature. [High-precision reproduction](scattering_decimal_audit.py) · [Flux balance and conditioning](../docs/scattering_scalability.md#accuracy-beyond-equation-convergence)

The fixed finite probe for additive vacuum density still differs from the analytic zero-density limit by $3.22\times10^{-5}$ at the original $3\times10^{-5}$ threshold. A one-sided Richardson extrapolation removes the leading finite-step error and agrees with the same analytic limit within $6.48\times10^{-10}$. The JVP and VJP agree to $2.00\times10^{-12}$. The original finite-probe failure remains reproducible. [Complete stress report](results/scientific_stress_report.json)

## Scattering memory

For an $N^3$ grid, fixed angular count $A$ and $O(N)$ segments per ray, storing a padded path for every angle and target cell requires $O(AN^4)$ memory. The conservative bound with int32 cell indices and FP64 lengths is $12AN^3(3N-2)$ bytes. At $N=64$ and $A=128$ this is about 76.5 GB before coefficients and differentiation workspaces.

The aligned electric-dipole solver generates and consumes paths by direction or stellar source and target-cell block. It preserves piecewise-constant ray integrals and has been benchmarked through a finite-depth $12^3$ cloud with 16 directions. The tabulated Mueller and Cartesian Rayleigh solvers still use padded path arrays. [Scalability measurements and limits](../docs/scattering_scalability.md) · [Aligned-cloud scaling report](results/aligned_cloud_scaling_report.json)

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

The regular CPU regression runs in GitHub Actions with Python 3.12 and the package-pinned JAX 0.12.1. It includes the strict 76-digit scattering comparison. The stress job runs on pull requests to `main` and by manual dispatch. It retains its JSON even on failure. External solver comparisons use pinned reference revisions. Vendor constants and lookup conventions are derived from source and reported alongside the original discrepancies. [CPU regression workflow](../.github/workflows/numerical-regression.yml)

The resource driver reports tracing/lowering, compilation, first execution and synchronized warm execution separately. Linux peak RSS is a measured cumulative process high-water mark, including imports and runtime. Compiler buffers are estimates, and device allocator counters are reported only if supplied by the device. The available execution environment exposes CPU only. GPU numerical correctness, execution time and device peak memory are unmeasured. [Resource driver](solver_resources.py) · [CPU measurements](results/solver_resources_cpu.json)

```sh
python -m pytest -q
python benchmarks/scientific_stress.py --strict --report /tmp/stress.json
python benchmarks/solver_resources.py --co-catalog /path/to/molecule_co.inp \
  --platform cpu --report /tmp/cpu-resources.json
python benchmarks/solver_resources.py --fixture rayleigh \
  --platform cpu --report /tmp/rayleigh-resources.json
```

The strict stress run passes. The resource driver accepts `--platform gpu` on a machine with a compatible JAX device.

For the M16 fixed-temperature camera, an independent closed-form ray integral predicts the signed SI versus RADMC-3D difference pixel by pixel using the pinned Planck constants and opacity lookup. The unexplained component is at most $1.64\times10^{-13}$ of contrast peak. The raw error of $3.66\times10^{-4}$ still fails its original $10^{-5}$ threshold and can be enforced with `--strict-raw-camera`. The original RADMC temperatures, maps and opacities are retained. [M16 report](results/dust_equilibrium_report.json)

| Reference | Pinned revision |
| --- | --- |
| RADMC-3D | `669afb6063f8052c9d0f8a95e590a96afc3563a5` |
| POLARIS | `03280f5a555952bd5c6c3dcd7c881454ed637c24` |
| LOC | `4fec8e76f0545ad14ec7760c4c1494e27e20d948` |

M16 and M17 are documented with their external and independent comparisons. Local residual, global energy balance, mesh convergence, Monte Carlo variance and closure error are separate reported quantities. [Milestone evidence](milestones.md#dust-radiative-equilibrium)
