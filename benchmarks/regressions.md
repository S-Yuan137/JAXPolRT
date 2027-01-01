# JAXPolRT regression playbook

English · [简体中文](regressions.zh-CN.md)

Before changing a solver, find the observable at risk below. Each row links to runnable tests. The external comparisons have a separate section with the original discrepancies and the limits of each comparison.

## Run from the repository root

Use Python 3.12 or newer and the project's pinned JAX 0.12.1 in a development checkout.

```sh
python -m pip install -e '.[test,prototype]'
python -m pytest -q --strict-markers -m smoke
PYTHONPATH=. JAX_ENABLE_X64=0 python tests/test_single_precision.py
python -m pytest -q --strict-markers -m 'not smoke'
python benchmarks/scientific_stress.py --strict --report benchmarks/results/local/stress.json
```

- List fast cases with `python -m pytest --collect-only -q -m smoke`. To isolate a symptom, try `python -m pytest -q -k 'narrow_channels or opposite_views'`.
- Plain `python -m pytest -q` includes both groups. The pytest configuration enables x64. A separate FP32 process catches hidden dependencies on double precision. Check output and gradient dtypes in both environments.
- On PRs targeting main, [CI](../.github/workflows/numerical-regression.yml) runs the two CPU groups in order. Pure FP32 and scientific stress have their own jobs. Pushes to main skip the stress job by design. Select `strict_stress` in a manual run to run stress alone.

## Radiation, coordinates and frequency

| Symptom | Relationship to protect | Regression |
| --- | --- | --- |
| Reversing the view gives the wrong velocity, V or polarization angle | The sightline n points from the observer into the cloud. Project velocity and magnetic field onto n, positive away. Photons travel along −n. Transform the sky basis and layer order too. Check two non-isothermal layers in circular modes and signed weak-field fits on descending frequencies. | [Opposite views](../tests/test_forward_workflow.py) · [Noncommuting layers and rotation](../tests/test_stokes.py) |
| Narrow FP32 spectra look like steps | At OH 1667 MHz, adjacent FP32 frequencies differ by 128 Hz. A 14.4 μG field shifts each side by about 14.1 Hz. Keep SI units and compute detuning directly from velocity differences. The 65-channel analytic case checks finite-depth V and its velocity tangent and adjoint. | [Narrow channels and geometry](../tests/test_single_precision.py) · [Numerical design](../docs/numerical_design.md) |
| Similar peak I hides a splitting or opacity error | Hold both level densities fixed. Derive integrated opacity including stimulated emission and spontaneous emissivity independently from Einstein A. At every inclination the I area is constant and Q/U/V areas vanish. Check the first V moment and second Q/U moments too, since removing all splitting preserves the areas. | [Six-component analytic case](../tests/test_zeeman_normalization.py) · [Component checks across the weak-field switch](../tests/test_pattern_validation.py) |
| Weak contrast disappears against a bright background, or the absolute intensity vanishes behind a cold layer | Propagate absolute radiance and direct contrast independently. In a strongly split opaque Gaussian triplet, check the weak circular mode and its derivative against their own scales. Test overlapping lines and dispersion separately. | [Absolute radiance](../tests/test_native_radiance.py) · [Circular modes](../tests/test_zeeman.py) · [Complex patterns](../tests/test_pattern_transport.py) |
| An oblique map preserves total mass but distorts individual columns or edges | View a uniform cube along (1,0,1) and divide its projected width into thirds. Pixel integrals give mass fractions [2,5,2]/9. Cropping to the middle keeps 5/9 without renormalization. A central ray gives 6/9. At finite depth solve ordered transport on each subray before averaging Stokes. | [Areas, chords and pullbacks](../tests/test_oblique_columns.py) · [CATS example](results/oblique_forward_report.json) |

In the [CoreFinder run](results/corefinder-validation.md) at a fixed 49 channels, native offsets reduced the maximum V error from 19.4% of the FP64 peak to 3.58×10⁻⁶ of peak. At 385 channels the weak-field fit and the mass-weighted field still differ by a median absolute 0.64 μG. They measure different quantities.

## Differentiation and convergence

| Symptom | Acceptance check | Regression |
| --- | --- | --- |
| A masked unpolarized pixel still poisons gradients | Protect invalid inputs before hypot, atan2 and sqrt. At zero polarization the angle is undefined. Use the chosen zero subgradient for a zero norm. At zero field a dust model with fixed nonzero alignment lacks a unique direction, while Zeeman V has a testable weak-field slope. | [Masks and exact fits](../tests/test_dust_diagnostic_gradients.py) · [Derivative conventions](audit_derivatives.md) |
| A vacuum voxel never activates, or the response halves at zero net opacity | **Add** density to one empty cell. Multiplication leaves it empty. At zero net absorption use the absorbing-side derivative. A maximum can split the derivative at a tie. For a dark Λ system use cascades and collisions to select the limiting populations and reject a remaining ambiguity. | [Rate limits](../tests/test_rate_limits.py) · [Dark vacuum](../tests/test_dark_vacuum.py) |
| A plausible forward image has an invalid pullback | Check the original primal, tangent and transpose residuals separately. Starve the linear solver of iterations and verify invalid derivatives even with a converged primal. Failed forward solves must affect both diagnostics and spectra. | [Populations](../tests/test_population_integrity.py) · [Scattering](../tests/test_scattering_integrity.py) |
| An opaque cell loses equilibrium despite a small residual | At centre-to-face depth 36, the tested pure-scattering operator cannot resolve escape and must reject the result. In a separate absorbing dust bath, depths 24, 36 and 600 give the bath temperature and unit slope. Depth 800 must flag underflow. These limits apply to the individual fixtures. | [False convergence](../tests/test_thick_scattering.py) · [Opaque dust](../tests/test_dust_equilibrium_thick.py) |
| Implicit gradients fail far from the initial temperature | Evaluate thermal slopes for the response and preconditioner at the converged temperature. Check independent Planck slopes at 5–500 K. For three-dimensional non-local excitation check thermal balance throughout the box. Local escape probability cannot certify that solution. | [Thermal response](../tests/test_dust_diagnostic_gradients.py) · [Full volume](../tests/test_nonlocal_cartesian_workflow.py) |
| Excitation changes off a ray but the target V spectrum stays fixed | Check the world-to-camera reflection. Change one off-ray density and re-solve the whole cloud. Compare the finite response and its tangent with separate reference solves. For fixed local escape length both responses must vanish. | [Non-local OH and CLI rejection](../tests/test_oh_nonlocal.py) · [Scope](milestones.md#m22-oh) |
| Apparently converged CO maps change on refinement | Fix the aperture. Check mass, momentum and diagonal velocity moments, then compare three thermal spectra with the analytic solution. Independently test the full nonuniform cloud and refine W and its response separately. | [Offline regression](../tests/test_cats_co.py) · [Resolution study](milestones.md#m23-co) |

## Inputs, outputs and performance

| Risk | Development check and reproducer |
| --- | --- |
| Units, masks or array axes drift | The [synthetic CoreFinder snapshot](../tests/test_corefinder_input.py) uses the example TOML. Check periodic cropping, the intersection of the parent ROI and threshold mask, pc/Myr and solar mass conversions. The example requires a separate magnetic calibration of 14.4 μG per 5.044982 code units. Mask density only and keep signed fields. Use trusted pickle inputs only. |
| CLI and Python diverge | Expose continuous physics through a [PyTree](../tests/test_forward_parameters.py) and keep discrete geometry choices static. Check [source files](../tests/test_illumination_workflow.py), the [reserved illumination name, configuration round trip, NPZ axes and units](../tests/test_forward_workflow.py). [Failed calculations](../tests/test_aligned_workflow.py) must stop before writing apparently valid output. |
| Invalid input is silently accepted | Negative level indices may wrap and large ones may be dropped. Exercise both eager and JIT calls. [Scattering checks](../tests/test_scattering_inputs.py) also distinguish valid padding from bad geometry, negative coefficients, duplicate nodes and table extrapolation. |
| Batching corrupts the last few channels or their gradients | Choose [spectral windows](../tests/test_molecular.py) and [oblique images](../tests/test_oblique_spectra.py) that leave partial batches. Padding must have zero influence. The common input spectrum affects transport at every pixel but the shared boundary output contributes only once. |
| Memory spikes despite an unchanged image | With A directions, N³ cells and O(N) segments per ray, an explicit volume path table costs O(AN⁴). The full angular Stokes field adds 4AN³ scalars. The [Mueller tutorial test](../tests/test_mueller_workflow.py) blocks calls to explicit volume path builders in streamed and sweep modes. [Sparse and low-rank tests](../tests/test_scattering_integrity.py) check reactivation of zero-scattering cells and polarization. |
| An archive identifies the wrong source | The [CLI archive test](../tests/test_forward_workflow.py) reads pyproject.toml directly and checks the source fingerprint. Stale local egg-info can shadow a newer install. Check the import path and reinstall in a clean checkout. At [release](../docs/releasing.md), also check versioned links in the built README while keeping repository links relative. |

Hold physical inputs, precision, hardware, residual requirements and batch sizes fixed. Synchronize execution. Report compilation, warmed execution, reverse mode, estimated XLA temporary storage, process peak RSS and device peaks separately. Avoid universal CI thresholds based on CPU seconds. In the [archived 20³ CPU gradient case](extreme_mueller.md), changing from restricted to camera reduced temporary storage from 159.29 to 35.78 MB while execution increased from 7.20 to 9.99 seconds. This timing case has zero V. Use the binary-star comparison for nonzero V. The path test detects known allocation fallbacks and cannot measure peak device memory.

```sh
python -m benchmarks.mueller_cartesian --restricted --camera-only --oblique-sweep --report benchmarks/results/local/camera.json
python benchmarks/mueller_thick.py --strict --report benchmarks/results/local/thick.json
```

On a configured [CUDA system](../docs/cuda.md), run `bash benchmarks/cuda_followup.sh large`. The script tests local HEAD only. Verify the commit and FP32 matrix contraction precision. CPU results cannot establish GPU accuracy or speed.

## Reference codes and retained discrepancies

The values below apply to the linked revisions and fixtures. Preserve the raw same-input comparison and report matches after aligning constants, discretization or sign conventions separately. Keep abundance, column and tolerances fixed.

- **POLARIS 03280f5** gives twice the scalar integrated opacity in its split OH main-line camera at the same column. For CN 13, 16 and 17 the ratio is 2 along the field and 3 across it. See the [branch audit](polaris_normalization.md). The analytic six-component test covers this library's normalization and spectral moments only.
- **LOC 4fec8e7** has a [synthetic snapshot test](../tests/test_loc_snapshot.py) that rejects a step 24 periodic checkpoint for a step 25 camera and checks axis order and absolute number densities. The [historical 121-channel replays](results/loc_synchronized_camera_report.json) used cameras at steps 25 or 27. Stale populations explain at most 0.00924% of peak. With synchronized populations the continuous shifts differ by 1.39–1.59% of peak. Matching rounding, width lookup and truncation gives about 0.0022%. Keep rounding in the [comparison helper](loc_camera.py). [Channel refinement](results/loc_camera_refinement_report.json) is nonmonotonic.
- **Three-dimensional excitation** needs separate [per-cell collision and whole-box thermal checks](results/loc_reference_checks_report.json). The pinned LOC device reader has a byte-offset issue. Cross-check against the host solver on a vacuum-free fixture and exclude the nside 0 debug mode. The nside 16 maximum error of 1.96 mK still exceeds 1 mK here. Use the [independent dense reference](results/nonlocal_cartesian_report.json) for nonuniform 3D excitation. A camera replay alone cannot validate it.
- **RADMC-3D 669afb6** has a [fixed-temperature camera](results/dust_equilibrium_report.json) raw error of 3.66×10⁻⁴ against 10⁻⁵. Accounting for the adopted Planck constants and opacity lookup leaves at most 1.64×10⁻¹³ of the peak unexplained. Test temperature equilibrium and Monte Carlo seed scatter separately. The [Kratos-polrad literature cases](provenance.md) evaluate published equations locally.
- **Historical stress checks** can be reproduced by replacing `--strict` with `--strict-historical`. Two checks still fail. The finite one-sided vacuum probe has error 3.22×10⁻⁵ against 3×10⁻⁵ and needs a separate step refinement. The old FP64 reference for weak, opaque scattering differs from the [76-digit reference](scattering_decimal_audit.py) by 70.7%. Keep [the original failures and independent checks](scientific_review.md) together.

## Acceptance steps for the next fix

1. Reproduce the fault in a small physical scene. State units, signs, formula provenance and the observable error. Prefer public APIs and derive expectations independently of the function under test.
2. Restore the fault in an isolated copy or use the previous revision. Verify that the test fails for the expected reason and keep a passing control. After the fix, check the forward value and relevant tangent and adjoint. Give a dimensional absolute bound at zero and scale a nonzero weak response by its own magnitude.
3. Mark fast, discriminating cases with `@pytest.mark.smoke`. For large runs, retain inputs, versions, failures and raw reports, writing to `benchmarks/results/local/` first. Update both language indexes here and state what each check covers.
