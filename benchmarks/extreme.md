# Extreme branch benchmark scope

English · [简体中文](extreme.zh-CN.md)

[Oblique and axial scattering sweeps](extreme_sweeps.md)

New comparisons against `4d04013` cover [source iteration](#source-iteration) and [explicit path differentiation](extreme_paths.md).

Sections follow the order of development. For measurements relative to `d35a163`, see [scattering workspace](#scattering-workspace), [channel batching and multilevel excitation](#channel-batching-and-multilevel-excitation) and [resolved CN](extreme_resolved.md).

The comparison baseline is `v0.1.1`, commit `48d12ce`. Keep the physical inputs, precision, angular and spectral rules, solvers' tolerances and derivative probes fixed. Measure geometry preparation, compilation, synchronized warm execution, host peak RSS and GPU allocator memory separately. Use isolated processes for peak RSS. Count physical Python source lines in `jaxpolrt/` to measure runtime code size.

| CPU FP64 case | Result and scope |
| --- | --- |
| Materialized paths for a $24^3$ cloud and 24 ordinates | Host setup took 1.47 s with independent rays and 0.215 s with translated templates. Peak process RSS after geometry fell from 682 MB to 345 MB. Both methods delivered the same 191 MB path table and agreed with the independently traced scalar transfer to $2.22\times10^{-16}$ in intensity units. |
| Bounded geometry for an anisotropic $24^3$ cloud, 24 ordinates and blocks of 64 rays | The explicit path arrays took 250,822,656 bytes. The directional templates and one block took 101,952 bytes, about **2,460×** less. Peak process RSS during the geometry measurement fell from about 983 MB to 253 MB. Sampled valid indices matched exactly and the maximum length difference was $4.03\times10^{-15}$ of the largest cell width. The memory comparison covers geometry preparation and one live block. |
| Full finite-depth $2\times2\times3$ CO calculation, 16 ordinates and 81 channels | Against the independent SciPy reference, the peak-relative spectrum error was $4.82\times10^{-11}$, the largest JVP error $2.68\times10^{-9}$, and the projected VJP error $1.19\times10^{-9}$. Peak line depths were 6.06 and 14.80. Both the stored and streamed formulations passed the five existing scientific checks. |
| Complete aligned-grain solve on a $16^3$ cloud with the six-axis rule, one star and an oblique camera | Median warm CPU FP64 time fell from 5.76 s to 0.573 s, a **10.1×** speedup. All camera Stokes components agreed to within $9.25\times10^{-16}$ of their individual peaks. Estimated compiler temporaries were about 25.4 MB in both cases. Process peak RSS rose from 682 MB to 799 MB. |
| Complete finite-depth $10^3$ CO cloud, 8 oblique directions and 41 channels | Median warm time on one CPU core fell from 2.75 s to 1.37 s. Both versions converged in 32 iterations. Peak-relative spectra differ by $1.33\times10^{-15}$. Compiler temporaries fell from 1.67 MB to 1.43 MB and process peak RSS rose from 443 MB to 507 MB. The initial streamed run was slower. The revised scanner skips steps with only padding. |

```sh
mkdir -p benchmarks/results/local/extreme
python benchmarks/scattering_storage.py --side 24 --block 2048 --reference-geometry \
  --report benchmarks/results/local/extreme/host_reference.json
python benchmarks/scattering_storage.py --side 24 --block 2048 \
  --report benchmarks/results/local/extreme/host_extreme.json
python -m benchmarks.nonlocal_cartesian --streamed --co-catalog /path/to/molecule_co.inp \
  --report benchmarks/results/local/extreme/nonlocal.json
python -m benchmarks.aligned_cloud_scaling --size 16 --cartesian-axes \
  --report benchmarks/results/local/extreme/aligned.json
```

For the aligned benchmark, run the same driver with the `v0.1.1` package from a separate checkout. Use `--gradient` to measure the value and derivative workload. The CO benchmark uses the [pinned catalog](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp). [CUDA validation](../docs/cuda.md)

[Archived measurements](results/extreme_initial_report.json)

## Bounded scattering paths and spectral tiles

All measurements below use JAX 0.12.1 on CPU in FP64 at fixed physical inputs and solver tolerances. The scattering comparisons use the same angular rule and an oblique output camera. Compiler temporaries, process peak RSS and GPU allocator peak are separate quantities.

| Workload | Median warm time | Estimated compiler temporaries | Peak process RSS |
| --- | --- | --- | --- |
| Rayleigh $12^3$, six signed axes, value and gradient | 41.94 to 18.07 ms | 29.87 to 5.79 MB | 542 to 624 MB |
| Mueller $12^3$, six signed axes, value and gradient | 85.42 to 45.30 ms | 32.80 to 21.15 MB | 594 to 691 MB |
| Mueller $12^3$, streamed, restart 24 to 8, value and gradient | 94.25 to 31.33 ms in this timed pair | 21.15 to 10.52 MB | See the per-phase archive |
| CO non-LTE $12^3$, 8 angles and 181 channels, volume and camera | 11.38 to 10.92 s | 6.64 to 2.45 MB | 529 to 549 MB |
| Scalar stellar transport $20\times18\times16$, three sources, value and gradient | 5.60 to 19.47 ms | 8.71 to 0.407 MB | 276 to 290 MB |

In the axial scattering pairs the maximum Stokes difference relative to peak I was below $2.8\times10^{-16}$ and the projected gradient comparison passed. The CO tiled spectrum agrees with the untiled spectrum within $1.3\times10^{-15}$ at fixed sampling. The separate finite-depth CO case also passes independent spectrum, JVP and VJP gates. Small oblique scattered examples and small stellar grids are faster with a reusable explicit table. The configured workflow chooses explicit storage for small FP64 oblique/stellar path budgets and allows either mode to be selected. [Memory controls](../docs/forward.md#illumination-memory-controls)

```sh
python benchmarks/solver_resources.py --fixture rayleigh-cartesian --geometry compare \
  --operation both --size 12 --cartesian-axes --report benchmarks/results/local/volume-rayleigh.json
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --operation gradient --size 12 --cartesian-axes --krylov-restart 8 \
  --report benchmarks/results/local/volume-mueller-restart8.json
```

Use `--platform cuda` on an NVIDIA host for the same comparison and to read the allocator peak. Eight CUDA-target exports for the Rayleigh and Mueller axes and oblique branches, forward and value with reverse gradient, were checked on the CPU host. [Resource archive](results/extreme_volume_report.json) · [CUDA runtime validation](../docs/cuda.md)

## Short-recurrence scattering, stellar moments and axial CO

Measurements use JAX 0.12.1 in FP64 on one AMD EPYC 9V74 CPU core per pair. The scattering cloud has six signed transport ordinates, a 10×10 oblique camera and a peak camera optical depth of 2.83. Resource data compare the same workload, with geometry, physical inputs, precision and solver tolerances held fixed.

| Workload | Median warm time | Estimated compiler temporaries | Peak process RSS |
| --- | --- | --- | --- |
| Mueller $16^3$, value and gradient, GMRES restart 24 to BiCGSTAB | 246.50 to 50.25 ms | 50.14 to 13.17 MB | 730 to 637 MB |
| Mueller $16^3$, value and gradient, GMRES restart 8 to BiCGSTAB | 82.06 to 50.25 ms | 24.97 to 13.17 MB | 719 to 637 MB |
| Rayleigh $16^3$, value and gradient, GMRES restart 24 to BiCGSTAB | 43.90 to 28.37 ms | 13.98 to 4.73 MB | 661 to 609 MB |
| Direct Rayleigh moments and their extinction gradient, $20\times18\times16$, 24 stars | 180.74 to 161.10 ms | 21.11 to 0.88 MB | 325 to 310 MB |
| CO $10^3$, six signed axes and 181 channels, full volume and camera | 3.54 to 1.18 s | 1.43 to 1.45 MB | 508 to 534 MB |
| CO $4^3$, same angles and channels, value and gradient for six physical parameters | 1.199 to 0.308 s | 2.37 to 0.39 MB | 988 to 960 MB |

The largest scattering Stokes difference was $1.73\times10^{-11}$ relative to peak I, and the largest projected gradient difference was $3.45\times10^{-12}$. GMRES remains the default. Stellar accumulation also agrees with an independent voxel-intersection and coherency reference through the camera, JVP and VJP within $4.7\times10^{-16}$. The $10^3$ CO calculation converged in 34 iterations in both versions at peak line depths of 6.65 and 17.64. In a separate $2\times2\times3$ CO case, the largest independent SciPy spectrum, JVP and VJP differences were $3.58\times10^{-11}$, $2.66\times10^{-9}$ and $1.64\times10^{-9}$, respectively.

The oblique reverse recurrence was evaluated and discarded. Its exact primal improved CPU throughput, while the adjoint slowed down and increased peak RSS in both scattering cases. The archive records both quantities. CUDA-target exports cover the new Cartesian short recurrence and axial CO models. Device execution and VRAM measurements are pending an NVIDIA run. [Resource archive](results/extreme_throughput_report.json)

```sh
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --operation gradient --size 16 --cartesian-axes --linear-solver bicgstab \
  --report benchmarks/results/local/mueller-bicgstab.json
python -m benchmarks.nonlocal_cartesian --streamed --cartesian-axes \
  --co-catalog /path/to/molecule_co.inp --report benchmarks/results/local/co-signed-axes.json
```

For the GMRES comparison, repeat the first command with `--linear-solver gmres` and `--krylov-restart 24` or `8`. The second command runs the independent $2\times2\times3$ validation. The archive describes the timed CO setups.

## Shared camera transport

The coupled Zeeman and dust camera shares the matrix-squaring schedule across each channel and ray block. The reverse pass recomputes each layer's matrix response. Scalar CO cameras evolve absolute intensity and direct contrast with shared Gaussian optical depths. They retain independent state variables for the two products, including transmission and its contrast for a polarized boundary.

| CPU FP64 workload | Median warm time | Estimated compiler temporaries |
| --- | --- | --- |
| CATS coupled Zeeman and dust, 33 channels, value and gradient | 6.28 to 2.01 s | 27.10 to 5.29 MB |
| CO 24³ oblique, two 181-channel windows, polarized boundary, value and voxel gradient | 5.84 to 1.55 s | 88.95 to 34.99 MB |
| CO 32³ axial, two 181-channel windows, blackbody boundary, value and voxel gradient | 2.17 to 1.31 s | 162.71 to 76.52 MB |

The coupled camera's absolute and contrast Stokes arrays matched bit for bit. The largest scalar CO Stokes and voxel gradient differences were 4.67e-16 and 5.82e-15 relative to their respective peaks. Against independent ordered transfer, the coupled CATS case at peak optical depth 7.43 passed all six checks, including its weak contrast and directional derivative. The scalar closed-form comparison covers prescribed inversion, an additive perturbation in a vacuum cell, and polarized incidence. At optical depth 40 the scalar LTE absorptance retains a very small direct contrast tangent and adjoint, each agreeing with an 80-digit reference to about 7e-15 relative error. Both new paths passed CUDA-target exports for forward and reverse calculations. Execution and allocator results on NVIDIA are pending. [Resource archive](results/extreme_camera_report.json) · [GPU run instructions](cuda_handoff.md)

The existing BiCGSTAB option also halved the estimated temporary buffer for a streamed 14³ Mueller cloud with 32 oblique ordinates. Several alternative Mueller adjoint implementations showed inconsistent speed or memory gains across grid sizes. [Resource archive](results/extreme_camera_report.json)

## Weak-field CN camera

Anomalous Zeeman transfer uses the existing weak-field expansion when the squared ratio of magnetic splitting to Doppler width is below `1e-5`. When every cell and line in a transfer block meets that criterion, a JAX conditional skips the explicitly shifted Voigt components. Mixed blocks use the existing per-sample selection. The shortcut applies when JAX preserves the scalar conditional. Vectorizing over independent predicates with `jax.vmap` can evaluate both branches.

The CPU FP64 measurements use 16 CATS rays, 16 cells per ray and 258 channels across two overlapping CN transitions. The dense CN fixture multiplies the base CATS density by 100 and magnetic field by 10 to preserve the Alfvén speed. An additional `--cats-field-scale 0.1` restores the base field and makes the block entirely weak. With the dense scene’s default field, 80.1% of cell–line pairs meet the criterion. The density, velocity and frequency grid are held fixed across the two cases.

| CPU workload | Median warm execution | Compiler temporaries | Process peak RSS |
| --- | --- | --- | --- |
| All weak, forward | 0.351 to 0.096 s | 220.36 to 220.36 MB | 595 to 442 MB |
| All weak, value and gradient | 0.575 to 0.200 s | 283.57 to 279.30 MB | 843 to 750 MB |
| Mixed, forward | 0.341 to 0.345 s | 220.36 to 220.36 MB | 607 to 612 MB |
| Mixed, value and gradient | 0.513 to 0.560 s | 283.57 to 279.30 MB | 887 to 905 MB |

The reverse-order mixed gradient repeat was 0.473 to 0.452 s, with peak RSS rising from 883 to 898 MB. Peak RSS includes JAX and compilation. Both field scales produced identical Stokes arrays before and after the change, with gradients agreeing to floating-point roundoff. At peak optical depth 6.34, independent SciPy transfer agreed for all four Stokes components within `1.60e-10` of their respective reference contrast peaks. All eight CN checks passed at each field scale, including a separate zero-field derivative case. [Resource and validation archive](results/extreme_cn_report.json)

```sh
python benchmarks/anomalous_cn.py --gas /path/to/cn.dat --zeeman /path/to/cn_zeeman.dat \
  --cats-field-scale 0.1 --output-dir benchmarks/results/local/cn-all-weak --no-plot
```

Use `--cats-field-scale 1.0` and a separate output directory to validate the mixed field. For the resource comparison, compile the structured camera and the gradient of `1e16 * mean(I - 0.8*Q + 0.6*U - 0.4*V)` in fresh CPU processes at the baseline and optimized revisions, returning the full spectrum in both modes. The archive records the exact input hashes, compile times, warm samples and screened alternatives. A rematerialized component scan cut the mixed gradient temporary estimate from 283.57 to 149.19 MB in screening and increased its execution time from 0.461 to 0.798 s. [Resource and validation archive](results/extreme_cn_report.json)

## Voigt memory and derivative audit

Compared with `ba79138`, the core and wing polynomials now use four shorter Horner chains. The approximation orders and switching criteria are the same. For this workload we chose the lower temporary storage and faster mixed-field gradient despite the slower forward-only calls. [Polynomial and derivative formulas](../docs/references/README.md#line-profiles-and-their-derivatives) · [CN physics and catalog](../docs/references/zeeman.md)

The table gives two runs in opposite revision order, each with seven synchronized warm calls in a fresh process. Each pair shows the baseline followed by the optimized result. Process peak RSS includes the Python runtime and compilation. The compiler's temporary buffer estimates fell from 220.36 to 30.13 MB for forward calls and from 279.30 to 160.94 MB for value and gradient. All measurements use CPU FP64 and JAX 0.12.1. [Raw samples, compilation times and validation](results/extreme_voigt_report.json)

| CN workload | First run (ms) | Reverse-order repeat (ms) | Peak RSS, first / repeat (MB) |
| --- | ---: | ---: | --- |
| All weak, forward | 108.1 → 127.5 | 95.8 → 136.5 | 441 → 408 / 444 → 408 |
| All weak, value and gradient | 210.5 → 212.5 | 198.3 → 211.5 | 768 → 776 / 769 → 763 |
| Mixed, forward | 342.5 → 362.2 | 339.9 → 378.6 | 616 → 410 / 615 → 410 |
| Mixed, value and gradient | 448.1 → 358.9 | 455.5 → 345.3 | 909 → 793 / 913 → 793 |

Use the same driver with each revision's `jaxpolrt` package. The resource objective returns the full spectrum and a signed linear combination of Stokes components. The independent check uses a frequency-weighted quadratic and compares its directional derivative against two perturbed SciPy integrations. Both use the same eight physical parameters.

```sh
python benchmarks/solver_resources.py --fixture cn-cats --operation both --repeats 7 \
  --cn-gas /path/to/cn.dat --cn-zeeman /path/to/cn_zeeman.dat \
  --cats-field-scale 1 --report benchmarks/results/local/cn-mixed-resources.json
python benchmarks/anomalous_cn.py --gas /path/to/cn.dat --zeeman /path/to/cn_zeeman.dat \
  --cats-field-scale 1 --no-plot --output-dir benchmarks/results/local/cn-mixed
```

Use separate output paths for field factors `0.1` (all weak) and `0` (zero field). With the dense fixture's density fixed at 100 times the base value, the three fields are 10, 1 and 0 times the base CATS field. Each case passed all nine checks at peak optical depth 6.34. The largest CATS directional derivative error was approximately 1.06e-9 relative, and the zero-field Stokes V spectrum was exactly zero in both integrations. The strict stress suite also checks the profile derivatives at 171 complex arguments against a circle integral. [Stress driver](scientific_stress.py) · [Validation record](results/extreme_voigt_report.json)

## Grouped CN profiles

The next two comparisons use commit `1461e7a` as the baseline. Each operation runs in a fresh process on one AMD EPYC 9V74 CPU core with JAX 0.12.1 and FP64. The tables show the final repeat under lighter load. The archives retain all runs, including the earlier measurements affected by a shared CPU quota. Times are synchronized warm medians. Compiler temporaries are estimates. Peak process RSS includes the compiler and runtime. Device memory and accelerator throughput remain unmeasured.

The [camera](../jaxpolrt/anomalous.py) groups cell/line pairs by the existing weak-field switch. A homogeneous block evaluates just its selected formula. Reverse mode replays the block. The [Voigt recurrence and analytic tangent](../docs/references/README.md#line-profiles-and-their-derivatives) keep the same order and switching thresholds. This run uses the same dense 16-ray CATS scene as the earlier CN measurements. The field factors in the table refer to the original crop. The final row in each group uses an artificial field to force every sample onto the explicit component path.

| CN workload, seven warm executions | Time (ms) | Compiler temporaries (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: |
| Base field, forward | 127.0 → 73.8 | 30.13 → 17.45 | 409 → 443 |
| 10× field, forward | 417.3 → 125.0 | 30.13 → 17.45 | 409 → 428 |
| 1,000× field, forward | 385.7 → 254.0 | 30.13 → 17.45 | 411 → 428 |
| Base field, value and gradient | 273.1 → 210.6 | 160.94 → 57.57 | 755 → 757 |
| 10× field, value and gradient | 430.8 → 231.1 | 160.94 → 57.57 | 794 → 761 |
| 1,000× field, value and gradient | 395.6 → 422.8 | 160.94 → 57.57 | 782 → 744 |

All three forward timings improved in each of three rounds. Forward peak RSS increased. For the fully resolved gradient, the final repeat took 6.9% longer and the earlier two rounds favored the new version. Its speed benefit is inconclusive. [Timings, compiler memory, individual checks and input hashes](results/extreme_cn_blocks_report.json)

Run the two CN commands above with `--cats-field-scale` set to `0.1`, `1` and `100`, using separate output paths. For the zero-field check also run `anomalous_cn.py` with scale `0`. Peak depths were 6.30–6.34. All nine checks passed in each case. The largest IQUV error relative to the corresponding contrast peak was below `1.65e-10`. The eight-control directional derivative differed from independent integration by at most `1.07e-9` through 10× and `1.99e-7` at 1,000×. Both zero-field V spectra vanished exactly. The [analytic eigenmode test](../tests/test_pattern_transport.py) checks the derivative of a separate Stokes objective with respect to each longitudinal field in 33 cells.

## Streamed CO transport

The [non-local solver](../docs/nonlocal_cartesian.md) batches targets with similar upstream distances, evaluates the transmission and its chord average together and recomputes local attenuation during the reverse sweep. All paths, line samples and convergence gates are retained. The benchmark extends the [small CO cloud](nonlocal_cartesian.py) to cubic index grids with the same physical extent. The field recipe samples both endpoints along each coordinate. Use the [pinned CO catalog from RADMC-3D](provenance.md). Both workloads use eight oblique directions, three levels and two transitions.

| CO workload | Time (ms) | Compiler temporaries (MB) | Peak RSS (MB) |
| --- | ---: | ---: | ---: |
| 10³, 41 channels, forward, five repeats | 1379 → 787 | 1.062 → 1.098 | 493 → 529 |
| 4³, 81 channels, value and gradient, three repeats | 733 → 383 | 0.983 → 0.470 | 957 → 1005 |

Both revisions converged in 32 and 21 iterations respectively. In two rounds, forward speedups were 1.69–1.75× and gradient speedups 1.63–1.91×. Sorting added 3.4% to the estimated forward workspace. The smaller gradient workspace did not reduce peak process RSS. [Raw comparisons and Decimal attenuation audit](results/extreme_co_transport_report.json)

```sh
co=/path/to/molecule_co.inp
out=benchmarks/results/local/extreme
mkdir -p "$out"
python -m benchmarks.nonlocal_cartesian_scaling --co-catalog "$co" --size 10 \
  --channels 41 --ray-batch-size 32 --repeats 5 --report "$out/co10.json" --arrays "$out/co10.npz"
python -m benchmarks.nonlocal_cartesian_scaling --co-catalog "$co" --size 4 --gradient \
  --channels 81 --ray-batch-size 17 --repeats 3 --report "$out/co4.json" --arrays "$out/co4.npz"
python -m benchmarks.nonlocal_cartesian --co-catalog "$co" --streamed --report "$out/oblique.json"
python -m benchmarks.nonlocal_cartesian --co-catalog "$co" --streamed --cartesian-axes --report "$out/axis.json"
python -m benchmarks.nonlocal_cartesian --co-catalog "$co" --report "$out/explicit.json"
```

For a paired comparison keep the benchmark scripts fixed and swap the imported `jaxpolrt` package in a separate process. The optional NPZ contains populations, occupations, spectra and any requested gradient. The scaling camera uses the computed populations. The last three commands independently solve the excitation with SciPy on a 2×2×3 cloud. Peak-relative spectrum, tangent and projected adjoint differences were below `4.82e-11`, `2.68e-9` and `1.63e-9`. The six-axis calculation checks the axial algorithm at that quadrature. Physical applications still need angular refinement.

An early axial implementation returned mean transmission in place of mean occupation. The corrected implementation passes all three independent checks above. The [whole-box thermal regression](../tests/test_nonlocal_cartesian_workflow.py) also verifies Boltzmann populations, Planck occupation and both temperature derivatives in every cell using axial and oblique directions.

## Scattering workspace

The baseline is `d35a163`. The solver keeps one row per GMRES basis vector, uses two orthogonalization passes and checks the physical residual at each restart. The scattering equations, sampling, restart length and FP64 tolerance of $10^{-10}$ stayed fixed within each pair. [Method and references](../docs/scattering_scalability.md#choosing-the-scattering-workspace) · [Measurements and independent checks](results/extreme_krylov_report.json)

| Streamed volume and oblique camera | Median warm time | XLA temporary estimate | Peak process RSS |
| --- | --- | --- | --- |
| Mueller $14^3$, 32 oblique directions, forward | 1.986 → 1.488 s | 169.02 → 95.97 MB | 724 → 602 MB |
| Same case, value and gradient | 4.548 → 3.537 s | 175.31 → 102.25 MB | 835 → 725 MB |
| Mueller $16^3$, six signed axes, value and gradient | 319 → 135 ms | 50.14 → 29.69 MB | 738 → 694 MB |
| Rayleigh $10^3$, eight oblique directions, restart 4, value and gradient | 371 → 335 ms | 1.97 → 1.62 MB | 595 → 575 MB |

Each pair ran in separate processes with JAX 0.12.1 on one shared AMD EPYC 9V74 CPU core. Timings include host contention. The archive separates compilation, execution and memory. These CPU measurements give no device allocator peak. Maximum changes were $1.48\times10^{-11}$ of peak I for the camera and $1.04\times10^{-11}$ of the peak gradient. V vanishes for the timing fixture. The independent [Mueller calculation](mueller_cartesian.py) generates nonzero V and checks all four components and derivatives. The [aligned dipole calculation](aligned_cartesian.py) and [76-digit scattering audit](scattering_decimal_audit.py) also passed. At optical depth $10^5$ and albedo $1-10^{-10}$ the relative tangent error was $2.94\times10^{-6}$.

```sh
out=benchmarks/results/local
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --size 14 --polar 4 --azimuth 8 --operation both --repeats 5 --report "$out/mueller-32.json"
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --size 16 --cartesian-axes --operation both --repeats 8 --report "$out/mueller-6.json"
python benchmarks/solver_resources.py --fixture rayleigh-cartesian --geometry streamed \
  --size 10 --polar 2 --azimuth 4 --krylov-restart 4 --operation gradient --repeats 6 \
  --report "$out/rayleigh-8.json"
```

## Channel batching and multilevel excitation

The [camera measurements](results/extreme_channel_report.json) compare two 181-channel CO windows in an $8^3$ cloud against `d35a163`. Sharing compiled code across windows and balancing the last channel block reduced gradient compilation time from 3.82 to 1.71 s for an axial camera and 3.52 to 2.40 s for an oblique camera. Warm times rose from 12.71 to 13.41 ms and 61.52 to 62.49 ms respectively. The oblique temporary estimate rose from 11.57 to 11.90 MB. In the coupled CATS case, gradient compilation varied and the paired median increased from 6.46 to 7.59 s. [Channel batching](../docs/numerical_design.md#channel-batching-in-a-line-camera)

The [CO excitation runs](results/extreme_multiline_report.json) use the same baseline. With the [local rate preconditioner](../docs/nonlocal_cartesian.md#local-rate-blocks-in-the-implicit-solve), the $4^3$ value and gradient took 0.543 → 0.203 s for three levels and 1.368 → 0.263 s for six. Six-level compiler temporaries rose from 0.941 to 0.947 MB. Fractions, occupations and spectra matched bit for bit. At the default linear tolerance of $2\times10^{-10}$, both gradient differences exceeded the previous transport-only limit of $10^{-11}$ of the baseline peak. The three- and six-level errors were $2.41\times10^{-11}$ and $3.57\times10^{-10}$. Tightening both solvers to $10^{-12}$ reduced them to $7.51\times10^{-14}$ and $1.77\times10^{-12}$. The six-level weakest component differed by $1.50\times10^{-8}$ of its own magnitude at default tolerance and $7.37\times10^{-11}$ after refinement.

The timing driver checks the camera at shared populations. A separate $2\times2\times3$ cloud uses independent SciPy excitation and transport. Its five line depths range from 0.27 to 12.63. All three- and six-level checks passed, with maximum individual six-level spectrum and JVP errors of $7.58\times10^{-11}$ and $3.44\times10^{-9}$. The comparisons fix spatial and angular sampling.

```sh
co=/path/to/molecule_co.inp
out=benchmarks/results/local
python benchmarks/solver_resources.py --fixture scalar-camera --size 8 --channel-batch-size 8 \
  --operation both --co-catalog "$co" --scalar-polarized-oblique --report "$out/camera.json"
python -m benchmarks.nonlocal_cartesian --co-catalog "$co" --streamed --levels 6 \
  --report "$out/co-six-independent.json"
python -m benchmarks.nonlocal_cartesian_scaling --co-catalog "$co" --size 4 --gradient \
  --levels 6 --channels 41 --ray-batch-size 32 --repeats 7 \
  --report "$out/co-six.json" --arrays "$out/co-six.npz"
```

Use the [pinned CO data](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp). Run the current drivers against each package revision in a fresh process, keeping output paths separate. For refinement append `--linear-tolerance 1e-12` to the scaling command. For the three-level scaling run use `--levels 3 --channels 81 --ray-batch-size 17`.

## Source iteration

[Paired FP64 measurements and independent checks](results/extreme_source_iteration_report.json) · [Solver and residuals](../docs/scattering_scalability.md#source-iteration)

Each pair uses the same nonuniform cloud, streamed geometry, 10×10 camera, JAX 0.12.1 and $10^{-10}$ residual tolerance. The baseline is GMRES at `4d04013`. The second run opts into source iteration. Each process used one pinned core on a shared AMD EPYC 9V74. The table gives warm medians. The archive separates compilation and individual synchronized executions. RSS includes compilation. XLA temporary estimates describe the CPU executable.

| Mueller grid and angular rule | Operation | Warm time (ms) | XLA temporaries (MB) | Peak RSS (MB) |
| --- | --- | --- | --- | --- |
| 16³, 6 axes | Forward | 47.5 → 25.6 | 26.98 → 4.19 | 486 → 462 |
| 16³, 6 axes | Value and gradient | 114.3 → 57.0 | 29.69 → 7.55 | 664 → 596 |
| 14³, 32 oblique | Forward | 2128 → 3710 | 95.97 → 14.56 | 595 → 482 |
| 14³, 32 oblique | Value and gradient | 4867 → 9629 | 102.25 → 23.36 | 685 → 550 |

The default GMRES and BiCGSTAB on the revised six-axis case took 100.1 and 57.7 ms with gradients, using 29.58 and 13.81 MB of estimated temporaries. Source iteration saved workspace on both grids and took nearly twice as long on the oblique case. It remains opt-in. A single $4AN$ FP64 vector on the 32-angle grid occupies 2.81 MB. A restart basis of length 24 alone costs 67.44 MB.

All eight camera comparisons, including four with gradients, passed the existing thresholds. The largest component discrepancy relative to its own nonzero peak was $1.42\times10^{-9}$. The largest gradient difference relative to its peak was $5.58\times10^{-11}$ or less. The timing table generates zero V. A separate dense reference with nonzero V passed all five checks for both solvers, including the implicit tangent and projected adjoint.

For six axes substitute `--cartesian-axes --size 16 --repeats 5` for the angular, size and repeat options. For the baseline use `--linear-solver gmres` at `4d04013` with a different output path.

```sh
python benchmarks/solver_resources.py --fixture mueller-cartesian --geometry streamed \
  --size 14 --polar 4 --azimuth 8 --repeats 3 --operation both --ray-batch-size 64 \
  --linear-solver source_iteration --report /tmp/mueller-source.json
python -m benchmarks.mueller_cartesian --linear-solver source_iteration --report /tmp/mueller-dense.json
```
