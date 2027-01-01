# JAXPolRT milestones

English · [简体中文](milestones.zh-CN.md)

The independent scientific review qualifies the historical acceptance records below and records current failed stress cases. In particular, the convention-matched POLARIS comparisons do not establish physical equal-column Zeeman normalization. [Scientific review](scientific_review.md) · [POLARIS normalization](polaris_normalization.md)

The prototype provides CATS examples for finite-depth continuum IQU, finite-depth Zeeman IQUV and a controlled gradient-based fit. The continuum comparison uses official RADMC-3D. The fit uses independently generated continuum and weak Zeeman mock data. [CATS Cho-ENO](https://www.mhdturbulence.com/cho) · [RADMC-3D revision](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

| Milestone | Acceptance check | Status |
| --- | --- | --- |
| M0 · Full-Stokes transport | Exact homogeneous and dichroic slabs, noncommuting layer order, basis rotations, JAX derivative checks. | Complete on JAX 0.12.1. |
| M1 · CATS ingest and thin physics | Hash the original FITS, reproduce the 16³ crop, compare dust with RADMC-3D and weak Zeeman with finite splitting. | Complete. See the [shared example dataset](../examples/data/README.md) and [extraction script](fetch_cats.py). |
| M2 · Finite-depth continuum example | For prescribed cell temperatures and grain alignment, compare every 450 and 850 µm IQU pixel with RADMC-3D. Require a peak-normalized error below 0.03% and a 450 µm maximum optical depth between 0.7 and 1.3. | Complete. Maximum optical depths were 0.996 and 0.338. The largest IQU difference was 0.0187%. |
| M3 · Controlled joint inversion | Fit independent dust and line mock data to recover density and field scales within 0.5% and sky-plane rotation within 0.2°. Require the local residual Jacobian to gain rank from 2 to 3 when adding Zeeman IV. | Complete. All three parameters passed tolerance. The directional Jacobian error against central differences was $4.21\times10^{-11}$. |
| M4 · Literature transport cases | Reproduce the Kratos-polrad dichroic slab through $\tau=30$, the full IQUV exact modes in Appendix A, and the weak-coupling twisted slab. | Complete. The slab polarization error was $4.29\times10^{-13}$, and the twisted slab agreed with the first-order approximation to $7.16\times10^{-5}$ at the chosen coupling. |
| M5 · Prescribed Rayleigh source | Recover the inclination trend of Kratos-polrad Eq. (13) within 0.01 in polarization fraction. Check a uniform slab with total extinction and prescribed scattering and thermal sources. | Complete. Maximum $Q/I$ difference was $8.33\times10^{-17}$. The slab agreed to $3.33\times10^{-16}$ in the chosen intensity units. |
| M6 · Finite-depth Zeeman | Check CATS IQUV at peak scalar optical depths 0.001, 1 and 5 against independent integration. Confirm a cold foreground dip and transport gradients. Compare a matched longitudinal LTE slab with POLARIS. | Complete. The CATS ray error is below $1.75\times10^{-12}$ and the raw POLARIS Stokes V difference is $1.17\times10^{-5}$, peak normalized. |
| Runtime · Analytic LTE transport | Run the complete CATS continuum and Zeeman workloads. Check forward observables and reverse gradients against the dense matrix solver, and report compilation and warm latency separately. | Complete. On CPU the public LTE paths accelerated forward calls by 87–93× and reverse calls by 50–70×. |
| M7a · Self-consistent polarized scattering | Solve thermal emission and multiple Rayleigh scattering in a layered slab. Compare the emergent angular spectra and the physical directional derivative with an independent analytic discrete-ordinate solution. | Complete. Peak-normalized errors are $3.91\times10^{-5}$ in I and $1.92\times10^{-4}$ in Q at 128 cells with eight ordinates. The separate vacuum slab was cross-checked with RADMC-3D. |
| M7b · Scattered plus thermal images | Solve the three-dimensional angular field and compare a finite Gaussian dust cylinder at matched opacity, grid and boundaries with RADMC-3D. Verify the plane-parallel limit and gradients independently. | Complete for the finite vacuum cylinder. The peak-normalized I difference is 0.465%, and the bright-pixel Q/I and U/I differences are below 0.13 percentage points. |
| M8 · Beam and spectral channel response | Compare the full convolved IQUV cube with an independent CATS reference and a resolved Gaussian with exact spatial convolution and finite-channel integration. | Complete. The largest peak-normalized CATS difference is $2.49\times10^{-12}$. |
| M9 · Interferometric Stokes visibilities | Compare receiver-averaged complex IQUV and zero-spacing flux for CATS, and check the noncoplanar phase and bandwidth smearing on two analytic point sources. | Complete. The complex differences are $1.14\times10^{-12}$ for CATS and $2.71\times10^{-14}$ for the analytic sources, peak normalized. |
| M10 · Catalog-driven molecular Zeeman transfer | Use actual OH 1665 and 1667 MHz data. Match absolute CATS emission and absorption IQUV, doublet ratio and directional derivatives against an independent calculation at finite depth. Record the assumptions of the matched POLARIS comparison. | Complete within prescribed LTE excitation. |
| M11 · Molecular excitation | Accept externally supplied level populations and validate a finite-depth molecular line against a multi-level non-LTE reference with matched collisions and radiation. Measure where LTE biases a molecular-cloud line observable. | Complete for scalar transfer with local escape-probability excitation. |
| M12 · Molecular cloud grids and viewing geometry | Render at least three views of a reproducible $64^3$ CATS crop with the same physical coefficients. Measure resolution convergence, peak memory and synchronized forward and gradient times. | Complete for axis-aligned CO, dust and OH cameras. |
| M13 · Overlapping and dispersive molecular Zeeman components | Use a real molecular tracer with unequal sublevel shifts or blended components. Test full-Stokes propagation for oblique fields with a matched external or independently integrated model. | Complete for the LTE CN blend and sampled CATS rays. |

All 16 release acceptance rows, including the runtime check, have passed through M13. The CATS examples use prescribed temperatures and chosen conversions from scale-free MHD units. [Original science scope](#evidence-still-needed-for-the-original-science-objective)

The analytic LTE transport and the scattering implicit differentiation solve two distinct memory problems. Analytic LTE retains the original ordered transport at the same optical depth and reduces the compiler estimate for the original Zeeman reverse pass from 4.78 GB to 0.338 GB. Implicit differentiation through the scattering solve avoids storing Krylov iterations. The Cartesian Rayleigh scattering camera constructs 147 MB of static ray paths for the $12\times18\times12$ reference cylinder at 128 angles. That geometry storage remains a scaling limit for this solver on molecular cloud volumes. [LTE performance report](results/transport_performance_report.json) · [Cartesian scattering report](results/gaussian_cylinder_report.json)

## Numerical design

See the library's precision, stable formulation and derivative validation practices. [Numerical design](../docs/numerical_design.md)

## Thin CATS dust and Zeeman reference

The M1 fixture sets a 2 pc full box, a reference H₂ number density of 1,000 cm⁻³ and a 10 K gas temperature. The dust model prescribes 18 K and renders at 850 µm. The line uses an illustrative 550 Hz Gaussian width. These scales are inputs for a scale-free MHD simulation. [Fixture and citations](../examples/data/README.md) · [SI conversion](../examples/cats_data.py)

```sh
python benchmarks/cats.py --radmc3d /path/to/radmc3d \
  --workdir benchmarks/results/local/cats-thin
```

The maximum dust optical depth was $2.70\times10^{-4}$. The peak-normalized finite-depth I, Q and U discrepancies against the pinned RADMC-3D camera were $1.45\times10^{-4}$, $1.45\times10^{-4}$ and $1.42\times10^{-4}$. Normalizing by each solver's own Planck function gave a largest difference of $1.23\times10^{-5}$. The matched RADMC-3D input uses the same grain-alignment law, an explicit angle grid and a scattering opacity $10^{-15}$ times the absorption opacity for the aligned camera mode.

The independent NumPy finite-split reference gave weak-field peak-normalized I and V differences of $1.61\times10^{-4}$ and $2.19\times10^{-4}$ at a maximum shift of 0.0344 line widths. The field-scale derivative agreed with central differences to $1.56\times10^{-12}$ in normalized units. The optional fixture reconstruction verifies the seven source FITS checksums and needs about 405 MiB of cache. [Fixture reconstruction](fetch_cats.py)

## CATS example configuration

The benchmark uses the same $16^3$ density, velocity and magnetic-field arrays as M1. The opacity is deliberately scaled to bring the 450 µm band near unit optical depth. Dust temperature varies from 13.7 to 25.9 K, with the hotter layers on the far side. Grain alignment varies with density. Each image pixel traces one column along $+z$. The weak-field line uses an illustrative Gaussian profile, and its largest split is 0.0275 line widths.

The mock data are the RADMC-3D IQU images and independent, finite-split NumPy IV spectra. The fitted parameters are a global density multiplier, a rotation of the prescribed field in the sky plane, and a global field-strength multiplier. Residuals use each band's or line component's peak magnitude and are weighted by the sample counts of the dust and line blocks. The inference fixes the temperature, alignment, velocity and field geometry apart from these three transformations. It uses noiseless observables and known opacities. The rank result is local to this setup.

The basic optically thin formula overestimates the 450 µm intensity by up to 72.5% of the reference peak. Reversing the layers changes the 450 µm intensity by 18.1%. These comparisons verify that the example exercises radiative transfer through spatially varying material at appreciable depth. [Numerical report](results/prototype_report.json) · [Diagnostic figure](results/prototype_diagnostics.png)

```sh
python -m pip install -e '.[test,prototype]'
python -m pytest
python benchmarks/prototype.py --radmc3d /path/to/radmc3d --output-dir /tmp/jaxpolrt-prototype
```

## Kratos-polrad analytical benchmarks

`python benchmarks/kratos_reference.py` reproduces three checks using the equations in Yang and Wang. Appendix A's exact IQUV solution gives a maximum absolute error of $2.25\times10^{-15}$ in the chosen units. The isothermal slab follows Eq. (16) for $10^{-4}\leq\tau\leq30$. The 360° twist comparison uses 512 cells at unit optical depth and a chosen coupling of 0.03. It includes the paper's artificial U–V coupling to test propagation and the reference-frame convention. It compares JAXPolRT against the weak-coupling equations, while the CATS continuum example runs an external RADMC-3D executable. [Paper](https://doi.org/10.1093/mnras/stag2002) · [Open preprint](https://arxiv.org/abs/2512.01283v2) · [Kratos-polrad repository](https://github.com/wll745881210/kratos_polrad)

## Prescribed Rayleigh scattering

`python -m benchmarks.kratos_scattering` integrates the unpolarized rings of incident directions for the inclined disk in Kratos-polrad Eq. (13). For a line of nodes along $+x$, the scattered Stokes fraction is $Q/I=-\sin^2 i/(2+\sin^2 i)$ in the JAXPolRT sky basis. The inclination derivative agrees with the analytic derivative to $1.11\times10^{-16}$ rad⁻¹. A separate uniform slab propagates the summed source with scalar total extinction and a nonzero boundary. The input angular intensity in these checks is supplied directly. [Kratos-polrad §3.1](https://arxiv.org/abs/2512.01283v2)

## Finite-depth Zeeman

`python benchmarks/zeeman_depth.py --output-dir /tmp/jaxpolrt-zeeman-depth` sets each case's peak $\tau_I$ from the sum of local scalar line opacity across the 97 channels and the full CATS image. The warm far layers and cold near layers span 7.04 to 31.94 K. The adopted triplet uses the CATS velocity and magnetic-field maps, prescribed LTE temperatures and Gaussian line-integrated extinction proportional to density. The boundary is a 2.725 K blackbody. Reported line intensities subtract the unattenuated incident intensity.

The first-order approximation differs from the computed line intensity by 0.049% at $\tau_I=0.001$, 48.8% at $\tau_I=1$ and 287% at $\tau_I=5$, each normalized to the peak of the finite-depth result for that case. Reversing the cells at $\tau_I=5$ changes I by up to 73.7%. The diagnostic figure overlays independent SciPy DOP853 Stokes I and V spectra for the plotted CATS ray at all three depths. The AD directional derivative for the opacity and magnetic-field scales at that depth agrees with central differences to $1.19\times10^{-10}$ relative. [Report](results/zeeman_depth_report.json) · [Diagnostic figure](results/zeeman_depth_diagnostics.png)

A static two-layer slab with the cold layer in front shows a 50.7% line-center dip relative to its peak. Reversing the layers moves the line peak back to the center. The independent circular eigenmodes agree to $7.09\times10^{-15}$ of the relevant Stokes peak.

### Longitudinal H I comparison with POLARIS

The official POLARIS 4.13.02 executable renders a uniform 80 K LTE octree with the shipped H I 21 cm gas and Zeeman catalogs. The Gaussian standard deviation comes from the thermal velocity. The Doppler-normalized Zeeman shift is 1.09, and the peak individual circular-mode optical depth is 3.59. A longitudinal field and zero-amplitude background leave Q and U zero, so the circular modes can also be checked independently using SciPy Voigt profiles. The Voigt damping parameter is $1.49\times10^{-13}$ in this setup. The benchmark chooses the signed coefficient to match POLARIS's Stokes V convention, and runs both field polarities.

The raw peak-normalized JAXPolRT differences in I and V are $6.15\times10^{-6}$ and $1.17\times10^{-5}$. POLARIS uses a line-center source intensity and catalog energy. Matching those values for comparison gives errors of $1.93\times10^{-7}$ and $2.39\times10^{-7}$. Reversing the field preserves I and reverses V. [Raw spectra and residuals](results/polaris_zeeman_diagnostics.png) · [Numerical report](results/polaris_zeeman_report.json) · [Verified POLARIS revision](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24)

## Transport performance

For non-dispersive LTE dust and Zeeman, the renderers use an unpolarized Planck source and propagate the analytic dichroic eigenmodes on each segment. The segment updates remain ordered when the magnetic-field direction varies. Limiting formulas at vanishing dichroism preserve the field response. The generic augmented matrix exponential remains available for prescribed emissivities and dispersion.

The FP64 CPU benchmark times the public finite-depth paths against the dense 5×5 matrix solver on the full $16^3$ CATS cube. The dust spectrum contains two bands, and the Zeeman spectrum contains 97 channels at peak optical depth 5. Reverse calls evaluate a scalar Stokes objective and return gradients for two global parameters and all 4,096 voxel opacities. Times are synchronized warmed medians of three calls, with compilation recorded separately.

| CATS workload | Dense forward | Analytic forward | Dense value and gradient | Analytic value and gradient |
| --- | ---: | ---: | ---: | ---: |
| Dust continuum | 53.5 ms | 0.574 ms | 243 ms | 3.47 ms |
| Zeeman IQUV | 2.38 s | 27.4 ms | 8.84 s | 177 ms |

The largest peak-normalized Stokes difference was $1.67\times10^{-15}$ and the largest relative L2 gradient error was $3.25\times10^{-15}$. The compiler's temporary-buffer estimate for the Zeeman reverse call fell from 4.78 GB to 0.338 GB. These estimates describe executable buffers. The full continuum comparison with RADMC-3D and the longitudinal H I comparison with POLARIS also passed on the analytic path. [Timing, compilation and memory report](results/transport_performance_report.json)

```sh
python benchmarks/transport_performance.py --output /tmp/jaxpolrt-transport.json
```

## Self-consistent Rayleigh slab

The axisymmetric slab solver integrates emission, extinction and repeated Rayleigh scattering for each direction cosine $\mu$. Its cell-averaged scattering source is determined by two components of the azimuth-averaged polarization coherency tensor per depth cell. A matrix-free, preconditioned linear solve updates these moments using angular sweeps. The tangent and adjoint solve the corresponding linear systems implicitly, so their memory use does not scale with the number of Krylov iterations.

The reference problem has two material layers with total normal optical depth 1.477, scattering albedos 0.725 and 0.659, and asymmetric polarized illumination at both faces. The reference constructs the Rayleigh phase matrix independently via azimuth quadrature and solves the continuous depth equations analytically in each material for the same eight angular ordinates. The depth refinement from 16 to 128 cells shows approximately second-order convergence. At 128 cells the peak-normalized errors in the outgoing I and Q are $3.91\times10^{-5}$ and $1.92\times10^{-4}$. The corresponding errors in a directional derivative through absorption, scattering and thermal emission are $3.31\times10^{-5}$ and $2.09\times10^{-4}$. The VJP of a weighted outgoing flux agrees with the exact reference derivative to $1.20\times10^{-5}$ relative. Angular quadrature resolution is a separate discretization choice. [Angular spectra and convergence](results/rayleigh_slab_diagnostics.png) · [Numerical report](results/rayleigh_slab_report.json)

```sh
python benchmarks/rayleigh_slab.py --output-dir /tmp/jaxpolrt-rayleigh \
  --plot /tmp/jaxpolrt-rayleigh/diagnostics.png
```

The external cross-check uses the native RADMC-3D plane-parallel grid and full polarized scattering. The isothermal 18 K vacuum-boundary slab has normal optical depth 1 and albedo 0.5 at 450 µm. Across four viewing inclinations, the largest difference from the RADMC-3D mean was $2.83\times10^{-4}$ in I and $4.09\times10^{-5}$ in Q in units of each code's Planck intensity. The corresponding standard deviations across the three 200,000-packet runs at that inclination were $3.03\times10^{-4}$ and $1.93\times10^{-4}$. The benchmark records the individual inclination means and standard deviations. [Cross-code report](results/radmc_rayleigh_slab_report.json) · [RADMC-3D slab documentation](https://www.ita.uni-heidelberg.de/~dullemond/software/radmc-3d/manual_radmc3d/gridding.html#1-d-plane-parallel-models)

```sh
python -m benchmarks.radmc_rayleigh_slab --radmc3d /path/to/radmc3d \
  --output-dir /tmp/jaxpolrt-radmc-rayleigh
```

## Three-dimensional Gaussian dust cylinder

The Cartesian solver traces exact geometric segments between voxel centres and boundaries. It integrates each homogeneous segment with scalar extinction and solves for the angular mean of the global coherency matrix. For a unit propagation vector $\hat{n}$, let $P_{\hat{n}}=1-\hat{n}\hat{n}^{\mathsf T}$ project onto its transverse plane and let $M$ denote the mean coherency. The directional source is $\tfrac12\chi_{\rm abs}B_\nu P_{\hat{n}}+\tfrac32\chi_{\rm sca}P_{\hat{n}}MP_{\hat{n}}$. The matrix-free implicit solve stores six components of $M$ per voxel, with path attenuation reused across angular sweeps. Prepared paths are device inputs and the material solve and camera render use JAX operations.

The cylinder adopts the Gaussian radial profile and the 30 K, 870 µm example of Kratos-polrad §3.1. The benchmark fixes a y-aligned cylinder in a finite $4r_0\times6r_0\times4r_0$ box with $r_0=100$ au, matched vacuum boundaries, an ideal spherical Rayleigh matrix and albedo 0.5. Its peak optical depth along the +z camera is 1. Each RADMC-3D image uses fully polarized scattering with $10^6$ packets, and the reference is the mean of three seeds. The paper uses periodic boundaries and specifies astronomical silicate opacities. [Kratos-polrad paper](https://doi.org/10.1093/mnras/stag2002) · [RADMC-3D revision](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

On the $12\times18\times12$ grid with 128 angular ordinates, the largest Stokes I difference is 0.465% of the reference peak. For pixels above 10% of that peak, the maximum absolute differences in $Q/I$ and $U/I$ are 0.125 and 0.072 percentage points. Refining from 72 to 128 ordinates changes I by 0.097% of peak and $Q/I$ by up to 0.089 percentage points. The numerical report also records the scatter across RADMC-3D seeds. [Images and reference cuts](results/gaussian_cylinder_diagnostics.png) · [RADMC-3D comparison report](results/gaussian_cylinder_report.json)

The combined material adjoint checks global absorption, scattering and temperature factors and all 2,592 local log densities against a centered difference of a camera Stokes observable. Its relative directional difference is $1.61\times10^{-10}$. After JIT warm-up on this FP64 CPU run, the median forward rendering time was 1.23 s and the median value-and-gradient time was 2.17 s. The static index and length buffers are 147 MB at 128 ordinates. [Gradient and timing report](results/gaussian_cylinder_report.json)

The analytic check uses the same 3D solver on a two-material slab with periodic x/y axes and vacuum z faces. At normal optical depth 1.454 and 64 cells along z, independently integrated discrete-ordinate I and Q match with peak-normalized errors $3.19\times10^{-4}$ and $1.50\times10^{-3}$. The last depth doubling gives convergence orders 1.99 and 1.99. The material JVP agrees with finite differences of the exact reference to $1.01\times10^{-3}$ or better across both components. [Analytic report](results/cartesian_rayleigh_slab_report.json)

```sh
python benchmarks/cartesian_rayleigh_slab.py --output-dir /tmp/jaxpolrt-cartesian-slab
python -m benchmarks.gaussian_cylinder --radmc3d /path/to/radmc3d \
  --output-dir /tmp/jaxpolrt-cylinder
```

## Finite-depth CATS observation

The native Stokes cube traces the $16^3$ CATS crop with the finite-depth LTE Zeeman model. It uses 97 native frequency samples, a peak scalar optical depth of 5, the nonisothermal temperature field, and a 2.725 K boundary. The example subtracts the unattenuated boundary from the emergent brightness. A distance of 140 pc sets a pixel spacing of 11.51 arcsec. The illustrative instrument uses 25 receiver channels whose edges are offset from the native edges, a Gaussian imaging beam with standard deviations of 1.5 and 0.95 pixels, and 129 noncoplanar baselines with a chromatic Gaussian primary power beam.

The image branch averages the native intensities over the receiver bands by interval overlap, then convolves each channel and Stokes component with the normalized sampled beam. The reference integrates the polarized transport independently with SciPy DOP853 and uses direct spatial convolution. A resolved Gaussian with a rotated elliptical beam and an analytic spectral integral separately checks the combined image response and its directional derivative. [CATS report](results/observation_report.json) · [Analytic report](results/analytic_observation_report.json)

For Stokes component $s$, the visibility at each native frequency is

$$
V_s(\nu,u,v,w)=\sum_p I_s(\nu,p)\,A(\nu,p)\,\Delta\Omega_p\,
  \exp[-2\pi i(ul_p+vm_p+w(n_p-1))],
\qquad n_p=\sqrt{1-l_p^2-m_p^2}.
$$

Here $A$ is a common scalar primary power beam in a fixed Stokes basis. The caller supplies the projected pixel solid angles $\Delta\Omega_p$. The example uses $\Delta l\Delta m/n_p$ and evaluates the native phase and primary beam before averaging the complex visibility over each receiver band. This gives bandwidth smearing at the chosen native frequency resolution. Accuracy on longer baselines or wider channels requires resolving the fringe and the sky spectrum on that native grid. The direct sum evaluates one channel and baseline block at a time, with phase recomputation in the reverse pass. [Measurement equation reference](https://doi.org/10.1051/0004-6361/201016082)

For the full CATS output, the largest peak-normalized IQUV errors against independent calculations are $2.49\times10^{-12}$ for the receiver images and $1.14\times10^{-12}$ for complex visibilities. Zero spacing recovers the primary-beam-weighted flux to $1.68\times10^{-16}$ of peak. The wide-field analytic two-source case tests the noncoplanar phase, the channel-average of complex fringes and their directional derivatives. The CATS reverse pass differentiates a joint image and visibility observable with respect to opacity, field, temperature, imaging beam width, channel offset, baseline scale and primary beam width. Its directional derivative differs from a centered finite difference by $6.30\times10^{-11}$ relative. [Reference spectra and visibility amplitudes](results/observation_diagnostics.png) · [Numerical report](results/observation_report.json)

On JAX 0.12.1 in FP64 on CPU, the warmed medians were 86.2 ms for native IQUV plus both observables and 213 ms for the joint value and gradient. First calls including compilation took 0.97 s and 2.59 s, respectively. The JAX observation kernels use the placement of the surrounding computation.

## Molecular OH Zeeman transfer

The $16^3$ CATS snapshot supplies the density contrast, gas velocities and signed magnetic field vectors. The chosen dimensional scaling gives $n(\mathrm{H}_2)$ between $1.61\times10^3$ and $7.24\times10^3$ cm$^{-3}$ over 0.125 pc. The LTE example assigns gas temperatures of 6.05–17.92 K, OH abundance per H₂ of $3\times10^{-7}$ and a microturbulent standard deviation of 70 m/s. These are prescribed model inputs. Magnetic field strength follows the density-unit conversion at fixed Alfvén speed. Both lines retain the resulting physical optical depth. They use the OH hyperfine levels, Einstein coefficients and transition-specific Landé factors from the pinned POLARIS catalogs. [OH gas catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs.dat) · [OH Zeeman catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs_zeeman.dat)

The peak scalar optical depths are 0.609 at 1665.402 MHz and 1.10 at 1667.359 MHz. The median integrated 1667/1665 ratio across the image is 1.67 against the 2.725 K background and 1.69 in absorption against the 18 K background. The first-order thin calculation gives 1.80 in both cases and differs by up to 77% of the corresponding finite-depth Stokes I peak. These ratios apply to the chosen LTE excitation and background. The independent reference diagonalizes the dense symmetric Stokes matrix in each cell and propagates the circular and linear modes in depth order. Across both lines and backgrounds it agrees with JAXPolRT to $2.42\times10^{-10}$ of peak. [Signed I and V spectra and optical depth maps](results/oh_diagnostics.png) · [CATS report](results/oh_observation_report.json)

A joint I and V objective over a fixed spectral window differentiates abundance, temperature, the magnetic-field scale, bulk velocity, microturbulence and background temperature. Its directional derivative agrees with centered differences of the independent reference to $5.93\times10^{-8}$ relative. For both lines and both backgrounds on JAX 0.12.1 FP64 CPU, warm medians are 215 ms forward and 706 ms for the objective and gradient. The model assumes LTE, isotropic sublevel populations and zero magneto-optical dispersion. Level populations for subthermal, radiatively pumped or masing OH require a different excitation model.

### Matched OH comparison with POLARIS

The POLARIS comparator uses both main lines, opposite-sign fields in two layers, and a bulk speed of 400 m/s toward the observer. Each material layer is split into four identical cells to give POLARIS enough samples for its velocity spline. This leaves column density and layer order fixed. Constant velocity matches the piecewise-constant JAX convention and longitudinal fields with an unpolarized background isolate the two circular modes. Peak scalar optical depths in the external run reach 7.10 and 13.80. Both magnetic-field polarities are compared.

The raw comparison at identical molecular column differs by up to 34.8% of the reference Stokes peak. At zero field, toggling the Zeeman catalog in the pinned POLARIS executable doubles its peak optical depth for both lines. POLARIS also uses a rest-frequency source with tabulated level gaps, and the external comparison uses its Stokes V sign. The benchmark records the raw spectra errors and a second comparison that matches these conventions. The matched I and V agree to within $4.7\times10^{-7}$ of peak, independently reproduced with Voigt circular modes. The CATS application uses the standard scalar Einstein-A normalization at the specified OH column. [POLARIS numerical report](results/polaris_oh_report.json) · [Pinned POLARIS opacity code](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1018)

```sh
python -m pip install -e '.[benchmark,prototype]'
python benchmarks/polaris_oh_reference.py --polaris /path/to/polaris \
  --gas /path/to/POLARIS/input/gas/oh@hfs.dat \
  --zeeman /path/to/POLARIS/input/gas/oh@hfs_zeeman.dat --workdir /tmp/jaxpolrt-polaris-oh
```

## Non-LTE CO at finite optical depth

The $16^3$ CATS crop supplies the original density and resolved velocity, with $n(\mathrm{H}_2)$ from 402 to 1,809 cm$^{-3}$. The model assigns a gas temperature of 9.34–19.66 K, CO abundance $10^{-4}$ per H₂, ortho-H₂ fraction 0.05, 85 m/s Gaussian microturbulent standard deviation and a 2.725 K boundary and excitation bath. Eight rotational levels use the catalog Einstein A coefficients and both para- and ortho-H₂ collision tables. The observer sees the full velocity and depth structure over 0.125 pc. The local excitation treats the velocity-coherent column as a prescribed length of 0.03125 pc. [Pinned LAMDA catalog in RADMC-3D](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp)

The upward collisional rates follow detailed balance. For an upper and lower pair with fractions $f_u,f_l$ and statistical weights $g_u,g_l$,

$$
\tau_{0,ul}=\frac{A_{ul}c^3 n_{\rm CO} L_{\rm esc}}{8\pi\nu_{ul}^3\sqrt{2\pi}\sigma_v}
  \left[\frac{g_u}{g_l} f_l-f_u\right],
\qquad
\beta_{ul}=\frac{1-\exp(-\tau_{0,ul})}{\tau_{0,ul}} .
$$

The effective radiative rates are $A_{ul}\beta_{ul}(1+n_\gamma)$ downward and $A_{ul}\beta_{ul} (g_u/g_l)n_\gamma$ upward, where $n_\gamma$ is the Planck photon occupation. The formal camera uses the actual level populations and ordered velocity-shifted opacities and emissivities. Its path length and optical depth are distinct from those used for local excitation. The excitation model omits intercell radiative coupling, overlapping transitions and maser feedback. The current CO results are scalar Stokes I.

The CO(1–0) and CO(2–1) camera peak optical depths are 21.94 and 44.53. The median integrated 2–1/1–0 Rayleigh–Jeans brightness ratio is 0.691 with local non-LTE excitation and 0.942 in LTE. Halving or doubling the assumed escape length moves that ratio to 0.590 or 0.780. Increasing the population solve from eight to twelve levels changes the full cubes by at most $2.67\times10^{-7}$ of peak. In this model the assumed coherence length changes the observable much more than the retained level count. [CO diagnostics](results/co_nonlte_diagnostics.png) · [Numerical report](results/co_nonlte_report.json)

An independent SciPy nonlinear balance solve and NumPy ordered transfer match the absolute population fractions to $5.63\times10^{-13}$ and each full cube to $5.04\times10^{-13}$ of peak. The external RADMC-3D local mode is checked on the same density and temperature fields with zero velocity gradients to isolate finite-column escape. After matching Gaussian widths, absolute fractions differ by at most $5.77\times10^{-6}$. The RADMC-3D camera then renders the moving CATS cube using supplied populations. The raw peak-normalized cube differences are 0.222% and 0.317%. Matching the Gaussian widths by accounting for RADMC-3D's legacy molecular-mass convention gives about $2.11\times10^{-5}$. The primary CATS result uses the physical mass and microturbulence above. [Numerical report](results/co_nonlte_report.json)

The implicit derivative of a spectrally weighted CO observable includes H₂ density, CO abundance, gas temperature, escape length, microturbulence and velocity. Its full directional error relative to an independent centered difference is $1.36\times10^{-7}$.

| Spectrum strategy | Warm forward | Warm value and gradient | Forward temporary memory | Value and gradient temporary memory |
| --- | ---: | ---: | ---: | ---: |
| All 141 channels together | 112 ms | 217 ms | 31.4 MB | 237 MB |
| 16 channels per block with recomputation | 138 ms | 219 ms | 8.45 MB | 91.2 MB |

These are synchronized FP64 CPU medians on JAX 0.12.1 for the full population solve and both lines. Temporary memory is the compiler's estimate for each executable. Blocked spectra agree with all-channel spectra to $1.09\times10^{-10}$ of peak, and gradients agree to $8.30\times10^{-13}$ in relative L2 norm. [Performance measurements](results/co_nonlte_report.json)

## Multiview molecular cloud

The centered CATS Cho-ENO snapshot crop uses original grid indices `[96:160)` on each axis, with the same physical units as the 16³ examples. Its side length is 0.5 pc, and each native cell spans 0.0078125 pc. The existing 16³ fixture is the `[24:40)` center of the larger crop with identical density, velocity and magnetic-field arrays. The larger crop can be rebuilt from checksum-verified source files. Its SHA-256 over the density, velocity and magnetic-field arrays in C-order little-endian float32 is `7e072e22bbb618dd691c70702c4ff34ab997839708e7dfe1fd6ab7a43b5f7f86`. [CATS dataset](https://www.mhdturbulence.com/cho)

Camera axes are $(y,z,x)$, $(z,x,y)$ and $(x,y,z)$ respectively in the simulation frame. These right-handed permutations fix the +Q reference and the sign of line-of-sight velocity and magnetic field. The same CO populations feed all three cameras. The CO calculation retains the eight-level local escape model, the 0.03125 pc escape length and both H₂ collision partners of M11. The OH calculation retains the catalog-driven LTE 1667 MHz line, with a 2.725 K boundary and fixed OH/H₂ abundance. The dust calculation uses prescribed temperature, opacity and alignment and the finite-depth polarized thermal kernel.

With matched widths and supplied populations, the six full CO cubes agree with RADMC-3D to $2.09\times10^{-5}$ of peak. The independent ordered transfer agrees to $2.53\times10^{-15}$ on all CO channels and pixels, $5.31\times10^{-15}$ on all dust IQU pixels and $5.02\times10^{-13}$ on the OH IQUV channels along 64 sampled rays in each view. The largest CO peak optical depths per view run from 109 to 217 across the two lines. The 850 μm median linear polarization fraction ranges from 1.43% to 4.98% across the views. The peak absolute signed OH circular brightness ranges from 16.5 to 68.6 mK. [Three-view diagnostic with reference profiles](results/cats_multiview_diagnostics.png) · [Numerical report](results/cats_multiview_report.json)

The 32³ and 16³ experiments span the full 0.5 pc. Coarsening preserves mass, mass-weighted temperature and per-component velocity first and second moments. The lost subcell velocity variance enters each camera's profile width and its three-axis mean enters the local escape calculation. The coarse field is a signed volume average. The reference images average the signed Stokes components over the fine pixels covered by each coarse pixel. The uniform native mesh sets the finest physical result in this comparison.

| Observable | Largest relative L2 error at 16³ | Largest relative L2 error at 32³ |
| --- | ---: | ---: |
| CO integrated brightness maps | 6.93% | 2.48% |
| CO full spectral cubes | 14.9% | 4.96% |
| Dust Q or U map, normalized by that component | 9.28% | 2.48% |
| Signed OH Stokes V spectral cubes | 10.6% | 2.79% |

On the native mesh, refining the CO velocity grid from 113 to 225 samples changes the integrated maps by at most $3.75\times10^{-7}$ of peak. This holds the excitation and material grid fixed.

The FP64 CPU JAX 0.12.1 warmed median for the full three-view calculation is 14.5 s. The joint value and gradient takes 52.8 s and differs from its centered finite difference by $1.17\times10^{-9}$ relative across ten simultaneous physical perturbations. The compiler estimates 244 MB temporary memory for the forward and 2.99 GB for the reverse executable. The calculation solves the CO excitation once in planar batches and recomputes camera intermediates by view and frequency block during the backward pass. [Runtime and gradient measurements](results/cats_multiview_report.json)

### Evidence still needed for the original science objective

The original mock-observation milestone specified several views of the same 64³ cloud in dust IQU and a Zeeman-sensitive IV line. The engineering acceptance table follows that forward calculation and its derivatives. The science objective asks which aspects of a three-dimensional magnetic field remain measurable after projection and radiative transfer. It needs a cloud-scale response analysis, with density- and depth-binned perturbations, signed cancellation in OH V, dust depolarization and comparison with the simulated $B$–$n$–$N$ relation. Use the same native sky and frequency sampling for each perturbation and quantify weakly constrained field modes using JVPs or VJPs.

Excitation and tracer abundances affect the interpretation of the native Stokes radiation. The mock observation above uses local escape probability for CO, LTE for polarized molecular transfer, and prescribed dust temperature and alignment. The three simulated views are available for controlled experiments on projection. [Non-LTE polarized workflow](../docs/forward.md#non-lte-polarized-spectra)

## Anomalous CN Zeeman transfer

The calculation uses the 113.488142 and 113.490985 GHz CN $N=1\to0$ transitions in the pinned POLARIS gas and splitting tables. Their upper and lower Landé factors differ. The component frequency shift is $(\mu_B/h)(g_u m_u-g_l m_l)|B|$. The two circular groups have centroid separations 2.1772 and 0.55985 Hz/μG, consistent with published values of 2.17 and 0.56. For the stronger line the dimensionless anomalous second-moment coefficients $\bar Q$ and $\Delta Q$ are 4.2667 and −0.5333, consistent with the tabulated 4.27 and −0.53. [Gas catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/cn.dat) · [Zeeman catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/cn_zeeman.dat) · [Published centroids](https://doi.org/10.1051/0004-6361/201935459) · [Published second moments](https://doi.org/10.1051/0004-6361/202345840)

Each component has complex profile $w((\nu-\nu_c-\Delta\nu+i\gamma)/(\sqrt{2}\sigma))/(\sqrt{2\pi}\sigma)$, where $\gamma$ is Lorentz HWHM and the selected natural widths are about $9.49\times10^{-7}$ Hz. The real and imaginary parts produce absorption and anomalous dispersion. Group angular factors are projected in the camera Stokes basis. Positive $\rho_V$ rotates Q toward U. The magnetic components and rest-frequency transitions are combined before propagating each cell. At weak splitting, analytic moments keep the even transverse and odd longitudinal profile differences finite and differentiable in Cartesian field components. The LTE thermal source is Planck intensity and the model assumes isotropic magnetic sublevel populations.

The controlled case puts a warm receding layer behind a cool approaching layer. Along the benchmark's photon propagation axis, the two velocities are −3.755 km/s and +3.810 km/s, respectively. Their two rest transitions overlap in the observer frame. The field inclinations and azimuths differ, and the incident compact continuum has 8% linear polarization. Both layers use CN/H₂ of $10^{-8}$, with prescribed densities of $2\times10^4$ and $6\times10^4$ cm$^{-3}$ and temperatures 22 and 12 K. The separate CATS calculation selects a $4\times4$ set of rays with sixteen depths each. It chooses a density unit 100 times the base example and keeps the Alfvén speed fixed in the conversion of the magnetic field. Its CN/H₂ ratio is the same. This is a dense-gas LTE test with natural broadening and no externally imposed sublevel alignment.

The overlap reaches peak scalar optical depth 1.61. Adding the independent emergent contrasts for the two transitions changes the overlap spectrum by up to 93.3% of the joint Stokes I contrast peak and 119% of the joint Stokes V peak. At these field strengths, omitting dispersion changes the signed Q and U brightnesses by at most 185 and 211 μK Rayleigh–Jeans, and V by at most 0.38 μK. Those amplitudes describe the specified model and continuum. The independent reference builds projected dipole coherencies with SciPy Voigt profiles and integrates the coupled Stokes equations using DOP853. It matches the full spectra to $9.70\times10^{-11}$ of peak and the signed QUV dispersion differences to $1.55\times10^{-10}$ of their respective peaks. The CATS rays reach peak scalar depth 6.34 and match the independent full IQUV spectra to $8.33\times10^{-11}$ of peak. [Independent spectra and dispersion comparison](results/anomalous_cn_diagnostics.png) · [Numerical report](results/anomalous_cn_report.json)

The full spectral objective differentiates CN abundance, temperature, field amplitude and orientation, microturbulence, bulk velocity, continuum polarization angle and an additive field perturbation. Its directional derivative agrees with independent centered differences to $1.08\times10^{-7}$ relative. The QUV spectral response to an additive field through exactly zero background magnetic field agrees with the independent derivative to $8.30\times10^{-10}$ of peak.

Each LTE cell is propagated through its exact complex $2\times2$ Jones operator. Series near coincident modes and a finite absorptance formula retain stability at small field and opacity. The table includes profile evaluation and all ordered segments for both lines, 258 channels and 16 CATS rays. Medians are synchronized, warmed FP64 CPU calls on JAX 0.12.1. Temporary memory is the compiler estimate.

| Transfer implementation | Forward | Value and gradient | Reverse temporary memory |
| --- | ---: | ---: | ---: |
| Generic augmented $5\times5$ exponential | 571 ms | 1.84 s | 1,008 MB |
| Structured LTE Jones propagation | 229 ms | 348 ms | 284 MB |

The structured path preserves the augmented solver's spectra to $4.42\times10^{-15}$ of peak and its objective gradients to $3.28\times10^{-16}$ in relative L2. [Runtime and gradient records](results/anomalous_cn_report.json)

## Unified cloud workflow

M14 exposes named catalog-backed models, per-cell abundance and broadening, multiple axis-aligned views, and optional beam and receiver response through the shared Python and TOML/CLI interface. The CATS 64³ case uses three views and 113 channels per line. The CLI reproduced all six CO cubes, six dust band images and three OH IQUV cubes from the matched M12 implementation. The largest component-peak-normalized differences were $3.71\times10^{-15}$ for CO, $3.02\times10^{-15}$ for dust IQU and $4.54\times10^{-15}$ for OH IQUV. The beam and receiver products agree with independent SciPy and NumPy calculations to $1.28\times10^{-15}$ of peak. The Python directional derivative through nine simultaneous cloud perturbations agrees with M12 to $1.33\times10^{-16}$ relative. [Numerical report](results/forward_workflow_report.json) · [Forward configuration](../docs/forward.md#catalog-backed-models-and-receiver-products)

With real POLARIS CN catalog data, a separate check used the same packaged named-line renderer on two overlapping layers and 16 CATS rays. Full-Stokes peak-normalized differences against the independent SciPy reference were $4.26\times10^{-12}$ and $1.60\times10^{-10}$ respectively. The CATS rays reached peak scalar optical depth 6.34. The results use JAX 0.12.1 CPU FP64. [Independent CN reference](anomalous_reference.py)

```sh
python benchmarks/forward_workflow.py --crop /tmp/cats64.npz \
  --co-catalog /path/to/radmc3d-2.0/examples/run_lines_lte_3d_1/molecule_co.inp \
  --oh-gas /path/to/POLARIS/input/gas/oh@hfs.dat \
  --oh-zeeman /path/to/POLARIS/input/gas/oh@hfs_zeeman.dat \
  --output-dir /tmp/jaxpolrt-forward-validation
```

## Oblique camera and conservative columns

The oblique camera precomputes Cartesian segment geometry for equal-area subpixel midpoint rays. Dust and each line group propagate from the far boundary to the observer on each ray. The pixel then averages emergent Stokes. The optional column product uses the exact intersection volumes of the voxels and the orthographic pixel prisms. Both products differentiate with respect to material fields at fixed geometry. [Camera configuration](../docs/forward.md#oblique-orthographic-camera)

On an oblique real CATS $6\times5\times7$ crop, an independent voxel-intersection and matrix-eigenmode calculation agrees with the dust IQU and OH IQUV to $3.85\times10^{-15}$ and $1.43\times10^{-11}$ of the corresponding Stokes peaks. Peak optical depths are 3.45 and 5.62. Directional derivatives relative to independent centered differences agree to $5.09\times10^{-10}$ and $1.16\times10^{-7}$. The exact column map conserves total mass to $4.44\times10^{-16}$ relative. Comparing the ray-sampled column with the exact map, the maximum pixel difference falls from 5.93% of peak with one ray per pixel to 0.051% with eight rays per pixel axis. [Numerical report](results/oblique_forward_report.json)

For the CoreFinder threshold mask, the nonzero-density bounding box spans $61\times110\times42$ cells. The exact column sum at depth direction $(1,1,1)$ matches the 3D mass to $8.19\times10^{-16}$ relative. The differentiated mass gives the input cell volumes to within $6.44\times10^{-15}$ relative. The column-map relative L1 error of midpoint rays falls from 3.29% for one ray to 0.155% for a $4\times4$ subpixel grid. These checks used JAX 0.12.1 CPU FP64.

```sh
python benchmarks/oblique_forward.py --report /tmp/jaxpolrt-oblique.json
```

## Coupled line and dust transport

M15 uses one set of ordered segments for the thermal dust and all transitions in a selected line group. The cell matrices and emissivities add before propagation. With different gas and dust temperatures, the joint transfer uses the general affine Stokes solver. LTE line-only and standalone dust contrast use the structured solver when available. [Configuration and contrast conventions](../docs/forward.md#line-and-dust-transfer-at-the-same-frequencies)

An oblique real CATS crop with test opacities scaled to finite depth reaches peak optical depth 7.43. Gas and dust temperatures differ along the ray, the velocity field shifts the line, and adjacent propagation matrices do not commute. Independent voxel intersections and NumPy eigenmode transport, checked against SciPy matrix exponentiation, match the joint IQUV spectra to $2.79\times10^{-14}$ of the corresponding Stokes peaks. The zero-line and zero-dust limits recover the respective single-process solutions, and the directional derivative matches independent centered differences to $2.92\times10^{-10}$ relative. Adding separately propagated contrasts in this stress case changes Stokes I by 90.0% of the joint contrast peak. [Numerical report](results/coupled_forward_report.json)

An analytic weak-signal test at dust optical depth $10^{-18}$ and a one-ULP temperature difference gives a Stokes I contrast of $6.07\times10^{-54}$ W m⁻² Hz⁻¹ sr⁻¹. Direct transfer and the receiver retain this value to $4.44\times10^{-16}$ relative against a 90-digit reference. Subtraction of the rounded absolute intensities gives zero. The equal-temperature limit has zero contrast and the correct nonzero temperature derivative. Validation used JAX 0.12.1 CPU FP64.

```sh
python benchmarks/coupled_forward.py --report /tmp/jaxpolrt-coupled.json
```

## Dust radiative equilibrium

M16 solves non-gray dust energy balance with deterministic angular transport on a Cartesian grid and implicit temperature derivatives. The external test uses a nonuniform $5\times6\times7$ cloud, 72 frequencies, 72 directions and isotropic non-blackbody illumination, with peak axial optical depth 1.45. Three RADMC-3D runs use 1.5 million photons each. Temperatures span 26.45–28.50 K. The maximum difference from the Monte Carlo seed mean is 0.127 K, with RMS 0.0529 K and Monte Carlo standard error RMS 0.0274 K. The three continuum contrast maps differ by 1.23%, 0.64% and 0.46% of peak. [Numerical report](results/dust_equilibrium_report.json)

The local energy residual reaches $4.31\times10^{-9}$. The integrated surface energy deficit is 1.32%. Splitting every voxel into eight reduces that deficit to 0.322% and changes the averaged temperature by at most 0.085 K. An independent explicit Lambda matrix and nonlinear solve match the temperature and directional derivative at the same discretization to $1.22\times10^{-9}$ and $6.06\times10^{-9}$ relative. [Spatial convergence](results/dust_equilibrium_spatial_report.json)

With the RADMC-3D temperatures held fixed, the raw camera check fails its historical $10^{-5}$ gate with an error of $3.66\times10^{-4}$ of contrast peak. Matching only its source-derived Planck constants gives $1.35\times10^{-5}$. Including the source-derived opacity frequency lookup gives $1.61\times10^{-13}$. An independent closed-form integral predicts the signed pixelwise residual up to $1.64\times10^{-13}$ of contrast peak. The original RADMC-3D inputs and outputs are retained. Add `--strict-raw-camera` to reproduce the historical gate failure. [Reproduction driver](dust_equilibrium.py)

```sh
python benchmarks/dust_equilibrium.py --radmc3d /path/to/radmc3d \
  --output-dir /tmp/jaxpolrt-dust-equilibrium
```

## Non-local CO excitation

M17 provides a scalar multilevel plane-parallel solver and compares the local escape closure with the non-local solution. The stratified 0.225 pc cloud has nine layers, five CO levels, gas temperatures 8.1–21.7 K and spatially varying density, abundance and velocity. Peak optical depths are 6.02 and 11.31 in CO(1–0) and CO(2–1). An independent SciPy nonlinear balance and ordered transfer calculation match the populations to $1.24\times10^{-11}$ absolute and the two spectra to $3.76\times10^{-11}$ and $5.41\times10^{-11}$ of peak. The directional derivative differs by $7.33\times10^{-10}$ relative. [Numerical report](results/nonlocal_co_report.json)

Using the entire 0.225 pc depth as the local escape length still underestimates the two integrated brightnesses by 6.08% and 9.15%. Shorter escape lengths in the report increase that closure bias. Doubling angular and spectral quadrature changes integrated brightness by less than 0.002%. Splitting every material layer in half changes it by 0.46% and 1.56%. These values measure distinct sources of error.

The archived LOC comparison used a cloud with finite transverse boundaries and an infinite-slab reference. At $33\times33\times9$, HEALPix NSIDE 4 and 241 channels, central integrated brightnesses differ by 0.0515% and 0.3047%, and their peak-normalized spectra by about 1.07%. The reported fraction difference of 0.00198 uses the iteration-24 checkpoint. The spectra use iteration 27, where the mean and maximum population updates are $4.59\times10^{-5}$ and $2.18\times10^{-4}$. The archived “same populations” comparison likewise used step 24 for spectra from steps 25 or 27. Treat these as historical comparison records. [Archived LOC report](results/loc_comparison_report.json) · [CO–LOC audit](scientific_review.md#co-loc-reference-audit)

```sh
python benchmarks/nonlocal_co.py --co-catalog /path/to/molecule_co.inp \
  --report /tmp/jaxpolrt-nonlocal.json
python benchmarks/nonlocal_loc.py --loc /path/to/LOC_OT.py \
  --loc-python /path/to/python-with-opencl --catalog /path/to/molecule_co.inp \
  --workdir /tmp/jaxpolrt-loc
```

## Forward roadmap

The package reproduces selected calculations with the same prescribed material fields, coefficients, boundary conditions and conventions. The RADMC-3D CO camera comparison uses the same supplied populations and matched widths. The POLARIS OH comparison matches the Zeeman opacity normalization and Stokes V convention. [Forward workflow](../docs/forward.md) · [CO comparison](#non-lte-co-at-finite-optical-depth) · [OH comparison](#matched-oh-comparison-with-polaris)

| Milestone | Forward result and acceptance case | Status |
| --- | --- | --- |
| M18a · Directional and stellar illumination | Sample a direction-dependent external intensity. Compute direct radiation from embedded or external stars and from a cluster of prescribed members. Verify inverse-square dilution, finite-depth attenuation, scattered Stokes and directional derivatives with independent analytic calculations. | Implemented in Python. |
| M18b · Source tables and observation workflow | Accept named positions and tabulated or model spectra through the shared configuration and array interface. Extend the incident field to spatially and directionally varying illumination and support direct stellar flux in the camera. Check an embedded source and an externally illuminated cloud against an independent solution at matched aperture and resolution. | Complete for the configured Rayleigh continuum and unresolved stellar sources. |
| M19 · Non-LTE polarized line calculation | Connect non-LTE populations to the OH/CN polarized coefficients and use the source radiation at relevant transitions in local statistical balance. Test spontaneous emission and stimulated extinction independently, the LTE limit, and a finite-depth illuminated case. Statistical populations within each magnetic sublevel manifold are the first target. | Prescribed populations and local finite-column excitation are implemented for catalog-backed polarized transfer. |
| M20 · Three-dimensional non-local molecular excitation | Solve shared multilevel populations using radiation exchanged through a Cartesian cloud. Compare a layered limit and a three-dimensional velocity-gradient case against independent references. Check balance residuals, JVPs and VJPs, and memory at a stated accuracy. | Complete for scalar excitation in an open Cartesian cloud, with scalar and Zeeman cameras. |
| M21a · Polarized scattering from user-supplied optical tables | Load tabulated absorption, scattering and angle-dependent Mueller matrices through TOML or native arrays. Check IQUV and implicit derivatives against an independent finite-depth solution, with a separate conservative limit. | Implemented for random, mirror-symmetric grain ensembles with scalar extinction. |
| M21b · Direction-dependent dust transport and scale | Extend the optical model to externally specified aligned-grain phase and extinction coefficients. Verify the polarization basis and linearized transport, and measure the memory and angular convergence on a larger cloud. | Implemented for reciprocal electric-dipole tensors with streamed volume and stellar paths. |
| [M22 · Non-local OH Zeeman transfer](#m22-oh) | Follow a density change outside the camera ray through excitation to Stokes V. Validate IQUV, polarity, the forward tangent and rejection of a failed solve. | Verified for a two-level synthetic cloud at fixed discretization. |
| [M23 · CO resolution](#m23-co) | Compare two lines from three views at fixed aperture. Refine level count, angles, spectral grids and cell size separately. | Independent control verified. Spatial criteria remain unmet. |

Dust temperature, composition, size distribution or its evolution, and grain alignment come from the user or a selected external model. The core transport takes the resulting material fields and optical coefficients. The existing absorption and thermal-emission equilibrium solver remains optional. The roadmap leaves joint dust heating, grain evolution, alignment and scattering feedback outside this transport scope. [Illumination interface](../docs/forward.md#illumination-sources) · [Scattering storage](../docs/scattering_scalability.md)

The M18a analytic regression uses a two-band, three-star cluster with one embedded and two external sources. It checks the direct radiation and its material and luminosity derivatives against independent voxel intersections. A finite-depth directional boundary checks the optional equilibrium solver against a closed form. An oblique star and a directional background illuminate a Cartesian scattering cell with camera optical depth 3.4. A dense independent coherency solve checks IQU and projected derivatives in that scene. [Direct and boundary checks](../tests/test_illumination.py) · [Scattered image check](../tests/test_scattering.py)

The M18b regression runs the shared CLI with a two-band nonuniform cloud, externally tabulated dust optics, spatial face intensities and an external stellar model. It covers embedded, foreground, background and off-aperture sources. Independent attenuation and pixel photometry give peak-normalized camera errors below $5\times10^{-16}$ in axis-aligned and aligned-subpixel views on JAX 0.12.1 FP64 CPU. The same fixture checks a directional beam in opposite views, source/density JVPs and output provenance. A separate finite-depth cell verifies scattered Stokes I and Q and their scattering-opacity response against a closed form for the six-ordinate quadrature. [TOML and file schemas](../docs/forward.md#illumination-from-toml-and-model-files) · [Workflow regression](../tests/test_illumination_workflow.py)

M19 uses the same TOML and CLI for externally supplied energy-level number densities and local escape-probability solutions. The local rate balance accepts a blackbody occupation, a prescribed mean intensity at each retained radiative transition, or the total scalar continuum from M18. The polarized camera uses statistical populations within each magnetic sublevel manifold and separate emissivity and propagation coefficients. The M19 local rate solve approximates line trapping with a finite local column. [TOML and input conventions](../docs/forward.md#non-lte-polarized-spectra)

The CLI regressions use pinned OH and CN spectroscopy excerpts, including an exactly transparent OH cell with nonzero spontaneous emission and a velocity-blended CN doublet. The independent references project dipoles and integrate full Stokes with SciPy's affine matrix exponential. A third finite-depth CLI case compares stellar illumination, local OH rate balance, IQUV and derivatives with independent continuum rays and a bracketed two-level solve. [CLI regressions](../tests/test_nonlte_zeeman.py)

The full pinned OH catalog benchmark retains eight levels and 14 transitions in a two-layer cloud. The 1667 MHz central depths are 0.0427 and 0.1414, and the largest retained far-infrared depth is 13.08. Independent geometry, SciPy rate balance and ordered Stokes transfer agree to $1.12\times10^{-15}$ relative in mean intensity, $5.55\times10^{-16}$ absolute in fractions and $2.94\times10^{-14}$ of the respective Stokes peaks. The source-luminosity to population JVP and projected VJP relative errors are $8.59\times10^{-12}$ and $7.23\times10^{-13}$. [Numerical report](results/nonlte_oh_illumination_report.json)

```sh
python benchmarks/nonlte_oh_illumination.py \
  --gas '/path/to/POLARIS/input/gas/oh@hfs.dat' \
  --zeeman '/path/to/POLARIS/input/gas/oh@hfs_zeeman.dat' \
  --report /tmp/jaxpolrt-oh-illumination.json
```

### M20 validation at finite optical depth

The $2\times2\times3$ CO benchmark uses three levels from the pinned RADMC-3D gas catalog, 16 angular ordinates, 81 excitation samples and velocity gradients along all three world axes. Peak camera optical depths are 6.06 and 14.80 for CO(1–0) and CO(2–1). The maximum independent population error is $8.46\times10^{-12}$ absolute, and the maximum mean-occupation and absolute spectrum errors are $2.80\times10^{-11}$ and $4.82\times10^{-11}$ relative to their peaks. The maximum relative rate residual is $1.08\times10^{-11}$. [Pinned catalog](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp) · [Numerical report](results/nonlocal_cartesian_report.json)

The independent reference intersects rays with each voxel and solves the coupled rate equations with SciPy. The largest peak-normalized JVP error across populations, occupations and spectra is $2.68\times10^{-9}$. The projected VJP relative error is $1.19\times10^{-9}$. An abundance perturbation confined to one voxel gives a derivative of $-5.74\times10^{-4}$ in a different voxel's fractional population, with relative error $2.54\times10^{-9}$. In the wide-box limit at matched quadrature, the maximum difference in fractions from the slab solver is $1.11\times10^{-16}$ absolute, and spectra match within $1.09\times10^{-15}$ of peak. [Independent benchmark](nonlocal_cartesian.py)

The report records compilation and warm CPU time separately, along with 11,520 bytes of geometry arrays and 48,648 bytes of compiler-estimated temporary buffers for this benchmark. Radiation sweeps stage angles, lines and ray batches. Prepared geometry still stores padded paths for all directions and targets, so cloud-scale memory requires separate measurement. [Solver memory model](../docs/nonlocal_cartesian.md#working-memory-and-scaling)

```sh
python benchmarks/nonlocal_cartesian.py \
  --co-catalog /path/to/molecule_co.inp --report /tmp/jaxpolrt-cartesian-co.json
```

The tutorial uses the same checked-in generator and TOML as the regression suite. It walks through a two-view archive, finer quadrature, comparison with the local closure and a differentiable camera observable. [Runnable tutorial](../docs/tutorials/nonlocal-3d.md) · [Solver interface and equations](../docs/nonlocal_cartesian.md)

A separate run used the $4^3$ CATS crop `36:40, 38:42, 24:28` from the M14 SI fields, with the original cell spacing $2.41069\times10^{14}$ m, abundance $10^{-4}$ per H₂, three CO levels, 16 angular ordinates and 129 excitation samples. It converged in 24 iterations with maximum relative balance error $2.40\times10^{-11}$. Across three axial cameras, the peak depths were 7.49–7.69 in CO(1–0) and 19.67–20.50 in CO(2–1). The corresponding local run used an escape length of four cells and gave 6.0–7.5% and 28.8–30.4% higher spatial mean integrated contrasts. Increasing the excitation samples to 193 changed the mean integrated intensities by at most $6.98\times10^{-11}$ relative at fixed angles. Increasing the ordinates from 16 to 48 at 193 samples changed them by up to 0.21% and 2.14% in the two lines. The finite cloud aperture and spatial discretization are fixed across these comparisons. [CATS input construction](#unified-cloud-workflow)

### M21a validation for tabulated polarized scattering

The finite-depth benchmark uses an inhomogeneous $2^3$ cloud, eight directions, an off-ordinate star and polarized boundary light. Peak camera optical depth is 2.27. The reference intersects rays with the voxel faces, rotates and evaluates scattering in complex Jones coherency, and solves the assembled discrete system with SciPy. The largest camera error relative to the respective Stokes peaks is $1.71\times10^{-10}$, including nonzero V from linear-to-circular conversion. Separate perturbations test one voxel's absorption, scattering, the thermal source, stellar luminosity and a mixture of physical phase matrices. The combined camera JVP error is at most $4.95\times10^{-10}$ of each derivative peak, and the largest relative error of the five projected VJPs is $2.17\times10^{-10}$. [Independent benchmark](mueller_cartesian.py) · [Numerical and resource report](results/mueller_cartesian_report.json)

At matched sampling the phase operator recovers the compact Cartesian Rayleigh result to $2.34\times10^{-10}$ of the respective Stokes peaks. The isotropically illuminated conservative Rayleigh case preserves unit intensity within $2.91\times10^{-11}$ absolute. For the inhomogeneous benchmark, the angular integration defect is 0.346% even though the equation residual is $1.25\times10^{-11}$. The separate narrow-lobe regression invalidates an unphysical solution on too coarse a rule. These quantify independent checks of physical admissibility, conservation and discrete equation accuracy. [Solver diagnostics](../docs/mueller_cartesian.md#angular-conservation-and-solver-residual) · [Failure regression](../tests/test_mueller_workflow.py)

```sh
python -m pip install -e '.[prototype]'
python -m benchmarks.mueller_cartesian --report /tmp/jaxpolrt-mueller.json
```

The report separates tracing, compilation, first execution and synchronized warm CPU time. It records 3,216 bytes of prepared path arrays, 149,928 bytes of compiler-estimated forward temporary storage and process-wide peak RSS for the full benchmark. The test is a matched discrete reference at fixed angle, space and phase-table resolution. The tutorial shows how to refine the angular rule through TOML or CLI. [Runnable tutorial](../docs/tutorials/tabulated-mueller.md) · [Working-memory model](../docs/mueller_cartesian.md#working-memory-and-scaling)

The same $4^3$ CATS crop used in M20 also runs through the tabulated CLI with its SI density, prescribed dust temperature, the tutorial opacities and a background point source. At relative crop coordinates $(1.27,2.4,5.3)$ cell widths, the source has prescribed spectral luminosities of $1.0\times10^{14}$ and $2.4\times10^{14}$ W Hz$^{-1}$. The run uses four Gauss–Legendre polar nodes and eight azimuths. At 230 and 345 GHz, peak optical depths are $9.19\times10^{-4}$ and $1.64\times10^{-3}$, and the direct image matches analytic column attenuation within FP64 rounding. This optically thin check exercises the MHD input and source geometry alongside the separate finite-depth reference. [CATS input construction](#unified-cloud-workflow) · [Example phase table](../examples/mueller_scattering_scene.py)

### M21b validation and scaling

The independent reference intersects rays with every voxel and solves the dense, full-angle Cartesian Stokes equations using SciPy matrix exponentials. On a $2^3$ cloud with peak camera depth 1.50, polarized boundary illumination and an off-ordinate star, the maximum camera error is $1.65\times10^{-11}$ of the respective IQUV peaks. The combined camera JVP differs by at most $5.53\times10^{-11}$ of each derivative peak, and seven projected VJPs differ by at most $2.80\times10^{-11}$ relative. The controls include the grain frame and additive density in one vacuum voxel. The conservative isotropic equilibrium camera agrees within $1.04\times10^{-11}$ absolute, and the analytic dichroic and birefringent slab agrees within $5.55\times10^{-16}$. The two-band CLI separately compares direct stellar polarization against an independent ordered Jones calculation. [Independent benchmark](aligned_cartesian.py) · [Numerical report](results/aligned_cartesian_report.json) · [Workflow regression](../tests/test_aligned_workflow.py)

The benchmark forces a failed linear solve and confirms that the camera, its JVP and its VJP are invalidated. The solver evaluates the finite-segment exponential and its affine source integral by scaling and doubling, with a row-sum norm budget of $2^{20}$ for the dimensionless segment generator. Segment integrals above that budget propagate an invalid state. [Solver reference](../docs/aligned_dipole.md) · [Failure report](results/aligned_cartesian_report.json)

The larger finite-depth cloud uses a smoothly twisting grain frame, a stellar beam, an oblique camera and 32-cell path blocks. At $12^3$ cells and 16 ordinates, the peak mean-extinction depth is 1.49 and the relative equation residual is $1.07\times10^{-12}$. An equivalent padded diffuse path table occupies 6,635,520 bytes. A streamed path block occupies 13,056 bytes. The same forward run estimates 10.82 MB of compiler temporaries and measures 493 MB of peak process RSS including the compiler and JAX runtime. On the $8^3$ grid, the 8-ordinate value-and-gradient call estimates 3.64 MB of temporaries and measures 779 MB peak process RSS. [Storage model](../docs/scattering_scalability.md#streamed-aligned-grain-solve) · [Scaling report](results/aligned_cloud_scaling_report.json)

At fixed $8^3$ spatial resolution, the maximum peak-normalized camera difference across IQUV relative to the 128-ordinate result falls from 15.38% with 8 directions to 0.91% with 32 and 0.70% with 72. The angular energy defect is below $1.2\times10^{-15}$ for all four rules. These differences measure quadrature refinement for this optical model and aperture. Compilation, first execution, warm time and process RSS are recorded separately. [Scaling driver](aligned_cloud_scaling.py) · [Angular refinement and memory results](results/aligned_cloud_scaling_report.json)

```sh
python -m benchmarks.aligned_cartesian --report /tmp/aligned-reference.json
python -m benchmarks.aligned_cloud_scaling --size 12 --polar 2 --azimuth 8 --report /tmp/aligned-cloud-12.json
python -m benchmarks.aligned_cloud_scaling --size 8 --polar 8 --azimuth 16 --report /tmp/aligned-cloud-128.json
python -m benchmarks.aligned_cloud_scaling --size 8 --polar 2 --azimuth 4 --gradient --report /tmp/aligned-gradient.json
```

An $8^3$ CATS crop `34:42, 36:44, 22:30` exercises the same CLI through native scene optics. The supplied grain symmetry axis follows the MHD magnetic field. The prescribed 230 GHz model has peak mean-extinction depth $1.41\times10^{-3}$, relative residual $4.40\times10^{-16}$ and a finite polarized IQUV image. This is an optically thin MHD workflow check. The synthetic clouds provide the finite-depth comparisons. [CATS input construction](#unified-cloud-workflow) · [Aligned-grain tutorial](../docs/tutorials/aligned-dipole.md)

<a id="m22-oh"></a>
### M22 three-dimensional non-local excitation and OH Zeeman spectra

[Walkthrough](../docs/tutorials/oh-nonlocal.md) · [Independent reference](oh_nonlocal_reference.py) · [Report](results/oh_nonlocal_report.json) · [Spectra](results/oh_nonlocal.png) · [Angular refinement](results/oh_nonlocal_angles.json)

**Matched discretization.** Both calculations use the same 2×2×3 synthetic cloud, 12 directions, 81 excitation samples and 51 camera channels. The reference intersects rays with individual voxels, assembles collision and radiation rates and solves all populations together with SciPy. Its camera evaluates absorption and dispersion with `wofz`, projects spherical dipoles and propagates an augmented 5×5 matrix exponential including spontaneous emission in depth order. It subtracts the boundary from the final absolute spectrum. It uses no JAXPolRT paths, populations or camera coefficients. [M20 reference equations](nonlocal_cartesian.py) · [Dipole normalization](polaris_normalization.md) · [Lankhaar & Teague 2023, appendix A](https://doi.org/10.1051/0004-6361/202345840)

The [pinned POLARIS tables](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas) supply the spectroscopy of OH hyperfine transition 3. Equal Landé factors give all components in each magnetic branch the same shift, so the reference directly projects three unit-area branches. The comparison covers two levels, prescribed collisions, unsplit scalar excitation and statistical magnetic sublevel populations. It does not run the POLARIS executable or validate multilevel pumping in real OH.

With JAX 0.12.1 on CPU in FP64, the reference peak optical depth is 2.54048. After 12 iterations the maximum relative balance residual is 1.78×10⁻¹⁴. Across the full volume the maximum absolute fraction difference is 1.07×10⁻¹⁴ and the peak-relative photon occupation error is 8.10×10⁻¹³. Across all four pixels and channels, the largest errors in I, Q, U and V divided by each component's own reference peak are 3.78, 3.09, 2.80 and 3.85 × 10⁻¹² respectively. A separate purely longitudinal case checks that reversing the field preserves I and reverses V. The zero-field run checks that Q, U and V vanish.

**Off-ray response.** Camera pixel (0,0) crosses world column (1,0,z). Multiply the density in world cell (0,0,1) by s and re-solve the cloud. From s = 1 to 1.01, the absolute peak of the change in V is 4.325×10⁻²⁷ W m⁻² Hz⁻¹ sr⁻¹, or 0.01872% of the original V peak. The maximum difference from the independent change spectrum divided by its peak is 1.99×10⁻¹⁰. A forward JVP checks the slope at s = 1. Independent central differences change by 3.02×10⁻⁷ relative when the step falls from 0.002 to 0.001. The JVP differs from the finer result by 1.01×10⁻⁷. Local escape with a fixed one-cell escape length has nonzero V, zero finite change and zero tangent.

The [end-to-end test](../tests/test_oh_nonlocal.py) requires fraction errors at most 10⁻⁸ absolute, each Stokes error at most 10⁻⁷ of its peak, and finite change and tangent errors each at most 10⁻⁵ of their respective peaks. It also checks the absolute, contrast and boundary spectra from the CLI and forces a single iteration to verify that a failed solve writes no product.

**Angular resolution.** Keep the cloud, frequency grids and camera fixed and vary only the excitation directions. For the same pixel compare V, its finite change ΔV and the tangent dV/ds. Each column is the largest absolute difference from the 6144-direction spectrum divided by that quantity’s own absolute peak at 6144 directions. On the last step from 3072 to 6144 directions, ΔV and dV/ds change by 0.089% and 0.089% respectively. The finest rule is a numerical comparison point with remaining discretization error.

| Directions | V difference | ΔV difference | dV/ds difference |
| ---: | ---: | ---: | ---: |
| 12 | 1.145% | 38.957% | 39.010% |
| 48 | 0.271% | 13.554% | 13.563% |
| 96 | 0.400% | 2.133% | 2.152% |
| 192 | 0.025% | 2.415% | 2.417% |
| 384 | 0.021% | 1.195% | 1.198% |
| 768 | 0.013% | 0.757% | 0.756% |
| 1536 | 0.013% | 0.414% | 0.414% |
| 3072 | 0.007% | 0.089% | 0.089% |

With 6144 directions the peak of ΔV is 0.01857% of the original V peak. The 12-direction rule works for a matched implementation check but alters the weak difference spectrum substantially. This experiment leaves spatial and spectral discretization errors untested.

From the repository root with `.[test,prototype]` installed, run the following commands. The longer angular study runs separately.

```sh
python -m benchmarks.oh_nonlocal \
  --report benchmarks/results/local/oh_nonlocal_report.json \
  --arrays benchmarks/results/local/oh_nonlocal.npz
python -m benchmarks.plot_oh_nonlocal \
  --arrays benchmarks/results/local/oh_nonlocal.npz \
  --output benchmarks/results/local/oh_nonlocal.png
python -m benchmarks.oh_nonlocal_angles --report benchmarks/results/local/oh_nonlocal_angles.json
python -m pytest -q tests/test_oh_nonlocal.py
```

<a id="m23-co"></a>

### M23 CO resolution at fixed aperture

[Three-view tutorial](../docs/tutorials/cats-co.md) · [Independent solution](results/cats_co_reference.json) · [Resolution study](results/cats_co_report.json) · [Level maps](results/cats_co_levels.png) · [Spatial maps](results/cats_co_spatial_cats.png) · [Local escape maps](results/cats_co_closure_cats.png) · [Spatial error diagnosis](cats_co_spatial.md) · [Volume quadrature and surface refinement](cats_co_p0.md) · [Surface reference and multilayer grids](cats_co_layers.md) · [Interior layers and gas resolution](cats_co_depth.md) · [Grid size, accuracy and hardware costs](cats_co_scale.md) · [Velocity structure and reference test sizes](cats_co_velocity.md) · [Ordered groups and certified compression](cats_co_groups.md) · [Angular and spatial interaction](cats_co_angular.md) · [General oblique volume quadrature](cats_co_oblique.md) · [Compact oblique chord geometry](cats_co_oblique_compact.md)

**One volume throughout.** The [bundled CATS crop and citations](../examples/data/README.md#cats-cho-eno-crop) specify the Cho-ENO `b1p.1/t_900` snapshot, indices `120:136` on all three axes. We use a 0.125 pc cube with open radiative boundaries, 10 K gas, CO/H₂ = 10⁻⁴ and a prescribed microturbulent standard deviation of 85 m/s. This differs from M20's smaller physical aperture and temperature prescription. The numbers from the two crops cannot measure spatial convergence.

**Independent check at matched discretization.** The [SciPy calculation](cats_co_reference.py) uses the same SI inputs and [pinned gas catalog](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp). It intersects rays with voxel boxes, solves all populations using the [M20 reference equations](nonlocal_cartesian.py) and transports both lines along the three ordered positive coordinate axes. The receding sightlines are −x, −y and −z. This uses the catalog from RADMC-3D without invoking its executable. The 4³ control uses three levels, 4×4 directions, 65 excitation samples and 129 camera channels. Peak optical depths span 19.81–26.52 in CO(1–0) and 35.78–47.57 in CO(2–1). The largest absolute population difference is 1.74×10⁻¹¹. The maximum contrast error over all channels and pixels is 1.14×10⁻¹⁰ of the corresponding line and view peak. Re-solving independently at ±0.2% and ±0.1% abundance perturbations gives two central differences that agree within 1.51×10⁻⁶ relative. The forward tangent differs from the finer result by at most 5.03×10⁻⁷ relative.

**Observable and targets.** Integrate background-subtracted specific intensity over receding velocity in m/s to obtain W. A forward JVP gives dW/ds for a uniform CO abundance multiplier s at s = 1. The [metrics](cats_co_metrics.py) compare each line and view separately on aligned, area-averaged 4×4 pixels. Use the earlier solution for relative changes. The bright mask is fixed by the first map in each series at 1% of that map's absolute peak. Report absolute differences for dark pixels, or null if there are none. The response error is the largest absolute map difference divided by the earlier absolute response peak. For two successive refinements require mean change below 1%, bright pixel P95 below 3% and response change below 3% in every line and view. A failed target stays in the report even when the rate equations converge. These are sensitivity tests for this cloud, with no exact continuum limit assumed.

Each entry is the maximum over both lines and all three views.

| Refinement | Mean change | Bright P95 | Response change |
| --- | ---: | ---: | ---: |
| Levels 3 → 6 | 12.455% | 12.982% | 9.059% |
| Levels 6 → 9 | 9.4e-05% | 0.00012% | 0.00018% |
| Levels 9 → 12 | 1.8e-11% | 2e-11% | 1.2e-11% |
| Directions 16 → 48 | 1.778% | 4.515% | 1.516% |
| Directions 48 → 96 | 2.399% | 3.627% | 2.116% |
| Directions 96 → 192 | 1.312% | 1.984% | 1.643% |
| Directions 192 → 384 | 0.373% | 0.807% | 0.580% |
| Directions 384 → 768 | 0.064% | 0.161% | 0.178% |
| Excitation samples 49 → 97 | 0.00072% | 0.0042% | 0.026% |
| Excitation samples 97 → 193 | 1.9e-07% | 1.6e-06% | 9.2e-06% |
| Camera channels 65 → 129 | 0.00042% | 0.0065% | 0.047% |
| Camera channels 129 → 257 | 1.5e-08% | 7.7e-08% | 1.3e-06% |
| CATS 4³ → 8³ | 9.878% | 17.310% | 23.011% |
| CATS 8³ → 16³ | 6.642% | 9.706% | 10.654% |
| Smooth 4³ → 8³ | 5.254% | 7.213% | 6.811% |
| Smooth 8³ → 16³ | 4.250% | 4.825% | 10.213% |

**Interpretation.** At 4³, changing from three to six levels raises mean CO(2–1) W by 12.20–12.45% across the three views. Six to nine changes it by less than 0.0001%. Only the two common lines are compared. From 96 to 192 directions the mean still changes by 1.31%. The two subsequent steps to 384 and 768 meet all three targets. For quantitative comparisons on this 4³ model start with six levels, 384 directions, 97 excitation samples and 129 camera channels. Repeat the refinement for a new cloud. The example uses 96 directions for a quick demonstration. Use the independent control to test the implementation and the refinement report to select a starting resolution. In particular a resolved velocity integral does not guarantee a resolved line shape.

**Spatial limits.** The [scene generator](../examples/cats_co_scene.py) preserves mass, momentum and the three mass-weighted diagonal second velocity moments. It treats the unresolved dispersions as Gaussian and discards cross-covariances and subcell ordering. The smooth control integrates exact cell moments of a fixed field on coordinates rᵢ in [−1,1], with ρ/ρ₀ = ∏ᵢ(1 + aᵢrᵢ), a = (0.35, −0.25, 0.20) and vᵢ = gᵢrᵢ for g = (160, −100, 200) m/s. Spatial runs hold six levels, 16 directions and 65 excitation samples fixed for both clouds. This isolates spatial sensitivity at a coarse angular rule. Both clouds fail the two-step spatial criterion. The maximum mean change for CATS is still 6.64% from 8³ to 16³. The latter is the native grid of this crop. This measures the effect of coarsening and leaves spatial convergence unresolved. A finer physical simulation of the same volume would supply new information. Interpolating these cells cannot restore missing structure.

**Local escape comparison.** Fix the escape length at the box side. For the local rates the unresolved variance is the mean of the three diagonal entries. Non-local rays and both cameras use the directionally projected variance. Against six levels and 96 directions on the 4³ grid, local escape increases mean CO(2–1) W by 28.66–30.53%. Compared to 768 directions for the same base cloud, local escape is still higher by 29.84–31.68%. The changes are 52.70–55.86% at CO/H₂ = 10⁻⁵ and 52.23–58.29% in a separate 20 K case with half density and resolved velocities and subcell dispersions scaled by 0.75 at fixed microturbulent width. The latter changes several inputs together. These figures apply only to the stated closure, aperture and resolution.

**Reproduction.** Follow the tutorial to prepare `build/cats_co/cloud.npz` and verify the catalog checksum. Install `.[test,prototype]`. The self-contained [thermal test](../tests/test_cats_co.py) uses an illustrative two-level catalog and a matching Planck bath. The commands below also exercise the full nonuniform control and the refinement series. To restrict the longer last command, append e.g. `--series levels camera`. The NPZ maps have axes (view, transition, camera x, camera y). Keys end in `_w` and `_dw` for W and its abundance response.

```sh
python -m pytest -q tests/test_cats_co.py
jaxpolrt forward --config examples/cats_co.toml \
  --set lines.co.levels=3 --set lines.co.nonlocal_excitation.channels=65 \
  --set lines.co.nonlocal_excitation.polar_order=4 \
  --set lines.co.nonlocal_excitation.azimuth_count=4 \
  --set 'run.output="../build/cats_co/anchor.npz"'
python -m benchmarks.cats_co_reference --co-catalog build/cats_co/molecule_co.inp \
  --products build/cats_co/anchor.npz --response \
  --report benchmarks/results/local/cats_co_reference.json
python -m benchmarks.cats_co --output-dir benchmarks/results/local/cats-co
```

Track spatial, angular and spectral convergence, working memory and time at matched accuracy across these milestones. Use ray or channel blocks as needed and compare tiled and untiled results. GPU measurements at the same error tolerance are a separate engineering result. Expand the supported grids or scattering models when they change an observable the project needs. [RADMC-3D capabilities](https://www.ita.uni-heidelberg.de/~dullemond/software/radmc-3d/manual_radmc3d/introduction.html) · [POLARIS capabilities](https://github.com/polaris-MCRT/POLARIS#readme)

Magnetic-field measurability can be studied in the forward model. Perturb the field in selected density, depth or velocity ranges and measure the changes in native signed Stokes V and dust Q/U. Compare the resulting response with the simulation field and geometric cancellation across views. [Original science objective](#evidence-still-needed-for-the-original-science-objective)
