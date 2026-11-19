# JAXPolRT milestones

The prototype provides CATS examples for finite-depth continuum IQU, finite-depth Zeeman IQUV and a controlled gradient-based fit. The continuum comparison uses official RADMC-3D. The fit uses independently generated continuum and weak Zeeman mock data. [CATS Cho-ENO](https://www.mhdturbulence.com/cho) · [RADMC-3D revision](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

| Milestone | Acceptance check | Status |
| --- | --- | --- |
| M0 · Full-Stokes transport | Exact homogeneous and dichroic slabs, noncommuting layer order, basis rotations, JAX derivative checks. | Complete on JAX 0.12.1. |
| M1 · CATS ingest and thin physics | Hash the original FITS, reproduce the 16³ crop, compare dust with RADMC-3D and weak Zeeman with finite splitting. | Complete. The thin fixture and extraction script are in `benchmarks/`. |
| M2 · Finite-depth continuum example | For prescribed cell temperatures and grain alignment, compare every 450 and 850 µm IQU pixel with RADMC-3D. Require a peak-normalized error below 0.03% and a 450 µm maximum optical depth between 0.7 and 1.3. | Complete. Maximum optical depths were 0.996 and 0.338. The largest IQU difference was 0.0187%. |
| M3 · Controlled joint inversion | Fit independent dust and line mock data to recover density and field scales within 0.5% and sky-plane rotation within 0.2°. Require the local residual Jacobian to gain rank from 2 to 3 when adding Zeeman IV. | Complete. All three parameters passed tolerance. The directional Jacobian error against central differences was $4.21\times10^{-11}$. |
| M4 · Literature transport cases | Reproduce the Kratos-polrad dichroic slab through $\tau=30$, the full IQUV exact modes in Appendix A, and the weak-coupling twisted slab. | Complete. The slab polarization error was $4.29\times10^{-13}$, and the twisted slab agreed with the first-order approximation to $7.16\times10^{-5}$ at the chosen coupling. |
| M5 · Prescribed Rayleigh source | Recover the inclination trend of Kratos-polrad Eq. (13) within 0.01 in polarization fraction. Check a uniform slab with total extinction and prescribed scattering and thermal sources. | Complete. Maximum $Q/I$ difference was $8.33\times10^{-17}$. The slab agreed to $3.33\times10^{-16}$ in the chosen intensity units. |
| M6 · Finite-depth Zeeman | Check CATS IQUV at peak scalar optical depths 0.001, 1 and 5 against independent integration. Confirm a cold foreground dip and transport gradients. Compare a matched longitudinal LTE slab with POLARIS. | Complete. The CATS ray error is below $1.75\times10^{-12}$ and the raw POLARIS Stokes V difference is $1.17\times10^{-5}$, peak normalized. |
| M7 · Scattered plus thermal images | Solve the incident angular field and benchmark the Gaussian dust cylinder of Kratos-polrad §3.1 at matched opacities and boundaries. | Planned. |
| M8 · Observation-aware inversion | Include beam and channel response and test finite-depth parameter recovery under seeded noise. | Planned. |

## CATS example configuration

The benchmark uses the same $16^3$ density, velocity and magnetic-field arrays as M1. The opacity is deliberately scaled to bring the 450 µm band near unit optical depth. Dust temperature varies from 13.7 to 25.9 K, with the hotter layers on the far side. Grain alignment varies with density. Each image pixel traces one column along $+z$. The weak-field line uses an illustrative Gaussian profile, and its largest split is 0.0275 line widths.

The mock data are the RADMC-3D IQU images and independent, finite-split NumPy IV spectra. The fitted parameters are a global density multiplier, a rotation of the prescribed field in the sky plane, and a global field-strength multiplier. Residuals use each band's or line component's peak magnitude and are weighted by the sample counts of the dust and line blocks. The inference fixes the temperature, alignment, velocity and field geometry apart from these three transformations. It uses noiseless observables and known opacities. The rank result is local to this setup.

The basic optically thin formula overestimates the 450 µm intensity by up to 72.5% of the reference peak. Reversing the layers changes the 450 µm intensity by 18.1%. These comparisons verify that the example exercises radiative transfer through spatially varying material at appreciable depth. [Numerical report](prototype_report.json) · [Diagnostic figure](prototype_diagnostics.png)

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

The first-order approximation differs from the computed line intensity by 0.049% at $\tau_I=0.001$, 48.8% at $\tau_I=1$ and 287% at $\tau_I=5$, each normalized to the peak of the finite-depth result for that case. Reversing the cells at $\tau_I=5$ changes I by up to 73.7%. The diagnostic figure overlays independent SciPy DOP853 Stokes I and V spectra for the plotted CATS ray at all three depths. The AD directional derivative for the opacity and magnetic-field scales at that depth agrees with central differences to $1.19\times10^{-10}$ relative. [Report](zeeman_depth_report.json) · [Diagnostic figure](zeeman_depth_diagnostics.png)

A static two-layer slab with the cold layer in front shows a 50.7% line-center dip relative to its peak. Reversing the layers moves the line peak back to the center. The independent circular eigenmodes agree to $7.09\times10^{-15}$ of the relevant Stokes peak.

### Longitudinal H I comparison with POLARIS

The official POLARIS 4.13.02 executable renders a uniform 80 K LTE octree with the shipped H I 21 cm gas and Zeeman catalogs. The Gaussian standard deviation comes from the thermal velocity. The Doppler-normalized Zeeman shift is 1.09, and the peak individual circular-mode optical depth is 3.59. A longitudinal field and zero-amplitude background leave Q and U zero, so the circular modes can also be checked independently using SciPy Voigt profiles. The Voigt damping parameter is $1.49\times10^{-13}$ in this setup. The benchmark chooses the signed coefficient to match POLARIS's Stokes V convention, and runs both field polarities.

The raw peak-normalized JAXPolRT differences in I and V are $6.15\times10^{-6}$ and $1.17\times10^{-5}$. POLARIS uses a line-center source intensity and catalog energy. Matching those values for comparison gives errors of $1.93\times10^{-7}$ and $2.39\times10^{-7}$. Reversing the field preserves I and reverses V. [Raw spectra and residuals](polaris_zeeman_diagnostics.png) · [Numerical report](polaris_zeeman_report.json) · [Verified POLARIS revision](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24)
