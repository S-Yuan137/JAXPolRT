# JAXPolRT milestones

The prototype target is a reproducible CATS example with finite-depth dust IQU images, a weak Zeeman IV cube and a gradient-based parameter fit. The dust comparison uses official RADMC-3D, and the fit uses external mock data. [CATS Cho-ENO](https://www.mhdturbulence.com/cho) · [RADMC-3D revision](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)

| Milestone | Acceptance check | Status |
| --- | --- | --- |
| M0 · Full-Stokes transport | Exact homogeneous and dichroic slabs, noncommuting layer order, basis rotations, JAX derivative checks. | Complete on JAX 0.12.1. |
| M1 · CATS ingest and thin physics | Hash the original FITS, reproduce the 16³ crop, compare dust with RADMC-3D and weak Zeeman with finite splitting. | Complete. The thin fixture and extraction script are in `benchmarks/`. |
| M2 · Finite-depth continuum example | For prescribed cell temperatures and grain alignment, compare every 450 and 850 µm IQU pixel with RADMC-3D. Require a peak-normalized error below 0.03% and a 450 µm maximum optical depth between 0.7 and 1.3. | Complete. Maximum optical depths were 0.996 and 0.338. The largest IQU difference was 0.0187%. |
| M3 · Controlled joint inversion | Fit independent dust and line mock data to recover density and field scales within 0.5% and sky-plane rotation within 0.2°. Require the local residual Jacobian to gain rank from 2 to 3 when adding Zeeman IV. | Complete. All three parameters passed tolerance. The directional Jacobian error against central differences was $4.21\times10^{-11}$. |
| M4 · Literature transport cases | Reproduce the Kratos-polrad dichroic slab through $\tau=30$, the full IQUV exact modes in Appendix A, and the weak-coupling twisted slab. | Complete. The slab polarization error was $4.29\times10^{-13}$, and the twisted slab agreed with the first-order approximation to $7.16\times10^{-5}$ at the chosen coupling. |
| M5 · Scattering benchmark | Recover the inclination trend of single Rayleigh scattering in Kratos-polrad §3.1, Eq. (13), with absolute polarization-fraction error below 0.01. Then compare scattered plus thermal Stokes maps for the Gaussian dust cylinder at matched opacities and boundaries. | Planned. |
| M6 · Observation and spectroscopic benchmarks | Include beam and channel response, test recovery under seeded noise, then validate a finite-depth split-line model with matched excitation, component strengths and Stokes V convention in POLARIS. | Planned. |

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
