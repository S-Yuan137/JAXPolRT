# Molecular lines and excitation

English · [简体中文](excitation.zh-CN.md)

## From populations to a spectrum

Let $n_l,n_u$ be level number densities, $r=g_u/g_l$ the weight ratio and $\nu_0$ the transition frequency. Integrate a unit-area line profile over frequency and eliminate $B_{ul}$ and $B_{lu}$ with the Einstein relations. The unsplit line coefficients become

$$
\int\alpha_\nu\,d\nu=\frac{A_{ul}c^2}{8\pi\nu_0^2}(r n_l-n_u),
\qquad
\int j_\nu\,d\nu=\frac{h\nu_0 A_{ul}}{4\pi}n_u.
$$

`population_line_coefficients` uses these signed expressions. In LTE, `lte_line_integrated_extinction` normalizes Boltzmann weights over the supplied levels and evaluates the population difference as $r n_l[-\operatorname{expm1}(-h\nu_0/k_BT)]$. The spectroscopic frequency preserves small gaps when level energies are rounded. The Gaussian standard deviation $\sigma_\nu$ used by `gaussian_doppler_offsets` equals the paper's $1/e$ half-width divided by $\sqrt{2}$. [van der Tak et al. 2007, Eqs. 7–11](https://arxiv.org/pdf/0704.0155#page=3) · [Line coefficients and profiles](../../jaxpolrt/molecular.py) · [Two-level and Gaussian wing checks](../../tests/test_molecular.py)

## Rates and local closure

Steady populations satisfy $\sum_{j\ne i}(f_j P_{ji}-f_i P_{ij})=0$ and $\sum_i f_i=1$ in occupied cells. For collider species $p$, `downward_collision_rates` uses $C_{ul}=\sum_p n_p k^{(p)}_{ul}(T)$, with linear interpolation and constant endpoint continuation. Check that the temperature lies within the tabulated range. Upward rates use $C_{lu}=r C_{ul}\exp[-(E_u-E_l)/(k_BT)]$ with catalog energies. [van der Tak et al. 2007, Eqs. 4, 6 and 12–15](https://doi.org/10.1051/0004-6361:20066820) · [Rate construction](../../jaxpolrt/excitation.py)

`solve_escape_probability` uses a prescribed coherent length $L$, column $N=n_{\rm mol}L$ and velocity standard deviation $\sigma_v$. In these units the line-centre depth and escape factor are

$$
\tau_0=\frac{A_{ul} c^3 N}{8\pi\nu_0^3\sqrt{2\pi}\,\sigma_v}(r f_l-f_u),
\qquad
\beta=\frac{1-e^{-\tau_0}}{\tau_0}.
$$

This pairs the LVG form of Eq. 18 with the finite column of Eq. 21, using $\mathrm{FWHM}=\sqrt{8\ln 2}\,\sigma_v$. JAXPolRT takes $L$ as input independently of the camera ray length. For incident photon occupation $n_{\rm bg}$ the effective downward and upward radiative rates are $\beta A_{ul}(1+n_{\rm bg})$ and $\beta r A_{ul}n_{\rm bg}$. This local approximation omits exchange of line photons between cells. [van der Tak et al. 2007, Eqs. 17–21](https://arxiv.org/pdf/0704.0155#page=4) · [CATS CO and escape-length sensitivity](../../benchmarks/co_nonlte.py) · [Independent local solution](../../benchmarks/co_reference.py)

## Non-local transport and differentiation

`solve_nonlocal_slab` and `solve_nonlocal_cartesian` apply diagonal accelerated Lambda iteration to scalar lines with complete redistribution. Each update handles the contribution from the emitting cell analytically and uses incident radiation propagated from the other cells. JAXPolRT integrates each constant segment along slab rays or central voxel chords. The factor $(1-e^{-\tau})/\tau$ here is the exact mean transmission along a segment at a given frequency and direction. The three-dimensional central chord samples one impact parameter per direction. [Rybicki & Hummer 1991, Eq. 1.2 and multilevel method](https://articles.adsabs.harvard.edu/pdf/1991A%26A...245..171R) · [Slab](../../jaxpolrt/nonlocal_excitation.py) · [Cartesian solver](../../jaxpolrt/nonlocal_cartesian.py) · [Chord integration](../../jaxpolrt/nonlocal_transport.py) · [Derivation](../nonlocal_cartesian.md#radiation-and-statistical-equilibrium)

At convergence the tangent solves $F_f\dot f=-F_\theta\dot\theta$ for the normalized rate residual $F$. The adjoint uses the transpose. The non-local solvers apply matrix-free GMRES and check the two linear residuals separately. Independent SciPy roots test the coupled excitation in a project-defined nine-layer CO slab and a $2\times2\times3$ cloud with velocity gradients. [Saad & Schultz 1986, GMRES](https://doi.org/10.1137/0907058) · [JAX implicit root derivatives](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_root.html) · [Slab benchmark](../../benchmarks/nonlocal_co.py) · [Cartesian benchmark](../../benchmarks/nonlocal_cartesian.py)

## Which collision data were used?

The LAMDA loader converts rate coefficients from cm³/s to m³/s. Match both the file hash and the collider mixture when reproducing a comparison. [Schöier et al. 2005, LAMDA](https://doi.org/10.1051/0004-6361:20041729) · [Catalog reader](../../jaxpolrt/catalogs.py)

| Case | Rate provenance and scope |
| --- | --- |
| CO local, slab and Cartesian benchmarks | The RADMC-3D file identifies para- and ortho-H₂ tables from Flower and Wernli et al. with extrapolation. SHA-256 starts with `dff14afbae7e`. [Pinned CO file](https://github.com/dullemond/radmc3d-2.0/blob/669afb6063f8052c9d0f8a95e590a96afc3563a5/examples/run_lines_lte_3d_1/molecule_co.inp#L95) · [Flower 2001](https://doi.org/10.1088/0953-4075/34/13/315) · [Wernli et al. 2006](https://doi.org/10.1051/0004-6361:20053919) |
| CO checks of LOC's collision reader and thermal equilibrium | The public LAMDA file used for these tests has SHA-256 prefix `04911ae0eda8` and Yang et al. rates for both H₂ partners. [CO data](https://home.strw.leidenuniv.nl/~moldata/CO.html) · [Yang et al. 2010](https://doi.org/10.1088/0004-637X/718/2/1062) · [Full hashes and checks](../../benchmarks/results/loc_reference_checks_report.json) |
| OH pumped by a prescribed continuum | The eight-level benchmark uses the POLARIS hyperfine file. Its headers also credit private communication from Offer, so the file is essential to reproduce the tables. [Pinned OH file](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs.dat#L133) · [Offer et al. 1994](https://doi.org/10.1063/1.466950) · [Illuminated OH benchmark](../../benchmarks/nonlte_oh_illumination.py) |

The LOC replay uses populations captured at camera hand-off. Matching integer channel shifts, width tables and truncation tests the camera at fixed populations. Coupled three-dimensional excitation is checked separately by the independent Cartesian root above. [Juvela 2020, LOC](https://doi.org/10.1051/0004-6361/202039456) · [Pinned snapshot logic](https://github.com/mjuvela/LOC/blob/4fec8e76f0545ad14ec7760c4c1494e27e20d948/LOC_OT.py#L3653-L3669) · [CO–LOC audit](../../benchmarks/scientific_review.md#co-loc-reference-audit)
