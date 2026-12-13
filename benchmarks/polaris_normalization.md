# POLARIS Zeeman normalization audit

English · [简体中文](polaris_normalization.zh-CN.md)

The OH 1665 and 1667 MHz lines at identical molecular columns expose a normalization discrepancy in the LTE camera at POLARIS revision `03280f5a555952bd5c6c3dcd7c881454ed637c24`. Its scalar path agrees with the scalar Einstein-A opacity. Passing the Zeeman catalog doubles the frequency-integrated Stokes I optical depth. This holds at zero field and for a finite inclined field, in optically thin and optically thick columns. [Audit driver](polaris_normalization_audit.py) · [Pinned POLARIS source](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24)

## Einstein-A and dipole normalization

Let $I_\nu$ be total Stokes I and let $J_\nu=(4\pi)^{-1}\int I_\nu\,d\Omega$. The Einstein B convention for $J_\nu$ is $A_{ul}/B_{ul}=2h\nu_0^3/c^2$ and $g_l B_{lu}=g_u B_{ul}$. For a frequency profile with $\int\phi_\nu d\nu=1$, the emissivity is $(h\nu_0/4\pi)n_u A_{ul}\phi_\nu$ and the integrated absorption coefficient is

$$
K_0=\frac{h\nu_0}{4\pi}(n_l B_{lu}-n_u B_{ul})
   =\frac{A_{ul}\lambda_0^2}{8\pi}\left(\frac{g_u}{g_l}n_l-n_u\right).
$$

With statistical populations over magnetic sublevels, the dipole strength of a component $q=m_u-m_l$ is proportional to $|\langle J_l m_l;1q\mid J_um_u\rangle|^2/g_u$. Summing over $m_l,q$ for each fixed $m_u$ gives $1/g_u$. The isotropic trace over sublevels gives equal total strengths $1/3$ for $q=0,+1,-1$. The total Einstein A is therefore recovered when all components are summed. The same components weight absorption because $n_{u,m_u}=n_u/g_u$ and $n_{l,m_l}=n_l/g_l$.

For the equal-angular-momentum OH main lines, $J_u=J_l=J$, the normalized component strengths are $m_u^2/[g_u J(J+1)]$ for $q=0$ and $[J(J+1)-m_u m_l]/[2g_u J(J+1)]$ for $q=\pm1$. Direct evaluation agrees with the pinned OH weights after converting their storage convention, which sums to 1 for $\pi$ and $1/2$ for each $\sigma$. The stored values are multiplied by $1/3$ and $2/3$, respectively, to recover the normalized dipole strengths. [Pinned OH Zeeman catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/oh%40hfs_zeeman.dat)

Projecting the dipole onto the sky gives intensity weights $1-\mu^2$ for $\pi$ and $(1+\mu^2)/2$ for either circular dipole, with $\mu=\cos\theta$. Both average to $2/3$ over solid angle. Multiplying by $3/2$ makes the directional weights have unit solid-angle mean. Write $\Phi_q$ for the frequency profile averaged within group $q$, so that each $\int\Phi_q d\nu=1$. The physical Stokes I absorption is

$$
K_{II}(\nu)=K_0\left[\tfrac{1}{2}(1-\mu^2)\Phi_0+
          \tfrac{1}{4}(1+\mu^2)(\Phi_{+1}+\Phi_{-1})\right].
$$

The integral is $K_0$ at every inclination. With no splitting, the three profiles coincide and the polarization cancels. Along the field, the two circular eigenmode absorption coefficients are $K_0\Phi_{+1}$ and $K_0\Phi_{-1}$. Their arithmetic mean acts on unpolarized Stokes I to first order in path length. These identities follow using the Stokes convention $I=I_R+I_L$. [JAXPolRT scalar coefficients](../jaxpolrt/molecular.py) · [JAXPolRT Zeeman projection](../jaxpolrt/anomalous.py)

## Source of the factor of two

1. The POLARIS scalar path reads $A$ from the gas catalog and constructs $B_{ul}=Ac^2/(2h\nu_0^3)$ and $B_{lu}=(g_u/g_l)B_{ul}$. Its velocity-normalized Gaussian and factor $hc/(4\pi)$ are equivalent to a frequency-normalized profile and $h\nu_0/(4\pi)$ because $\phi_\nu=(c/\nu_0)\phi_v$. [Einstein coefficients](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1316-L1338) · [Scalar transfer](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L994-L1014) · [Scalar profile](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L2399-L2425)
2. In the split path, the catalog conversion gives branch sums $(1/3,1/3,1/3)$. The multipliers that redistribute the Einstein coefficients over the resolved upper and lower levels cancel the equal-LTE-population factors for these OH transitions. [Catalog conversion and sublevel Einstein coefficients](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1724-L1773) · [LTE populations](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L60-L84)
3. The split camera applies $3$ to the $\pi$ extinction/emission matrix and $3/2$ to either $\sigma$ matrix before multiplication by $1-\mu^2$ and $1+\mu^2$, respectively. This gives directional factors $3(1-\mu^2)$ and $(3/2)(1+\mu^2)$, both with solid-angle mean **2**. The weighted group sum for coincident components is $(1-\mu^2)+(1+\mu^2)=2$. The Voigt real profile integrates to unity even with finite damping. The source-level prediction for both $K_{II}$ and $j_I$ in the unsplit LTE limit is thus twice the scalar value. The abundance and the molecular column are identical. [Split transfer multipliers](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1083-L1147) · [Angular propagation matrices](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/MathFunctions.cpp#L1182-L1250)

The pinned POLARIS radiation-field accumulation used for excitation already writes the unit-solid-angle-mean factors $3/2$ and $3/4$. This identifies the additional factor in the camera extinction/emission path and leaves the audit of its excitation rates separate. [Radiation-field weighting](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1877-L1893)

## Executable audit on identical columns

The audit uses two uniform 10 K columns of length $10^{14}$ and $10^{18}$ m, each with $n_{\rm H_2}=10^8\,\mathrm{m^{-3}}$, OH abundance $3\times10^{-7}$, a microturbulent Gaussian standard deviation of 70 m/s, 65 channels spanning $\pm1600$ m/s, and a 2.725 K background. Each column is rendered with the raw scalar and raw Zeeman executables, with zero field and with $\mathbf B=(3,2,2)\times10^{-8}\,\mathrm{T}$ for split transfer. JAXPolRT uses the same molecular column and its standard Einstein A transfer coefficients. The vendor's stored abundance has float32 precision in all comparisons. [Audit driver](polaris_normalization_audit.py)

| Line | Thin POLARIS scalar peak $\tau$ | Thick POLARIS scalar peak $\tau$ | Thick POLARIS split peak $\tau$, zero field | Largest absolute error of split/scalar integrated ratio from 2 |
| --- | ---: | ---: | ---: | ---: |
| OH 1665 MHz | $2.9774\times10^{-4}$ | 2.9774 | 5.9548 | $8.51\times10^{-12}$ |
| OH 1667 MHz | $5.3583\times10^{-4}$ | 5.3583 | 10.7165 | $1.89\times10^{-11}$ |

The raw scalar-area values agree with the independent Einstein-A calculation using the vendor's catalog Boltzmann gap to $5.45\times10^{-11}$ relative. The JAXPolRT areas use the rest frequency for stimulated emission. Comparing them directly with the catalog-gap scalar areas gives relative differences up to $8.63\times10^{-4}$. This separate small discrepancy follows from the rounded tabulated energy gaps. The raw equal-column POLARIS Zeeman comparison fails the absolute physical-opacity equality. In a homogeneous zero-field slab with the same incoming intensity and source function, doubling $\tau$ changes the ratio of emergent contrasts to $1+e^{-\tau}$. Saturation can therefore hide the discrepancy in bright channels.

```sh
python benchmarks/polaris_normalization_audit.py \
  --polaris /path/to/polaris \
  --gas '/path/to/POLARIS/input/gas/oh@hfs.dat' \
  --zeeman '/path/to/POLARIS/input/gas/oh@hfs_zeeman.dat' \
  --workdir /tmp/jaxpolrt-normalization
```

## CN and OH branch audit

The [branch audit](polaris_branch_audit.py) checks both OH main lines and all seven entries in the pinned [CN Zeeman catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/cn_zeeman.dat). It reconstructs each strength from angular momentum addition. In the product basis $|F_l m_l\rangle |1q\rangle$ we form $\mathbf F=\mathbf F_l+\mathbf S$ with the second term denoting the spin-1 angular momentum. The projector onto $F_u$ is

$$
P_{F_u}=\prod_{F\ne F_u}
\frac{\mathbf F^2-F(F+1)\mathbb I}{F_u(F_u+1)-F(F+1)} .
$$

The allowed $F$ range from $|F_l-1|$ to $F_l+1$. Each diagonal element divided by $2F_u+1$ gives the absolute dipole fraction. Multiplying it by three gives a within-branch weight for comparison to JAXPolRT. The calculation uses the tabulated multiplicities and statistical sublevel populations. It requires no tabulated strengths. [DLMF §34.1](https://dlmf.nist.gov/34.1) · [Lankhaar & Teague 2023, Appendix A](https://doi.org/10.1051/0004-6361/202345840)

Write $p$ for the sum of the raw $\pi$ entries and $s$ for both raw $\sigma$ sums combined. With the field in the camera $xz$ plane, the pinned split camera predicts the following frequency-integrated ratios to the scalar Einstein values

$$
R_{K_I}=R_{j_I}=p(1-\mu^2)+s(1+\mu^2),\qquad
R_{j_Q}=(p-s)(1-\mu^2).
$$

Here $R_{j_Q}$ uses scalar $j_I$ in the denominator. At exactly zero field the [angle routine](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/Vector3D.cpp#L410-L429) returns zero inclination, giving $\mu^2=1$.

| Lines | Raw $(p,s)$ | Longitudinal $R_{K_I}$ | Oblique $R_{K_I}$ at $\mu=0.8$ | Transverse $R_{K_I}$ | Transverse $R_{j_Q}/R_{j_I}$ |
| --- | --- | --- | --- | --- | --- |
| OH 2, 3 and CN 11, 12, 14, 15 | $(1,1)$ | 2 | 2 | 2 | 0 |
| CN 13, 16, 17 | $(2,1)$ | 2 | 2.36 | 3 | $1/3$ |

For CN 13, 16 and 17 the transverse emission ratio persists at $B_x=10^{-13}$ T, then drops to zero at exactly zero field. A common opacity rescaling would leave that polarization and the angle dependence intact. The raw same-column comparison fails. JAXPolRT normalizes each branch separately. Its weights agree with the independent projector to within $6.67\times10^{-16}$ for all nine lines. The audit leaves the original catalogs and physical column densities unchanged.

### Inputs and finite-depth checks

Each uniform 10 K slab uses a dark boundary, 70 m/s turbulent standard deviation and 65 channels over $\pm1600$ m/s. The pairs of H₂ density in m⁻³ and molecular abundance are $(10^8,3\times10^{-7})$ for OH and $(10^9,10^{-8})$ for CN. The audit treats every line in isolation under statistical magnetic populations. It leaves sublevel alignment and line overlap outside this comparison. The populations use the catalog energy gaps for both solvers, with each solver’s physical constants and the octree’s stored abundance. The oblique prediction uses the field components stored as FP32 by the octree, which shift the ratio 2.36 by about $1.4\times10^{-8}$. This exercises the prescribed-population interface. The separate rest-frequency LTE comparison above retains its original energy-gap discrepancy.

* **Integrated coefficients.** Two POLARIS columns with lengths $L=10^{12}$ m and $2L$ give the emission estimate $2S(L)/L-S(2L)/(2L)$ for emergent Stokes $S$, canceling the first attenuation correction. The opacity uses the reported optical depth at $2L$. The zero, transverse, longitudinal and inclined cases agree with the source predictions to $2.53\times10^{-9}$ in scalar units. On the same frequency grids JAXPolRT’s integrated first row of $K$ and emission vector differ from their scalar Einstein values times $(1,0,0,0)$ by at most $1.01\times10^{-12}$ in scalar units. Their directional derivatives along $(6,0,8)$ nT are bounded by $2.05\times10^{-17}$.
* **Finite-depth POLARIS transfer.** At $10^{18}$ m the scalar peak optical depths range from 2.98 to 40.41. For a transverse field approaching zero, the linear modes $I+Q$ and $I-Q$ have depths $2p\tau$ and $2s\tau$ for measured scalar depth $\tau$. They emerge in proportion to $1-e^{-2p\tau}$ and $1-e^{-2s\tau}$. The maximum absolute error in $Q/I$ at $10^{-13}$ T is $2.62\times10^{-8}$ for $\tau\ge0.01$. The cutoff avoids dividing by very faint wing intensities in this check. All channels enter the integrated test. Saturation reduces line-center $Q/I$ below $3.3\times10^{-11}$ even for CN 13, 16 and 17, so the core alone could conceal the discrepancy.
* **Finite-depth JAXPolRT transfer.** At the same length the two circular modes emerge as $(j_0/K_0)(1-e^{-\tau_\pm})$. Their profiles use the independently reconstructed weights, the catalog Landé factors and SciPy [wofz](https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.wofz.html). The analytic derivative uses $w'(z)=-2zw(z)+2i/\sqrt{\pi}$ and $\partial_B(1-e^{-\tau})=e^{-\tau}\partial_B\tau$. The camera field $B_z=-B_{\rm los}$ is zero and both signs of 30 nT for OH or 3 µT for CN. Maximum errors are bounded by $9.69\times10^{-12}$ for Stokes, $3.56\times10^{-11}$ for $\partial V/\partial B_z$ and $9.97\times10^{-13}$ for the adjoint projected onto that analytic response. Spectral errors use each line’s corresponding component peak, with peak I for identically zero Q and U. Derivatives use each line and field’s derivative peak. The adjoint contracts lines and channels at each field. [DLMF §7.10](https://dlmf.nist.gov/7.10)

Run with the pinned checkout and a binary built from it. The driver verifies the four input catalogs against the commit, records their hashes and the binary hash, and writes the [report](results/polaris_branch_report.json) under the requested directory. The 28 POLARIS invocations leave their inputs and outputs there. `--strict` checks JAXPolRT against the physical calculations and POLARIS against the predictions of its source. The report records `raw_split_matches_scalar_area` separately as false.

```sh
python benchmarks/polaris_branch_audit.py --strict \
  --source /path/to/POLARIS --polaris /path/to/polaris \
  --workdir benchmarks/results/local/polaris-branches
```

## Scope of the longitudinal comparisons

The historical OH report's same-column run preserves this failed absolute comparison. Its convention-matched overlay doubles the optical-depth coefficient and aligns the catalog gap, source and sign conventions to reproduce the pinned camera. The historical H I report labels an intensity comparison “raw” after supplying twice the catalog's unsplit opacity to JAXPolRT in both of its intensity comparisons. It checks the split shape and transfer given that coefficient. [Historical OH raw and matched calculations](polaris_oh_reference.py) · [Historical H I prescribed opacity](polaris_zeeman.py)

## H I statistical weights at fixed column

The hyperfine levels $F_l=0$ and $F_u=1$ have physical statistical weights $(g_l,g_u)=(1,3)$ from $g=2F+1$. The pinned gas catalog sets $(3,3)$, while the Zeeman catalog resolves one lower and three upper sublevels. For $r=e^{-\Delta E/(kT)}$, the physical population factor in the Einstein opacity is $3(1-r)/(1+3r)$. The scalar catalog gives $(1-r)/(1+r)$. In the pinned split LTE solver the lower level retains its catalog weight of 3 because it has one sublevel. Its population is $3/Z$ and each upper sublevel's population is $r/Z$, with $Z=3+3r$. Each resolved transition has $B_{lu}=B_{ul}^{\rm major}/3$ and $B_{ul}=B_{ul}^{\rm major}$. Its net occupation factor is $(1-r)/Z$. The three branches and the camera's factor 2 give $2(1-r)/(1+r)$ for the integrated split opacity. At a common energy gap, the vendor split-to-physical area ratio is $2(1+3r)/[3(1+r)]$. [H I gas catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/h1.dat) · [H I splitting catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/h1_zeeman.dat) · [LTE population weights](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L60-L82) · [Split Einstein coefficients](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1724-L1773)

At 80 K and column $8\times10^{24}\,\mathrm{m^{-2}}$, the pinned executable gives 0.666525 times the physical integrated opacity in scalar mode and 1.333050 in both zero-field and finite-field split mode, with the small catalog/rest-frequency gap difference included. The measured area agrees with each source prediction within $2.14\times10^{-10}$ relative. At the physical same-column opacity, the JAXPolRT Stokes I and V spectra differ from raw POLARIS by 10.2% and 11.7% of the corresponding peaks. The weight of 3 is present in the first public snapshot of the catalog after the repository migration in 2018. Its original rationale remains unverified. [First public catalog snapshot](https://github.com/polaris-MCRT/POLARIS/blob/e82fec04a48c2799f89c894138981e0e337402f1/input/gas/h1.dat) · [H I catalog auditing code](polaris_zeeman.py) · [H I catalog report](results/polaris_hi_catalog_report.json)

```bash
python benchmarks/polaris_zeeman.py \
  --polaris /path/to/polaris \
  --gas /path/to/POLARIS/input/gas/h1.dat \
  --zeeman /path/to/POLARIS/input/gas/h1_zeeman.dat \
  --workdir /tmp/jaxpolrt-polaris-hi-catalog --catalog-audit
```

## Oblique dispersion and Stokes conventions

Define the physical complex profile by projecting the spherical dipole coherencies, with the positive-frequency field convention $e^{i(kz-\omega t)}$. The damped positive-frequency susceptibility is proportional to $1/(\omega_0-\omega-i\gamma)$. Writing this as $i$ times a complex Lorentz profile and averaging over the Gaussian velocity distribution gives $i$ times the complex Voigt profile. Its real part sets absorption and its imaginary part sets phase through the Jones propagator. Define $\eta$ as the real four-vector and $\rho$ as the imaginary polarized three-vector, with $K_{QU}=+\rho_V$. Positive $\rho_V$ rotates Q toward U along the ray. [Independent dipole projection](anomalous_reference.py) · [Physical Stokes transport](../jaxpolrt/dispersive.py)

Let $D=\operatorname{diag}(1,1,-1)$ on $(Q,U,V)$. After aligning catalog energies, widths and constants in the comparison, the pinned camera's raw symmetric coefficients are $2(\eta_I,D\boldsymbol\eta_P)$. The azimuth measured from the camera's y direction restores the same Q and U absorption signs after its angular multipliers. Its branch detuning and circular projection yield the opposite V sign. In the antisymmetric block its B-family matrices reverse the transverse signs relative to the A-family matrices, and the split path divides the imaginary profile by 2. The raw $\rho$ is therefore $-\rho_{\rm physical}$. Converting the vendor output to the common V convention transforms an antisymmetric rotation vector by $\det(D)D=-D$. In the common basis the vendor opacity is $2\eta$ and the vendor dispersion is $(\rho_Q,\rho_U,-\rho_V)$. The factor 2 therefore applies to absorption while the circular dispersion sign remains opposite at common V. [Pinned azimuth](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GridBasic.cpp#L4729-L4738) · [Pinned complex profile arguments and factors](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1069-L1090) · [Pinned symmetric and antisymmetric projection blocks](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/MathFunctions.cpp#L1182-L1264)

The executable audit uses two ordered layers with different temperatures and oblique magnetic fields, and two opposite incident polarizations at the same incident intensity. Their average gives the outgoing spectrum for unpolarized incidence. Their half difference isolates the action of the polarized transfer matrix and cancels thermal emission. Peak scalar optical depths are 3.80 and 10.48. SciPy's Voigt profile and dense matrix exponential reproduce the camera's signed IQUV to $3.91\times10^{-7}$ of the respective contrast peaks for unpolarized incidence and $3.30\times10^{-6}$ of the respective half-difference peaks for polarized incidence. With the same vendor opacity, changing just the circular dispersion sign alters at least one QUV spectrum by 28% or more of its half-difference peak in each line. The independent physical calculation uses the single normalized Einstein-A opacity and full complex Voigt profile. Its full Stokes contrasts agree with JAXPolRT to $2.87\times10^{-15}$ of peak, and a centered finite difference for a single-layer additive magnetic perturbation agrees with the JAX JVP to $2.03\times10^{-10}$ of peak. Non-LTE magnetic sublevel alignment and changes after the pinned revision remain open. [Oblique audit driver](polaris_dispersion_audit.py) · [Numerical report](results/polaris_dispersion_report.json)

```bash
python benchmarks/polaris_dispersion_audit.py \
  --polaris /path/to/polaris \
  --gas '/path/to/POLARIS/input/gas/oh@hfs.dat' \
  --zeeman '/path/to/POLARIS/input/gas/oh@hfs_zeeman.dat' \
  --workdir /tmp/jaxpolrt-polaris-dispersion --strict
```
