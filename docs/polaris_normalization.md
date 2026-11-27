# POLARIS Zeeman normalization audit

The OH 1665 and 1667 MHz lines at identical molecular columns expose a normalization discrepancy in the LTE camera at POLARIS revision `03280f5a555952bd5c6c3dcd7c881454ed637c24`. Its scalar path agrees with the scalar Einstein-A opacity. Passing the Zeeman catalog doubles the frequency-integrated Stokes I optical depth. This holds at zero field and for a finite inclined field, in optically thin and optically thick columns. [Audit driver](../benchmarks/polaris_normalization_audit.py) · [Pinned POLARIS source](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24)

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

The audit uses two uniform 10 K columns of length $10^{14}$ and $10^{18}$ m, each with $n_{\rm H_2}=10^8\,\mathrm{m^{-3}}$, OH abundance $3\times10^{-7}$, a microturbulent Gaussian standard deviation of 70 m/s, 65 channels spanning $\pm1600$ m/s, and a 2.725 K background. Each column is rendered with the raw scalar and raw Zeeman executables, with zero field and with $\mathbf B=(3,2,2)\times10^{-8}\,\mathrm{T}$ for split transfer. JAXPolRT uses the same molecular column and its standard Einstein A transfer coefficients. The vendor's stored abundance has float32 precision in all comparisons. [Audit driver](../benchmarks/polaris_normalization_audit.py)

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

## Scope of previous comparisons and open checks

The historical OH report's same-column run preserves this failed absolute comparison. Its convention-matched overlay doubles the optical-depth coefficient and aligns the catalog gap, source and sign conventions for the purpose of reproducing the pinned camera. The historical H I report labels an intensity comparison “raw” after supplying twice the unsplit opacity to JAXPolRT in both of its intensity comparisons. It checks the split shape and transfer conditional on that coefficient. The H I gas catalog also assigns statistical weight 3 to both energy levels while the magnetic catalog resolves one lower and three upper magnetic sublevels. That separate catalog choice matters for physical H I abundance or excitation calculations. [Historical OH raw and matched calculations](../benchmarks/polaris_oh_reference.py) · [Historical H I prescribed opacity](../benchmarks/polaris_zeeman.py) · [H I gas catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/h1.dat) · [H I splitting catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/h1_zeeman.dat)

The present executable check measures the absorption trace under isotropic LTE sublevel populations. A cross-code check of the imaginary Voigt contribution, Q/U conventions and any non-LTE magnetic sublevel alignment requires a separately specified polarized oblique setup. The pinned split camera also applies a separate factor to the imaginary profile, and the longitudinal OH/H I references cannot isolate it. The physical reason for the H I catalog weights and any upstream changes after the pinned revision remain open. [Pinned absorption and dispersion conversion](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/src/GasSpecies.cpp#L1083-L1090)
