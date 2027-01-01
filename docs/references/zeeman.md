# Zeeman transfer and line data

English · [简体中文](zeeman.zh-CN.md)

## Field polarity and circular polarization

The observer's sightline $\hat n$ points into the cloud. Both $B_{\rm los}=\mathbf B\cdot\hat n$ and $v_{\rm los}=\mathbf v\cdot\hat n$ are positive away from the observer. The right-handed camera follows the photons, so $B_{z,\rm cam}=-B_{\rm los}$. For $e^{i(kz-\omega t)}$, the dipole reference takes $V=-2\,\mathrm{Im}(E_x E_y^*)$. These conventions fix the sign when comparing spectra from different codes. [Observer convention](../forward.md#observer-convention) · [Crutcher et al. 2010](https://doi.org/10.1088/0004-637X/725/1/466) · [Dipole reference](../../benchmarks/anomalous_reference.py)

For a thin line with weak splitting and fixed source, write the circular spectra as $I_\pm(\nu)=I_0(\nu\pm C_Z B_{\rm los})/2$. Taking the sum and difference gives $I\simeq I_0$ and $V\simeq C_Z B_{\rm los}\,\partial_\nu I_0$. If the catalog quotes the full separation per unit field $Z$, the magnitude of the one-sided coefficient is $|C_Z|=|Z|/2$. The OH 1667.359 MHz example uses $C_Z=9.8110\times10^9$ Hz/T, giving a one-sided shift of 14.13 Hz at $14.4\,\mu{\rm G}$. Use the derivative with respect to frequency even when channels are ordered by increasing recession velocity. [Lankhaar & Teague 2023, Eq. 2](https://doi.org/10.1051/0004-6361/202345840) · [Crutcher & Kemball 2019, Fig. 2 and Table 1](https://doi.org/10.3389/fspas.2019.00066) · [OH configuration](../../examples/corefinder_forward.toml)

| Entry point | Field and coefficient |
| --- | --- |
| `weak_zeeman_emissivity` and `weak_zeeman_fit` | Both use $B_{\rm los}$ and $C_Z$. The fit allows an additional template proportional to $I$. Optical depth, velocity structure and field reversals can bias the inferred field. [Diagnostic](../../jaxpolrt/diagnostics.py) |
| `[zeeman]` and `zeeman_triplet_coefficients` | The TOML value is $C_Z$. The forward wrapper passes $-C_Z$ to the Gaussian camera kernel using $B_{z,\rm cam}$. This kernel omits dispersion and keeps the finite splitting. [Wrapper](../../jaxpolrt/forward.py) · [Kernel](../../jaxpolrt/zeeman.py) |
| `[lines.<name>]` | For equal Landé factors the catalog triplet uses $-g\mu_B/h$ in the camera frame. The pattern modes read the signed sublevel shifts directly. [Catalog preparation](../../jaxpolrt/line_model.py) |

## Component normalization and weak-field series

Use $q=m_u-m_l=0,+1,-1$ in that order. The POLARIS reader uses the opposite branch labels for its two circular groups. JAXPolRT reorders the components and normalizes each group separately, $\sum_i p_{qi}=1$. For statistical magnetic sublevel populations the shift per tesla is $d_{qi}=(\mu_B/h)(g_u m_u-g_l m_l)$, with $g$ here denoting the Landé factor. Write $\Delta=\sqrt{2}\sigma_\nu$, $x=(\nu-\nu_c+i\gamma)/\Delta$, and $\gamma$ for the Lorentz half width at half maximum. [Lankhaar & Teague 2023, Eq. 1 and Appendix A](https://doi.org/10.1051/0004-6361/202345840) · [`_read_components`](../../jaxpolrt/catalogs.py)

$$
\Phi_q=\frac{1}{\sqrt{\pi}\Delta}\sum_i p_{qi}\,
 w\left(x-\frac{d_{qi}|\mathbf B|}{\Delta}\right),\qquad
A=\frac{\Phi_{+}+\Phi_{-}}{2}.
$$

For $\mu=B_{z,\rm cam}/|\mathbf B|$ and field azimuth $\chi$ from camera $+x$ toward $+y$, the projected complex profile is

$$
\begin{aligned}
P_I &= A+\tfrac12(\Phi_0-A)(1-\mu^2),\\
(P_Q,P_U)&=\tfrac12(\Phi_0-A)(1-\mu^2)(\cos 2\chi,\sin 2\chi),\\
P_V&=\tfrac12(\Phi_{+}-\Phi_{-})\mu .
\end{aligned}
$$

Multiplying $\operatorname{Re}P$ by the scalar integrated extinction gives $\eta$. Since $\int\operatorname{Re}\Phi_q\,d\nu=1$, the Stokes I opacity area is independent of inclination. The same extinction times the imaginary polarized terms gives $\rho$ with $K_{QU}=+\rho_V$. Overlapping lines add their coefficients within each cell before transport. [`_project_profile`](../../jaxpolrt/anomalous.py) · [Matrix signs](../../jaxpolrt/stokes.py) · [Einstein-A derivation](../../benchmarks/polaris_normalization.md#einstein-a-and-dipole-normalization)

To evaluate the zero-field limit, define $d_*=\max |d_{qi}|$, $s=d_*|\mathbf B|/\Delta$ and $M_{qk}=\sum_i p_{qi}(d_{qi}/d_*)^k$. For zero shifts the profiles coincide. Otherwise Taylor expansion gives

$$
\sqrt{\pi}\Delta\,\Phi_q \simeq
\sum_{k=0}^4 \frac{(-s)^k}{k!} M_{qk}\,w^{(k)}(x).
$$

The symmetric $\pi$ and mirrored $\sigma$ branches give $\Phi_0-A=O(s^2)$ and $\Phi_{+}-\Phi_{-}=O(s)$. The implementation cancels those powers analytically against the angular denominators and evaluates Cartesian field products. The fourth-order even terms, third-order odd terms, `split_sq < 1e-5` switch and whole-block shortcut are JAXPolRT numerical choices. [Published expansion through second order, Eqs. A.4–A.9](https://doi.org/10.1051/0004-6361/202345840) · [Weak and mixed field checks](../../benchmarks/extreme.md#weak-field-cn-camera)

For a shared field mask over at least 64 cell/line pairs, the camera packs the two regimes into eight blocks using a prefix count. At most one block needs both expressions. The inverse permutation restores the original cell and line order before any depth integration. The rate of skipping unused work depends on batching, especially under `vmap`. The masks choose the existing piecewise formula, and AD follows the selected branch. The switch has no guarantee of exact differentiability at equality.

For a longitudinal field, each of $I\pm V$ propagates independently with optical depth $\tau_I\pm\tau_V$. Linear polarization $Q+iU$ acquires the factor $\exp(-\tau_I+i\int \rho_V\,ds)$. The [isothermal regression](../../tests/test_pattern_transport.py) uses these modes to check all four components and each cell's longitudinal derivative with both signs of the field, including the zero-field limit and both sides of the switch. [Block measurements](../../benchmarks/extreme.md#grouped-cn-profiles)

## What the benchmarks check

The CATS cuts, two-layer blends, optical depths and incident spectra are project fixtures. The spectroscopic checks and external executable audits have different reference inputs. [CATS provenance](../../examples/data/README.md) · [Pinned POLARIS data](https://github.com/polaris-MCRT/POLARIS/tree/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas) · [Reissl et al. 2016](https://doi.org/10.1051/0004-6361/201424930) · [Brauer et al. 2017](https://doi.org/10.1051/0004-6361/201629001)

- **Gaussian triplet and OH.** The finite-depth CATS rays use independent DOP853 integration. The cold-foreground test propagates the two circular eigenmodes analytically in both layer orders. The OH 1665/1667 MHz LTE benchmark uses a separate symmetric eigensolver. At equal OH column the pinned POLARIS split camera gives twice its scalar opacity area, even at zero field. The audit traces this to angular multipliers. [Depth cases](../../benchmarks/zeeman_depth.py) · [OH reference](../../benchmarks/oh_reference.py) · [Equal-column audit](../../benchmarks/polaris_normalization.md)
- **H I 21 cm.** For lower and upper $F=0,1$, the multiplicities $2F+1$ are 1 and 3. The pinned gas catalog stores 3 and 3. The executable audit includes this difference in addition to the camera normalization. [Furlanetto, Oh & Briggs 2006, Eq. 11](https://doi.org/10.1016/j.physrep.2006.08.002) · [Catalog](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/h1.dat) · [Audit](../../benchmarks/polaris_zeeman.py) · [Results](../../benchmarks/results/polaris_hi_catalog_report.json)
- **CN.** Transition IDs 14 and 15 are checked against published circular centroid separations of 2.17 and 0.56 Hz/µG. For ID 15 the second-moment targets are $\bar Q=4.27$ and $\Delta Q=-0.53$. The separate spectrum test shares the catalog with the camera and uses projected dipoles, SciPy `wofz` and DOP853 integration. [Vlemmings et al. 2019, Table A.1](https://doi.org/10.1051/0004-6361/201935459) · [Lankhaar & Teague 2023, Table 1 and Eq. 5](https://doi.org/10.1051/0004-6361/202345840) · [CN checks](../../benchmarks/anomalous_cn.py) · [Independent solver](../../benchmarks/anomalous_reference.py)

**CN branch strengths.** Independent angular momentum projection recovers the normalized weights of all seven catalog lines. The pinned CN data have twice the expected total π weight for IDs 13, 16 and 17. Their raw transverse opacity area in the pinned POLARIS camera is three times the scalar area. For the other four lines it is twice the scalar area. JAXPolRT applies the same within-branch normalization to all lines. [Dipole derivation and finite-depth derivative checks](../../benchmarks/polaris_normalization.md#cn-and-oh-branch-audit) · [Results](../../benchmarks/results/polaris_branch_report.json)

**CN velocity zero point.** The pinned catalog uses 113.488142 and 113.490985 GHz. Vlemmings et al. list 113.4881202 and 113.4909702 GHz. Those differences of 21.8 and 14.8 kHz correspond to approximately 57.6 and 39.1 m/s in magnitude. Match the rest frequencies before comparing velocity centroids. The published splitting and moment checks leave this frequency offset unconstrained. [Catalog rows 14 and 15](https://github.com/polaris-MCRT/POLARIS/blob/03280f5a555952bd5c6c3dcd7c881454ed637c24/input/gas/cn.dat#L440-L441) · [Vlemmings et al. 2019, Table A.1](https://arxiv.org/pdf/1904.01632)

## Material derivatives in an oblique OH camera

The [native OH test](../../tests/test_nonlte_zeeman.py) uses a nonuniform 2 × 2 × 3 cloud with illustrative two-level collision data. It compares the CLI archive with a JIT render of the same 17 × 3 × 3 × 4 specific intensities in W m⁻² Hz⁻¹ sr⁻¹, before any receiver response. The sightline is proportional to (2, −1, 3). The photon axis points the opposite way. For a common active rotation of every magnetic vector around that axis, the unpolarized incident field and unsplit scalar excitation imply the exact per-radian derivative $(0,-2U,2Q,0)$ in IQUV order. This checks the sky basis and the sign of the linear polarization rotation independently of differencing.

The test perturbs one field at a time as $X+s\,\Delta X$ in world coordinates. Density (kg m⁻³) changes both the collider and OH densities. Temperature (K) changes rates and thermal width. Velocity (m s⁻¹) changes both excitation and camera profiles. Magnetic field (T) enters the polarized transfer only. Geometry, abundance, spectral channels and angular weights stay fixed. Each side of a centered difference solves the populations again.

| Perturbation | Worst relative error at step 0.004 | At 0.002 |
| --- | ---: | ---: |
| Distributed density | 2.38e-6 | 5.94e-7 |
| Temperature | 1.21e-6 | 3.03e-7 |
| Velocity | 2.19e-6 | 5.47e-7 |
| Magnetic field | 2.18e-6 | 5.46e-7 |
| Density in voxel (0, 0, 2) | 3.18e-6 | 7.95e-7 |

On CPU in FP64, each component's maximum absolute error was divided by its own peak absolute JVP over channels and pixels. The smallest such peak was 1.49e-24 in SI units per unit s. A signed central-pixel contraction agreed with the reverse derivative to within 4e-12 relative across the five probes. No central subray visits (0, 0, 2), so its nonzero density response isolates nonlocal coupling. The magnetic pullback there vanishes. These are directional checks of this discretization. They do not certify every Jacobian entry or spatial convergence.

Check the convergence flag and derivative finiteness separately. [Failure tests](../../tests/test_nonlocal_cartesian_workflow.py) exhaust the nonlinear iteration and, separately, a one-vector linear solve with a valid primal. Both cases produce invalid tangents and adjoints. Reproduce with `python -m pytest -q tests/test_nonlte_zeeman.py tests/test_nonlocal_cartesian_workflow.py -k "oblique_oh or exhausted"`.
