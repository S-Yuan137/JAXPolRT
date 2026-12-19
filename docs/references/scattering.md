# Polarized scattering — equations and reference cases

English · [简体中文](scattering.zh-CN.md)

The published vector transfer equation separates extinction, thermal emission and redistribution over incident solid angle. JAXPolRT uses distance along the photon ray with extinction and scattering rates in inverse metres. It evaluates angular integrals by deterministic quadrature at each frequency. [Yang & Wang (2026), §§2.1–2.2](https://doi.org/10.1093/mnras/stag2002) · [Eqs. (7)–(10) in the version used here](https://arxiv.org/abs/2512.01283v2)

## Electric dipoles and the angular mean

The electric-dipole limit gives a transverse projection of the induced dipole. Let $E$ contain the two orthonormal sky axes of a ray in direction $\hat k$, with $e_y=\hat k\times e_x$. In the code's Stokes convention, the sky coherency $C$ and its mean in world coordinates are

$$
C=\frac12\begin{pmatrix} I+Q & U-iV\\ U+iV & I-Q\end{pmatrix},
\qquad M=\frac{1}{4\pi}\int E C E^{\mathsf T}\,d\Omega.
$$

Thus an unpolarized beam of integrated spectral flux $F$ adds $F P_{\hat k}/(8\pi)$ to $M$, where $P_{\hat k}=EE^{\mathsf T}=\mathbf 1-\hat k\hat k^{\mathsf T}$. This is the normalization of `rayleigh_point_source_moments`. [Bohren & Huffman, Ch. 5](https://doi.org/10.1002/9783527618156.ch5) · [Hovenier, van der Mee & Domke (2004), Ch. 1](https://doi.org/10.1007/978-1-4020-2856-4_1) · [Cartesian moments](../../jaxpolrt/rayleigh_cartesian.py)

For the project's mass-normalized Jones tensors $T_c$, the channels add incoherently. The normalization follows from $\int P_{\hat k}\,d\Omega=(8\pi/3)\mathbf 1$. Project the emitted world tensor $J$ as $E^{\mathsf T} J E$ on each outgoing ray. Its trace integrated over all outgoing directions equals the total intensity removed by the scattering loss tensor $D$ acting on the incident field.

$$
J=\frac{3\rho}{2}\sum_c T_c M T_c^\dagger,\qquad
D=\rho\sum_c T_c^\dagger T_c,\qquad
\int\mathrm{tr}(E^{\mathsf T} J E)\,d\Omega=4\pi\,\mathrm{tr}(DM).
$$

For isotropic blackbody radiation $M=B_\nu\mathbf 1/3$. Directional equilibrium then requires $\sum_c T_c T_c^\dagger=\sum_c T_c^\dagger T_c$ in this model. The user supplies the optical tensors and grain frames. The nine real degrees of freedom of a Hermitian $M$ are the unknowns of the aligned solve. [Jones mixtures in random media, Kim, Mandel & Wolf (1987)](https://doi.org/10.1364/JOSAA.4.000433) · [scattering_coherency](../../jaxpolrt/aligned_optics.py) · [solve_aligned_cartesian](../../jaxpolrt/aligned_cartesian.py) · [Optical assumptions](../aligned_dipole.md)

For a single isotropic $T=\sqrt{\kappa_{\rm sca}}\,\mathbf 1$ and unpolarized inputs, six real symmetric moments suffice. Into $+z$, projecting the beam above gives the differential Stokes source per unit incident intensity and solid angle

$$
\frac{3\rho\kappa_{\rm sca}}{16\pi}
(1+k_z^2,\ k_y^2-k_x^2,\ -2k_xk_y,\ 0)^{\mathsf T}.
$$

The prescribed-source function sums this expression directly. The multiple-scattering Cartesian solver samples the field at voxel centres. The axisymmetric slab uses cell averages, $Q=I_\theta-I_\phi$, and two moments from $M=\mathrm{diag}(H,H,Z)$. These discretizations are JAXPolRT choices. [Plane-parallel transfer, Hovenier et al., Ch. 3](https://doi.org/10.1007/978-1-4020-2856-4_3) · [Prescribed source](../../jaxpolrt/scattering.py) · [Cartesian solve](../../jaxpolrt/rayleigh_cartesian.py) · [Slab solve](../../jaxpolrt/rayleigh_slab.py)

## Tabulated Mueller scattering

For a randomly oriented mirror-symmetric ensemble, the table uses positive $Q$ perpendicular to the scattering plane. Its dimensionless phase matrix $P(\mu)$ satisfies $\tfrac12\int_{-1}^{1}P_{11}(\mu)\,d\mu=1$. The sky operator is $R(-\psi_{\rm out})P R(\psi_{\rm in})$ with $Q+iU\mapsto e^{-2i\psi}(Q+iU)$ under a passive rotation. The code integrates the piecewise-linear table exactly in $\mu$ for normalization and applies a separate discrete angular rule in the volume. [Single scattering, Hovenier et al., Ch. 2](https://doi.org/10.1007/978-1-4020-2856-4_2) · [Frame rotations](../../jaxpolrt/mueller_phase.py) · [Volume solve](../../jaxpolrt/mueller_cartesian.py)

Each angle must admit an incoherent mixture of Jones maps. Complete positivity of the corresponding linear map on $C$ is equivalent to positive semidefiniteness of its Choi matrix. For the six independent table entries, the validator reduces this test to the smaller eigenvalue of each of two blocks. The closed forms and endpoint conventions follow from the project's basis. [Choi (1975)](https://doi.org/10.1016/0024-3795(75)90075-0) · [Block formulas](../mueller_cartesian.md#supported-matrix-family) · [validate_mueller_table](../../jaxpolrt/illumination_input.py)

## Origin of the reference cases

| Case | What supplies the comparison |
| --- | --- |
| Inclined disk | The published single-scattering polarization fraction gives $Q/I=-\sin^2 i/(2+\sin^2 i)$ when the projected major axis is $+x$. The code also differentiates the inclination curve. [Yang et al. (2016)](https://doi.org/10.1093/mnras/stv2633) · [Yang & Wang, Eq. (13)](https://arxiv.org/abs/2512.01283v2) · [Ring integral](../../benchmarks/kratos_scattering.py) |
| Layered slabs | Project-designed layers and boundary illumination. Independent azimuth quadrature and matrix exponentials solve continuous depth at fixed angular ordinates. A separate 76-digit calculation tests weak derivatives in the nearly conservative limit. [Slab](../../benchmarks/rayleigh_slab.py) · [Cartesian slab](../../benchmarks/cartesian_rayleigh_slab.py) · [Decimal reference](../../benchmarks/scattering_decimal_audit.py) |
| Vacuum slab and finite Gaussian cylinder | The external comparison uses multiple Monte Carlo seeds. The cylinder adapts the profile, 30 K and 870 µm of Yang & Wang §3.1, with a finite vacuum box, Rayleigh grains and albedo 0.5 chosen here. [Paper](https://doi.org/10.1093/mnras/stag2002) · [Pinned RADMC-3D](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5) · [Slab](../../benchmarks/radmc_rayleigh_slab.py) · [Cylinder](../../benchmarks/gaussian_cylinder.py) |
| Tabulated and aligned clouds | Synthetic optical models, polarized illumination and a star. Independent dense SciPy systems at the same ordinates check Stokes fields, tangents and projected adjoints. The aligned-cloud refinement separately probes angular resolution. [Mueller](../../benchmarks/mueller_cartesian.py) · [Aligned](../../benchmarks/aligned_cartesian.py) · [Refinement](../../benchmarks/aligned_cloud_scaling.py) |
