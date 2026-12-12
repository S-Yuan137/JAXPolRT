# Thermal dust and illumination

English · [简体中文](continuum.zh-CN.md)

## From opacity to polarized emission

Use a common mass basis for density and opacity. A table per kilogram of dust applied to a total mass density needs the dust mass fraction as a multiplier. The conversion is $1\,\mathrm{cm^2\,g^{-1}}=0.1\,\mathrm{m^2\,kg^{-1}}$. With $x=h\nu/(kT)$, `planck_nu` evaluates $B_\nu=(2kT\nu^2/c^2)x/(\exp x-1)$ in SI. `planck_nu_difference` factors the difference analytically to retain small temperature contrasts. [Dullemond, *Radiative Transfer in Astrophysics*, Eq. (2.35)](https://www.ita.uni-heidelberg.de/~dullemond/lectures/radtrans_2012/Chapter_2.pdf) · [Dust implementation](../../jaxpolrt/dust.py)

For a nonzero field, let $\gamma$ measure its inclination from the sky plane and $\chi$ its projected position angle from camera $+x$ toward $+y$. An electric vector perpendicular to the projected field gives the minus sign in

$$
\eta_I=\rho\kappa_I,\qquad
\eta_Q+i\eta_U=-\rho f\kappa_P\cos^2\gamma\,e^{2i\chi}
=-\rho f\kappa_P\frac{(B_x+iB_y)^2}{|\mathbf B|^2}.
$$

The angular factor follows the Planck Collaboration's polarized emissivity after expressing the angles in the camera basis. Their Eq. (5) adds an inclination correction to intensity. JAXPolRT uses a prescribed $\kappa_I$ and alignment efficiency $f$, so its intensity coefficient has no automatic correction. At exactly zero field the code assigns zero polarized emissivity and zero field tangent. Holding $f\kappa_P\ne0$ fixed at positive density and temperature makes the directional limits differ. [Planck intermediate results XX, §3.2 and Appendix B, Eqs. (B.8)–(B.10)](https://arxiv.org/abs/1405.0872v3) · [Orientation stress case](../../benchmarks/scientific_stress.py)

`thermal_dust_coefficients` imposes LTE through $\mathbf j=\mathbf K(B_\nu,0,0,0)^{\mathsf T}$. The two linear eigenmodes have optical depths $\rho(\kappa_I\pm f\kappa_P\cos^2\gamma)\Delta s$. Choose $\kappa_I\geq |f\kappa_P|$ for passivity at every inclination. `render_thermal_dust` propagates the modes in depth order. The isothermal, zero-background slab in `_isothermal_slab` checks the resulting $Q/I$ against Kratos-polrad Eq. (16) with $+Q$ along the higher-opacity mode. [Kirchhoff's law, Eqs. (3.9)–(3.11)](https://www.ita.uni-heidelberg.de/~dullemond/lectures/radtrans_2012/Chapter_3.pdf) · [Yang & Wang, §3.3](https://arxiv.org/abs/2512.01283v2) · [Analytic slab](../../benchmarks/kratos_reference.py) · [Dust regressions](../../tests/test_dust.py)

## Optional thermal equilibrium

For a single temperature per cell, the frequency form of the absorbed and emitted power balance, with optional deposited heat $H$ in W/kg, is

$$
4\pi\sum_b \Delta\nu_b\,\kappa_{\mathrm{abs},b}
\left[B_{\nu_b}(T)-J_{\nu_b}\right]=H,\qquad
J_\nu=\frac{1}{4\pi}\int I_\nu\,d\Omega .
$$

`solve_dust_equilibrium` uses open rays, absorption and thermal emission. Its boundary can vary by frequency and incoming direction. The scattering workflows take temperature and alignment as supplied inputs. [Steinacker, Baes & Gordon (2013), Eqs. (11)–(13)](https://arxiv.org/abs/1303.4998v2) · [Bjorkman & Wood (2001), emitted power in Eqs. (3)–(4)](https://doi.org/10.1086/321336) · [Python interface](../forward.md#equilibrium-temperatures-and-populations)

In the project's cell-centre discretization the local source contributes $1-\exp(-\tau_{\rm first})$ to the intensity response on each ray. The diagonal correction in $\log T$ therefore weights the Planck slope by the angular mean of $\exp(-\tau_{\rm first})$. For one cell, a single frequency and $H=0$, the solution is $B_\nu=\sum_a w_a e^{-\tau_a} I_{\nu,a}^{\rm in}/\sum_a w_a e^{-\tau_a}$. Tests differentiate this identity and check failure when transmission underflows. [Local operator principle, Eq. (4.49)](https://www.ita.uni-heidelberg.de/~dullemond/lectures/radtrans_2012/Chapter_4.pdf) · [Solver](../../jaxpolrt/dust_equilibrium.py) · [Directional cell](../../tests/test_illumination.py) · [Opaque cell](../../tests/test_dust_equilibrium_thick.py)

## Direct sources and diffuse boundaries

For an unresolved isotropic blackbody, `blackbody_spectral_luminosity` integrates the surface flux $\pi B_\nu$ over $4\pi R^2$. Tabulated luminosities use the same W/Hz normalization. `point_source_flux` and `point_source_mean_intensity` combine geometric dilution with scalar attenuation,

$$
F_{\nu,s}=\frac{L_{\nu,s}}{4\pi r_s^2}\exp\left[-\sum_j \rho_j\kappa_{\mathrm{ext},\nu,j}\Delta s_j\right],
\qquad J_{\nu,\mathrm{direct}}=\frac{1}{4\pi}\sum_s F_{\nu,s}.
$$

Use the entire source-to-cell distance and only intervening in-grid path lengths. Extinction includes scattering out of the direct beam. Each beam contributes its own normal flux to the angular average. [Dullemond, Eqs. (4.7)–(4.8)](https://www.ita.uni-heidelberg.de/~dullemond/lectures/radtrans_2012/Chapter_4.pdf) · [Steinacker et al., Eqs. (7), (22)](https://arxiv.org/abs/1303.4998v2) · [Stellar fields](../../jaxpolrt/illumination.py)

For a distant observer, dividing flux by pixel solid angle $A_{\rm pix}/D^2$ cancels the distance factor. `render_stellar_camera` deposits $L_\nu e^{-\tau_{\rm foreground}}/(4\pi A_{\rm pix})$ in the containing pixel. Diffuse rays instead sample prescribed face maps bilinearly at their upstream intersections. The project tests use independently clipped paths for a three-star cluster and a separate file-backed camera with embedded and external sources. [Camera](../../jaxpolrt/illumination_camera.py) · [Boundary sampling](../../jaxpolrt/illumination_boundary.py) · [Direct-field derivatives](../../tests/test_illumination.py) · [Camera regression](../../tests/test_illumination_workflow.py)

## Benchmark inputs

The CATS crop supplies MHD fields. The example's opacities and alignment are prescribed. The finite-depth prototype deliberately raises the opacity to $10(850\,\mu\mathrm m/\lambda)^{1.7}$ m²/kg. [CATS provenance](../../examples/data/README.md) · [CATS settings](../../examples/cats_forward.toml) · [Prototype](../../benchmarks/prototype.py)

The equilibrium comparison uses a separate synthetic cloud, opacity curve and incident spectrum defined in `_scene`. Its archive preserves the raw fixed-temperature camera discrepancy, the comparison with matched constants and lookup, and the independent spatial refinement. [Equilibrium case](../../benchmarks/dust_equilibrium.py) · [Results](../../benchmarks/milestones.md#dust-radiative-equilibrium) · [RADMC-3D, Dullemond et al.](https://ascl.net/1202.015) · [Reference revision](https://github.com/dullemond/radmc3d-2.0/tree/669afb6063f8052c9d0f8a95e590a96afc3563a5)
