# Scientific references and implementation notes

English · [简体中文](README.zh-CN.md)

Use the following pages to trace a model from its published assumptions to the equations, units and sign conventions used in JAXPolRT. The benchmark index identifies the source of the inputs and how each reference spectrum was calculated. Cite the original physical model and data alongside the software revision used in your calculation. [Benchmark sources](../../benchmarks/provenance.md) · [User guide](../README.md)

| Question | Model and implementation |
| --- | --- |
| How do Stokes vectors propagate through ordered cells? | [Formal solutions, profile evaluation, projection and derivatives](#cell-transport) |
| How do densities and temperatures set molecular line coefficients? | [LTE, local escape, non-local excitation and collision tables](excitation.md) |
| How do magnetic polarity, splitting and sublevel populations enter Stokes V? | [Zeeman conventions, H I, OH and anomalous CN](zeeman.md) |
| What sets dust emissivity, grain temperature and the incident field? | [Continuum and illumination](continuum.md) |
| How is polarized light redistributed over angle? | [Rayleigh, Mueller tables and aligned dipoles](scattering.md) |

## Cell transport

Let $S=(I,Q,U,V)^\mathsf T$ and $G=-K\Delta s$ for one constant segment of $dS/ds=j-KS$. Integrating the source gives

$$
S_{\rm out}=e^G S_{\rm in}+\Delta s\,\varphi_1(G)j,\qquad
\varphi_1(G)=\int_0^1 e^{uG}\,du=\sum_{k=0}^\infty \frac{G^k}{(k+1)!}.
$$

This identity also holds for singular $K$. `propagate_cell` obtains the source term from the last column of a block exponential. The coupled camera uses `_segment_response` to apply the same pair of matrices to absolute radiation and background contrast, whose source is $j-KS_{\rm bg}$. Splitting the integral in half gives $\varphi_1(2G)=(1+e^G)\varphi_1(G)/2$, with 1 denoting the identity matrix. The degree-11 series, norm target $1/4$, scaling budget and checkpoint schedule are local choices. Layer order matters because the propagation matrices can fail to commute. [Higham 2008, Ch. 10](https://doi.org/10.1137/1.9780898717778.ch10) · [Al-Mohy & Higham 2011, augmented exponentials](https://doi.org/10.1137/100788860) · [Stokes solver](../../jaxpolrt/stokes.py) · [Coupled test](../../benchmarks/coupled_forward.py)

For the polarized LTE path define the coherency $C=(I\mathbf 1+\mathbf P\cdot\boldsymbol\sigma)/2$, with $\mathbf P=(Q,U,V)$ and Pauli matrices ordered $(\sigma_z,\sigma_x,\sigma_y)$. The Jones generator uses $\tau=\eta_I\Delta s$ and $a=-(\boldsymbol\eta_P+i\boldsymbol\rho)\Delta s/2$. Since $(a\cdot\boldsymbol\sigma)^2=(a\cdot a)\mathbf 1$, the local propagator and thermal solution are

$$
E=e^{-\tau/2}\left[\cosh(r)\mathbf 1+
\frac{\sinh(r)}{r}a\cdot\boldsymbol\sigma\right],\quad
r^2=a\cdot a,\qquad
C_{\rm out}=EC_{\rm in}E^\dagger+\tfrac12 B_\nu(\mathbf 1-EE^\dagger).
$$

The dot product has no conjugation. The coincident-mode limit follows by expansion in $r^2$. For $\boldsymbol\rho=0$, the two intensity eigenmodes see depths $\tau\pm|\boldsymbol\eta_P|\Delta s$. A pure positive $\rho_V$ rotates Q toward U. These expressions specify how this code translates the Jones calculus into its Stokes convention. [Jones 1948, differential matrices](https://doi.org/10.1364/JOSA.38.000671) · [Dispersive solver](../../jaxpolrt/dispersive.py) · [Independent slab modes and rotating axes](../../benchmarks/kratos_reference.py) · [Yang & Wang 2026, Appendix A](https://doi.org/10.1093/mnras/stag2002)

## Line profiles and their derivatives

`complex_voigt` evaluates $w(z)=e^{-z^2}\mathrm{erfc}(-iz)$ for $\mathrm{Im}(z)\geq0$. The line profile uses $z=(\delta\nu+i\gamma)/(\sqrt{2}\sigma_\nu)$ and divides $w$ by $\sqrt{2\pi}\sigma_\nu$. The absorption profile integrates to one in frequency. The core uses Weideman's rational approximation, and the wings use the asymptotic expansion below. Differentiating the definition gives the recurrence. [Weideman 1994](https://doi.org/10.1137/0731077) · [DLMF §7.2](https://dlmf.nist.gov/7.2) · [DLMF §7.10](https://dlmf.nist.gov/7.10) · [DLMF §7.12](https://dlmf.nist.gov/7.12)

$$
w'(z)=2i/\sqrt{\pi}-2zw(z),\quad
w^{(n+1)}=-2(zw^{(n)}+nw^{(n-1)}),\quad
w(z)\sim\frac{i}{\sqrt{\pi}z}\sum_{k\geq0}\frac{(1/2)_k}{z^{2k}}.
$$

The wing derivative differentiates each inverse power to avoid cancellation in the recurrence. The 40 core coefficients, 24 wing terms, switch at $|z|=6.5$ and near-axis Gaussian correction at $\mathrm{Im}(z)\leq10^{-6}$ are implementation choices. The two polynomials are evaluated as $\sum_{r=0}^3 z^r P_r(z^4)$ in their respective polynomial argument, with four short Goertzel recurrences. Set $v=z^4$. Since $v^2=2\operatorname{Re}(v)v-|v|^2$, one Horner update of $a v+b$ with real coefficient $c$ becomes $(a,b)\leftarrow(2\operatorname{Re}(v)a+b, c-|v|^2 a)$. This uses real arithmetic within a group and retains all coefficients. The grouping is a local choice and changes rounding. [Goertzel 1958, original recurrence](https://doi.org/10.2307/2310304) · [Higham 2002, Ch. 5](https://doi.org/10.1137/1.9780898718027.ch5) · [Coefficients, derivatives and numerical switches](../../jaxpolrt/voigt.py)

The weak-field series uses derivatives through order four. The custom JVP uses the analytic identity $D w^{(k)}(z)[\delta z]=w^{(k+1)}(z)\delta z$ for $k=0,\ldots,4$, evaluating order five only when differentiating. This avoids a reverse pass through the polynomial recurrence. It targets the derivative of the entire function, with the same numerical approximation limits as each derivative value. The stress test obtains independent derivatives from the discrete Fourier coefficients of SciPy `wofz` on a circle about each sample, using $w^{(k)}(z)=k!\,\widehat w_k/R^k$. It compares 64 and 128 nodes at $R=\max(1,|z|/3)$ and checks both the tangent and projected adjoint. This circle rule is a local validation choice. The independent CN spectrum uses projected dipoles and SciPy DOP853 to integrate the Stokes ODE through each layer. [Bornemann 2011](https://doi.org/10.1007/s10208-010-9075-z) · [Hairer, Nørsett & Wanner, ODEs I](https://doi.org/10.1007/978-3-540-78862-1) · [Stress test](../../benchmarks/scientific_stress.py) · [CN reference](../../benchmarks/anomalous_reference.py)

## Oblique rays and pixel averages

Grid traversal advances to the next crossed Cartesian face, merging simultaneous edge and corner crossings. For a cell-constant field $f_i$, the pixel column is $\sum_i f_i V_{ip}/A_p$, where $V_{ip}$ is the intersection volume of voxel $i$ with pixel prism $p$. JAXPolRT clips each oriented face against the pixel and integrates $z\,n_z$ over the resulting surface. The divergence theorem gives the volume because $\nabla\cdot(z\hat z)=1$, and the vertical prism walls contribute zero. A full aperture therefore conserves the volume integral. Ordered finite-depth Stokes transfer averages subpixel rays and needs separate angular and spatial refinement. Camera geometry is fixed during material differentiation. [Amanatides & Woo 1987](https://doi.org/10.2312/egtp.19871000) · [Sutherland & Hodgman 1974](https://doi.org/10.1145/360767.360802) · [Traversal](../../jaxpolrt/cartesian_rays.py) · [Clipping and volume](../../jaxpolrt/projection.py) · [Oblique verification](../../benchmarks/oblique_forward.py)

## Implicit derivatives

For a converged state $F(x,p)=0$, a tangent solves $F_x\dot x=-F_p\dot p$. For a scalar loss $L$, solve $F_x^\mathsf T\lambda=L_x^\mathsf T$ and return $L_p-\lambda^\mathsf T F_p$. A scattering system $Ax=b$ has tangent forcing $\dot b-\dot A x$. The implementation tests the physical equation after right preconditioning, including the transpose equation in reverse mode. Restarted GMRES and the short-recurrence BiCGSTAB trade workspace against convergence behaviour. A residual check alone cannot bound error in an ill-conditioned physical response. [Griewank & Walther 2008](https://doi.org/10.1137/1.9780898717761) · [Saad & Schultz 1986](https://doi.org/10.1137/0907058) · [van der Vorst 1992](https://doi.org/10.1137/0913035) · [JAX linear solve](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html) · [Derivative audit](../../benchmarks/audit_derivatives.md) · [Conditioning](../scattering_scalability.md)
