# Scattering convergence and geometry storage

English · [简体中文](scattering_scalability.zh-CN.md)

The Rayleigh slab and Cartesian solvers solve a linear moment equation with an implicit derivative. Each primal, tangent and transpose callback recomputes the unpreconditioned relative equation residual before returning a result. A failed solve returns NaNs in its physical output. The primal residual remains available, and the two-field Rayleigh result tuple retains its existing layout. Its `converged` property reports whether the physical values are finite. Cartesian camera images also reject invalid moments. The tabulated Cartesian solver uses the same implicit checks with an explicit Stokes field per ordinate and adds an angular conservation diagnostic. [Tabulated Mueller storage and diagnostics](mueller_cartesian.md#working-memory-and-scaling)

The tangent equation is $A\,\delta x=\delta b-\delta A\,x$. The adjoint equation is $A^T\lambda=\bar x$. The regression exercises both equations independently, including a case with an easy, converged primal right-hand side and difficult tangent and adjoint right-hand sides that exhaust the iteration limit. It also checks that an invalid primal cannot produce a finite derivative through an easier tangent solve. [Residual and physical-limit regression](../tests/test_scattering_integrity.py)

## Accuracy beyond equation convergence

An accepted equation residual measures the accuracy of the assembled linear problem. The accuracy of a small physical derivative also depends on cancellation when assembling $\delta b-\delta A\,x$ and on the conditioning of the operator. In a nine-layer slab with total optical depth $10^5$ and scattering albedo $1-10^{-10}$, the original moment operator has condition number about $1.58\times10^5$. A 76-digit calculation of the same discrete moment equations gives an additive single-cell scattering response with norm $4.95\times10^{-13}$. The previous FP64 implementation returned a JVP with norm $3.42\times10^{-12}$ and absolute error $2.92\times10^{-12}$, despite a primal residual of $3.12\times10^{-12}$ and a primal relative error of $2.93\times10^{-12}$. Its projected adjoint was $4.20\times10^{-12}$.

The revised slab solves for total thermal and scattering source moments in an isotropic and anisotropy basis. In thick scattering-dominated cells, let $q$ denote these source moments, $R$ map them to angular source functions and $P$ project angular intensities to moments. Let $\tau_0=(\alpha+\sigma)\,\Delta s$, $\omega=\sigma/(\alpha+\sigma)$ and $b=(B_\nu/3,0)$. Multiplication of the source equation by $\tau_0/\omega$ gives the flux balance

$$
\left[\frac{\alpha\,\Delta s}{\omega}I + \tau_0(I-PR)\right]q
+ P\left[|\mu|(1-e^{-\tau_0/|\mu|})(Rq-I_{\rm enter})\right]
= \frac{\alpha\,\Delta s}{\omega}\,b .
$$

The escape term uses the product $\tau_0\beta$ analytically, where $\beta=(1-e^{-\tau_0/|\mu|})/(\tau_0/|\mu|)$. The leading flux term therefore stays finite as the transmission vanishes. In thin cells, an emissivity times path length representation supplies the exact vacuum limit without dividing by extinction or scattering. The numerical branch changes the variable and equation scaling. Its solutions and derivatives describe the same transfer equation on both sides of the switch. The reported residual now measures the source equations in their selected scaling.

The isotropic entries of $I-PR$ almost vanish for Gauss–Legendre quadrature. Compensated summation and fused multiply-add preserve the defect of the supplied binary ordinates. This defect affects the very weak response in the fixed audit and is included in the independent Decimal reference. At the original thresholds the revised slab has a relative JVP error of $2.94\times10^{-6}$ and a projected VJP error of $2.86\times10^{-11}$. The original dense FP64 derivative differs from the Decimal reference by 70.7% and remains visible as a failed comparison. These results measure the derivative of the specified discrete slab. Spatial and angular refinement are separate physical accuracy checks. [Audit driver](../benchmarks/scattering_decimal_audit.py) · [Audit report](scattering_decimal_report.json) · [Original failing report](https://github.com/S-Yuan137/JAXPolRT/blob/d3dbbbf1697ec4033bb7ac04e7a363917db66ff4/docs/scattering_decimal_report.json)

The current whole-workflow regression includes thermal equilibrium at optical depth 180 and albedo 0.999, its temperature response, and additive single-cell scattering. The existing independent slab and Cartesian cylinder comparisons cover their recorded optical depths and discretizations. Spatial and angular refinement remain necessary even when all linear solves converge. [Original scattering benchmarks](milestones.md#self-consistent-rayleigh-slab)

For the extreme nine-cell fixture, the CPU resource comparison used one logical core and 15 synchronized warm calls per operation. The revised formulation costs about 29 μs more for a warm forward call and 37 μs more for a warm value-and-gradient call in this measurement. Its forward and value-and-gradient compilation took 1.74 s and 2.61 s, down from 2.66 s and 3.51 s in the baseline. Peak process RSS rose from 359 to 375 MB for the forward worker and from 417 to 429 MB for the gradient worker. These measurements apply to this slab and include the JAX runtime in RSS. [Benchmark driver](../benchmarks/solver_resources.py) · [CPU measurements](rayleigh_resources_cpu.json)

## Local trapping in Cartesian cells

The Cartesian Rayleigh and aligned-dipole solvers assemble the moment operator by subtracting the scattered response from the identity. In a thick and nearly conservative cell, subtraction can erase the physical escape term before GMRES sees the operator. The solvers separately evaluate the local escape or absorption fraction $\ell=e^{-\tau}+\frac{\alpha}{\alpha+\sigma}(1-e^{-\tau})$ along each cell-centre ray. For Rayleigh, $\tau$ is the optical depth within the target cell. For aligned dipoles, the least absorptive and most scattering eigenvalues provide a lower bound on $\ell$.

The check projects the fractions into the world coherency basis with the angular quadrature and includes its departure from exact normalization. It requires the least eigenvalue of the projected local loss matrix to be at least $\sqrt{\epsilon}$ for the working floating-point dtype, reserving about half the significand against local subtraction error. The check is nondifferentiated. A failure reports an infinite residual and invalidates moments, camera values and their derivatives. Refine the spatial cells to reduce the locally trapped fraction. This local margin supplements the equation residual and the separate checks of global spatial and angular accuracy.

For an isotropic bath and a single purely scattering voxel, the analytic steady intensity equals the bath intensity at every optical depth. The regression checks that the forward field, JVP and VJP agree with that solution when escape or absorption is resolved, and that both Cartesian solvers explicitly reject unresolved escape at a centre-to-face optical depth of 36. [Analytic equilibrium regression](../tests/test_thick_scattering.py)

## Padded Cartesian path storage

For $A$ directions on an $N^3$ uniform grid, each cell-centre characteristic crosses up to $3N-2$ voxels. The stored index and FP64 path-length arrays therefore require at most

$$
12\,A\,N^3(3N-2)\quad\mathrm{bytes}
$$

with 32-bit cell indices. The geometry storage is $O(AN^4)$, before material gathers, Krylov vectors, compiled intermediates or reverse-mode buffers. The stored maximum crossing count determines the actual padded array length and can be smaller than the bound.

| Grid side | Directions | Upper bound for indices and lengths |
| --- | --- | --- |
| 16 | 128 | 0.289 GB |
| 32 | 128 | 4.73 GB |
| 64 | 128 | 76.5 GB |
| 128 | 128 | 1.23 TB |

The existing $12\times18\times12$ cylinder at 128 directions stores 147,308,544 bytes of paths. These figures describe explicit geometry arrays and do not estimate measured accelerator memory.

## Streamed aligned-grain solve

The electric-dipole model reduces diffuse scattering to nine real coherency components per voxel. In each matrix-vector product it generates exact cell-centre characteristics on the device for one direction and one target block at a time. The stellar paths also stream one source and one target block at a time. For a block of $B$ cells, their ray indices and lengths use $O(BL)$ storage, with $L\leq n_x+n_y+n_z-2$. The stored material, moment and Krylov arrays scale with the full number of cells. Optional spatial boundary stencils store $O(A n_x n_y n_z)$ indices and weights. Camera paths are prepared per aperture. [Transport equations](aligned_dipole.md) · [Finite-depth scaling runs](milestones.md#m21b-validation-and-scaling)

JVP and VJP solve the linearized equations implicitly. Checkpointed block and segment sweeps recreate local intermediates when required by differentiation. The field, path, compiler temporary and process RSS measurements are separate quantities. The scalar experiment below and the M21b full-continuum benchmark measure different workloads.

## Lower-memory investigation

An exact transport alternative computes a direction and a block of target cells at a time, consumes those paths immediately and discards them before the next block. Its resident path storage scales with the target block size times the maximum path length. This permits the same piecewise-constant characteristics without storing all paths simultaneously. A complete production implementation must also define an efficient transpose and avoid retaining all block intermediates during AD.

A scalar formal-transport experiment on a $24^3$ grid, 24 directions and blocks of 2,048 target cells compares streamed geometry with the padded paths using the same material fields. Padded paths occupy 191,102,976 bytes. The largest streamed block occupies 1,179,648 bytes, and the maximum absolute difference in transported intensity is $2.22\times10^{-16}$ in the experiment's intensity units. These measurements cover geometry arrays and scalar formal integration. The Cartesian Rayleigh moment solve and its adjoint use the padded implementation.

```sh
python benchmarks/scattering_storage.py --report /tmp/scattering-storage.json
```
