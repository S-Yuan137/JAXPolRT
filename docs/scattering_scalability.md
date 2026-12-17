# Scattering convergence and geometry storage

English · [简体中文](scattering_scalability.zh-CN.md)

The Rayleigh slab and Cartesian solvers solve a linear moment equation with an implicit derivative. Each primal, tangent and transpose callback recomputes the unpreconditioned relative equation residual before returning a result. A failed solve returns NaNs in its physical output. The primal residual remains available, and the two-field Rayleigh result tuple retains its existing layout. Its `converged` property reports whether the physical values are finite. Cartesian camera images also reject invalid moments. The tabulated Cartesian solver uses the same implicit checks with an explicit Stokes field per ordinate and adds an angular conservation diagnostic. [Tabulated Mueller storage and diagnostics](mueller_cartesian.md#working-memory-and-scaling)

The tangent equation is $A\,\delta x=\delta b-\delta A\,x$. The adjoint equation is $A^T\lambda=\bar x$. The regression exercises both equations independently, including a case with an easy, converged primal right-hand side and difficult tangent and adjoint right-hand sides that exhaust the iteration limit. It also checks that an invalid primal cannot produce a finite derivative through an easier tangent solve. [Residual and physical-limit regression](../tests/test_scattering_integrity.py)

## Choosing the scattering workspace

For Cartesian scattering, set the following fields in the existing illumination section. The same keys can be overridden using `--set illumination.krylov_restart=8` and `--set 'illumination.linear_solver="gmres"'`.

```toml
[illumination]
linear_solver = "gmres"
krylov_restart = 8
```

The default restart length is 24. Smaller values save memory and can require more transport evaluations. If convergence fails, examine the residual and physical validity checks before reducing the restart length again. For example, with $N$ cells and $A$ ordinates, Mueller has $n=4AN$ unknowns. Rayleigh and aligned grains use $6N$ and $9N$ respectively. The FP64 basis alone occupies $8mn$ bytes for $m=\min(n,\texttt{krylov\_restart})$. For $14^3$ cells and 32 Mueller ordinates the default basis is 67.44 MB. Reducing the length to eight gives 22.48 MB. The next direction, physical field, small triangular system and transport arrays require additional memory. The `bicgstab` option uses a fixed number of vectors and has different convergence behaviour.

The [real GMRES kernel](../jaxpolrt/_krylov.py) stores each Arnoldi vector in a row. Two classical Gram–Schmidt passes reduce loss of orthogonality. Givens rotations update the least-squares residual estimate after each step. A cycle ends at the estimate threshold, a breakdown or the configured step limit. The basis update uses all rows directly, with zero rows for unused directions. The right preconditioner maps the correction back to physical variables. Each cycle recomputes $b-Ax$ there, which supplies both the next starting vector and the acceptance check. The transpose solve applies the transposed preconditioner. A solution that overflows after restoring the right-hand-side scale fails the check. The iterations and stopping decisions are internal to the implicit solve.

[Saad & Schultz 1986](https://doi.org/10.1137/0907058) · [Giraud et al. 2005](https://doi.org/10.1007/s00211-005-0615-4) · [CPU measurements and commands](../benchmarks/extreme.md#scattering-workspace)

### Source iteration

When angular workspace limits a run, set `linear_solver = "source_iteration"` in `[illumination]`. This option applies to the three Cartesian scattering models. For example, after preparing the inputs in the [Mueller tutorial](mueller_cartesian.md), run

```sh
jaxpolrt forward --config examples/mueller_scattering.toml --set 'illumination.linear_solver="source_iteration"'
```

For $\mathcal{A}=I-T$, let $T$ propagate the diffuse scattering contribution. Start with $x_0=0$ and apply $x_{k+1}=x_k+(b-\mathcal{A}x_k)=b+Tx_k$. The [implementation](../jaxpolrt/_krylov.py) evaluates the original residual on each sweep and stores a fixed number of fields. The implicit tangent and adjoint solves use $\mathcal{A}$ and $\mathcal{A}^T$ respectively. Neither needs the full history of iterates. An arbitrary Mueller table still needs $4AN$ Stokes entries in each field for $A$ directions and $N$ cells. Using streamed geometry also limits the path arrays.

The sweep limit is `maxiter * krylov_restart` (default $32\times24=768$). A nearly conservative, optically thick cloud can trap radiation and make this method very slow. A failed residual check invalidates the corresponding result. Check `illumination_converged` and `illumination_relative_residual` before interpreting the camera. If needed, return to GMRES or try BiCGSTAB with the same physical inputs. A [one-cell regression](../tests/test_mueller_workflow.py) checks the analytic residual $(1-e^{-\tau_{1/2}})^k$ after $k$ sweeps for pure isotropic scattering in a uniform bath.

[Classical and accelerated Lambda iteration, Rybicki & Hummer 1991](https://ui.adsabs.harvard.edu/abs/1991A%26A...245..171R/abstract) · [Measured CPU tradeoffs](../benchmarks/extreme.md#source-iteration) · [Explicit path differentiation](../benchmarks/extreme_paths.md)

### Mueller solver controls

The following controls are static settings under `[illumination]` for `phase_function = "mueller"`. They have the same names in `solve_mueller_cartesian`. Start with the default GMRES. Change one setting at a time and compare the residual, camera and derivatives on the same scene.

**Thick scattering cells.** Set `mueller_preconditioner = "isotropic"` when local radiation undergoes many scatterings before leaving a cell. For direction $a$ let $q_a=w_a/(4\pi)$ and $u_a=\sigma\Lambda_{aa}$, where $\Lambda_{aa}$ integrates the target cell's own emissivity along its ray. On an open cell this gives $u_a=\omega(1-e^{-\tau_a})$, with albedo $\omega$ and centre-to-face depth $\tau_a$. The slow mode often resembles a change of the local mean intensity. Approximating its feedback by $u q^T$ gives a rank-one inverse on the **I** components of the residual,

$$
M^{-1}r=r+u\frac{q^T r}{1-q^Tu},\qquad
M^{-T}r=r+q\frac{u^T r}{1-q^Tu}.
$$

Q, U and V pass through this correction unchanged. Every application of the physical operator still uses the supplied polarized phase matrix and all directions. GMRES and BiCGSTAB use right preconditioning. Source iteration uses the corrected update $x_{k+1}=x_k+M^{-1}(b-\mathcal A x_k)$. The default `"diagonal"` keeps the original same-direction Krylov preconditioner and plain source iteration. The numerical inverse is held fixed during implicit differentiation. If the approximate denominator is at most $32\epsilon$, the correction reverts to the identity. Strongly forward-peaked scattering may require finer angular sampling and may see little benefit.

**Sparse scattering support.** For GMRES only, `mueller_active_cells = K` must cover every cell with nonzero scattering in each band. Count cells **after** forming $\sigma=\rho\kappa_{\rm sca}$. Use the maximum count over all bands and planned model variations. Omit this key if the support is unknown. The device fills spare slots with distinct zero-scattering cells. Exceeding the bound rejects the result. There is no small-opacity cutoff. A bound at or above the grid size uses the ordinary full solve.

Order the selected and remaining cells as $S,P$. Since zero-scattering cells contribute no diffuse scattering source, the system has the exact form

$$
\mathcal A=\begin{pmatrix} B&0\\ C&I\end{pmatrix},\quad
Bx_S=b_S,\quad x_P=b_P-Cx_S,\quad
\lambda_P=g_P,\quad B^T\lambda_S=g_S-C^Tg_P.
$$

All cells still absorb, emit and transmit. The FP64 Arnoldi basis shrinks from $32mAN$ to $32mAK$ bytes for restart length $m$, $A$ angles and $N$ cells. The reconstructed field and some work arrays still occupy the full grid. Extra transport and indexing can cost time. The reduction is inside the linear solve callbacks. Implicit differentiation forms $\delta b-\delta\mathcal A\,x$ with the **full** operator, including an additive scattering perturbation in a vacuum cell. Reconstructed forward, tangent and transpose solutions must each pass the original equation residual. [Vacuum regression](../tests/test_scattering_integrity.py)

[Approximate Lambda operators, Olson, Auer & Buchler 1986](https://ui.adsabs.harvard.edu/abs/1986JQSRT..35..431O/abstract) · [Sherman & Morrison 1950](https://doi.org/10.1214/aoms/1177729893) · [JAX implicit solves](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html) · [Dense comparisons and timings](../benchmarks/extreme_mueller.md)

### Dense angular fields and high optical depth

**When the basis dominates memory.** First try a shorter `krylov_restart`, for example 4. If this costs too many restarts, try `mueller_angular_rank = 9` with a longer restart. GMRES accepts an integer $k$ from 1 to $4A$. Omitting it or setting $k=4A$ keeps the full angular basis. With $K$ selected cells ($N$ by default), FP64 storage for the Arnoldi vectors falls from $32mAK$ to $8mkK$ bytes, subject to the solver dimension. The **returned IQUV field and full residual** still require all $4AN$ entries each. No directions are dropped from the quadrature.

The weighted Mueller operator in the sky basis is a $4A\times4A$ matrix per band. Let $R$ restrict to the selected cells and the first $k$ right singular vectors, $E=R^T$ and $P=ER$. One restart approximately solves the projected system for the residual $r=b-\mathcal A x$ and reconstructs a correction,

$$
B=R\mathcal A E,\quad B y\simeq Rr,\quad
\Delta x=E y+(I-P)(r-\mathcal A E y).
$$

For the transpose take $p=(I-P)r$, solve $B^T y\simeq R(r-\mathcal A^T p)$ and use $p+Ey$. The reduced transport contracts the phase with the basis once per band. Each restart checks the **full** residual. The angular complement can scatter, so more cycles can be needed even if the reduced system converges. Increase $k$ or remove the rank if convergence fails. SVD setup scales as $O((4A)^3)$ and compression can slow small or strongly anisotropic problems. Near tied singular values the chosen subspace can vary between devices. The subspace is fixed for the numerical solve. Implicit derivatives use the full phase and its perturbation, including a perturbation that creates a new polarization mode.

**When trapped radiation spreads across cells.** Compare `mueller_preconditioner = "diffusion"` with `"isotropic"` at the same restart and tolerance. This option supports GMRES and BiCGSTAB. It approximates the coupling of the scattered mean intensity $y=\omega J$ with a symmetric six-face average $H$ and zero exterior correction. Using the local $u,q$ above gives

$$
d=1-q^T u,\quad g=1-\frac{1-\omega}{d},\quad
(I-\operatorname{diag}(g)H)y=\frac{\omega}{d}q^T r_I,\quad
(M^{-1}r)_I=r_I+(u/\omega)y.
$$

Only the numerical correction clips $g$ to $[0,1]$ and disables the coupling at zero albedo or $d\le32\epsilon$. Nine fixed Chebyshev steps give error polynomial $T_9(t/s)/T_9(1/s)$ for $t$ in the spectrum of $\operatorname{diag}(g)H$, with $s=\mathrm{sech}(2/9)$. The odd degree recovers the local correction at zero coupling. The transpose reverses the angular factors and uses $H\operatorname{diag}(g)$. The physical operator retains the supplied paths, anisotropy, boundary and all Stokes components. This heuristic can be less effective on stretched grids or highly directional fields. Check mesh and angular convergence separately.

The correction and projection above are implementation choices inspired by [diffusion acceleration, Larsen 1984](https://doi.org/10.1080/00411458408211656), [Chebyshev iteration, Barrett et al. section 2.3.9](https://www.netlib.org/templates/templates.pdf), [low-rank approximation, Eckart & Young 1936](https://doi.org/10.1007/BF02288367) and [GMRES, Saad & Schultz 1986](https://doi.org/10.1137/0907058). [Worked example](tutorials/tabulated-mueller.md) · [Measurements](../benchmarks/extreme_mueller.md)

### One camera with localized scattering

Enable `mueller_camera_only = true` with `mueller_active_cells = K` for a single Mueller view. Use GMRES with `"diagonal"` or `"isotropic"` preconditioning and omit `mueller_angular_rank`. The ordinary solve remains the default for dense clouds, multiple views, or line excitation using the diffuse mean intensity. Unsupported combinations raise a configuration error. The compact path is most useful for $K\ll N$ and many directions.

Write the discrete scattering response as $T=\Lambda\sigma P$, including the angular weights in $P$. Let $b$ contain boundary, thermal and direct-illumination terms. $R$ gathers the selected cells, $E=R^T$ and $Q=I-ER$. Because every omitted cell has exactly zero scattering, $TQ=0$. The [block elimination](https://doi.org/10.1007/b105056) is exact at fixed sampling,

$$
B=I-RTE,\quad By=Rb,\quad z=Q(b+TEy),\quad I_{\rm diff}=Ey+z.
$$

Each GMRES vector, iterate and right-hand side contains $4AK$ entries. For one outgoing camera direction, stream the remaining ordinates through the camera phase matrix and check the Stokes cone across the entire grid. The selected relative residual uses $\|Rb-By\|/\|Rb\|$, with zero for a solved zero RHS. The omitted equations are satisfied by reconstruction, so this bounds the full relative residual in exact arithmetic. The API returns a $4N$ emissivity and diagnostics. Input boundary maps, explicit ray tables, scalar local feedback, the angular phase matrix and compiler buffers still consume memory. Use streamed paths or sweeps for large open grids.

**A zero scattering coefficient can have a nonzero derivative.** A perturbation in a previously passive cell changes the light reaching selected cells. The exact first variation includes a third contribution,

$$
B\,\delta y=R\,\delta b+R\,\delta T\,E y+R\Lambda\,\delta\sigma\,P z.
$$

The implicit operator includes $R T Q(h b+T E y)$ as feedback, with a separate identity equation $h=1$. This keeps the operator linear in $(y,h)$. The feedback vanishes at the evaluation point. Its differential supplies the last term above. Forward, tangent and transpose GMRES therefore only iterate on $B$ or $B^T$ with their own residual checks. The derivative rebuilds passive radiation in blocks of at most eight incoming ordinates and repeats outgoing sweeps. In the camera source the passive intensity is held fixed inside the product with $\sigma=0$, preserving $\delta\sigma$ times that intensity. This optimization can increase derivative runtime.

Use the full solver for higher derivatives across support changes. Recount nonzero cells before a finite change in the cloud. A perturbation that actually activates a cell may require a larger bound. Dropping weak positive scatterers changes the physical problem. [JAX implicit differentiation](https://docs.jax.dev/en/latest/_autosummary/jax.lax.custom_linear_solve.html) · [Independent camera and off-ray derivative tests](../benchmarks/mueller_cartesian.py) · [Measurements](../benchmarks/extreme_mueller.md#single-view-sparse-camera)

## Accuracy beyond equation convergence

An accepted equation residual measures the accuracy of the assembled linear problem. The accuracy of a small physical derivative also depends on cancellation when assembling $\delta b-\delta A\,x$ and on the conditioning of the operator.

The revised slab solves for total thermal and scattering source moments in an isotropic and anisotropy basis. In thick scattering-dominated cells, let $q$ denote these source moments, $R$ map them to angular source functions and $P$ project angular intensities to moments. Let $\tau_0=(\alpha+\sigma)\,\Delta s$, $\omega=\sigma/(\alpha+\sigma)$ and $b=(B_\nu/3,0)$. Multiplication of the source equation by $\tau_0/\omega$ gives the flux balance

$$
\left[\frac{\alpha\,\Delta s}{\omega}I + \tau_0(I-PR)\right]q
+ P\left[|\mu|(1-e^{-\tau_0/|\mu|})(Rq-I_{\rm enter})\right]
= \frac{\alpha\,\Delta s}{\omega}\,b .
$$

The escape term uses the product $\tau_0\beta$ analytically, where $\beta=(1-e^{-\tau_0/|\mu|})/(\tau_0/|\mu|)$. The leading flux term therefore stays finite as the transmission vanishes. In thin cells, an emissivity times path length representation supplies the exact vacuum limit without dividing by extinction or scattering. The numerical branch changes the variable and equation scaling. Its solutions and derivatives describe the same transfer equation on both sides of the switch. The reported residual now measures the source equations in their selected scaling.

The isotropic entries of $I-PR$ almost vanish for Gauss–Legendre quadrature. Compensated summation and fused multiply-add preserve the defect of the supplied binary ordinates. This defect affects the very weak response in the fixed audit and is included in the independent Decimal reference.

Spatial and angular refinement check physical accuracy separately. [Accuracy benchmarks and reference reports](../benchmarks/results/scattering-validation.md)

## Local trapping in Cartesian cells

The Cartesian Rayleigh and aligned-dipole solvers assemble the moment operator by subtracting the scattered response from the identity. In a thick and nearly conservative cell, subtraction can erase the physical escape term before GMRES sees the operator. The solvers separately evaluate the local escape or absorption fraction $\ell=e^{-\tau}+\frac{\alpha}{\alpha+\sigma}(1-e^{-\tau})$ along each cell-centre ray. For Rayleigh, $\tau$ is the optical depth within the target cell. For aligned dipoles, the least absorptive and most scattering eigenvalues provide a lower bound on $\ell$.

The check projects the fractions into the world coherency basis with the angular quadrature and includes its departure from exact normalization. It requires the least eigenvalue of the projected local loss matrix to be at least $\sqrt{\epsilon}$ for the working floating-point dtype, reserving about half the significand against local subtraction error. The check is nondifferentiated. A failure reports an infinite residual and invalidates moments, camera values and their derivatives. Refine the spatial cells to reduce the locally trapped fraction. This local margin supplements the equation residual and the separate checks of global spatial and angular accuracy.

The tabulated Mueller solver rejects any cell with $1-u_a<\sqrt{\epsilon}$ in **every** sampled direction. Checking the same-direction diagonal alone misses a trapped angular mean. This guard catches that local risk. It gives no general bound on the condition number of an arbitrary Mueller system.

For an isotropic bath and a single purely scattering voxel, the analytic steady intensity equals the bath intensity at every optical depth. The regression checks that the forward field, JVP and VJP agree with that solution when escape or absorption is resolved, and that all three Cartesian solvers explicitly reject unresolved escape at a centre-to-face optical depth of 36. [Analytic equilibrium regression](../tests/test_thick_scattering.py)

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

The table counts the explicit geometry arrays. Measure actual device memory separately.

## Oblique sweeps

Use `illumination.volume_geometry = "sweep"` on an open, uniform Cartesian grid for Rayleigh or tabulated Mueller scattering in an FP64 workflow. The Python equivalent is `oblique_sweep=True` with `cell_size_m` and no explicit `paths`. The [tutorial](tutorials/tabulated-mueller.md#4-refine-the-angles-and-compare-a-physical-model) holds the camera fixed while changing the directions used for diffuse radiation. An oblique camera alone does not select oblique diffuse rays.

For a given photon direction all rays through cell centres traverse translations of one sequence of cell offsets. A shorter ray stops at its first exterior face. The [sweep](../jaxpolrt/streamed_cartesian.py) runs through that sequence from the far boundary to the target. At step $k$, the field is indexed by the cell $p$ that contains the segment. With $d_k$ the integer offset to the next upstream cell, the update for each component is

$$
R_k(p)=e^{-\tau_k(p)}R_{k+1}(p+d_k)
       +s_k(p)\,\phi(\tau_k(p))\,j(p),\qquad
\phi(t)=\frac{1-e^{-t}}{t},\quad \phi(0)=1 .
$$

Here $s_k$ is the physical chord length, $\tau_k=\chi(p)s_k$ and $j$ is the local emissivity. The upstream contribution vanishes at every box exit, including diagonal edge and corner crossings. Shifts never import a value from the opposite face. Each ray adds its own incident Stokes vector times the total transmission at the target. There is no spatial interpolation. On a signed axis the same affine map across a homogeneous half cell gives the centre and, when applied twice, the exit.

Let $C$ be the cell count, $L=n_x+n_y+n_z-2$ and $A$ the direction count. For one direction the scan carries one grid of values and, if illuminated, one grid of optical depths. During differentiation it saves a state at the start of each block of $\lceil\sqrt{L}\rceil$ segments and recreates the interior states of one block at a time. The live scan history therefore scales as $O(C\sqrt L)$ per active direction. Ray templates cost $O(AL)$. These counts exclude the physical state, angular source, linear solver, compiler temporaries and camera.

Mueller sweeps contract the whole phase matrix against the current field in one matrix product. This can require an additional $4AC$ source values. The solved angular field still contains all four Stokes components in every direction. If memory is tight, use `"streamed"` for tiled rays and per-direction source construction. Both settings keep stellar paths tiled. The default `"auto"` selection is unchanged. The aligned-grain solver uses its own direction-dependent extinction operator.

[Grid traversal, Amanatides & Woo 1987](https://doi.org/10.2312/egtp.19871000) · [Transfer conventions](references/scattering.md) · [JAX checkpointing](https://docs.jax.dev/en/latest/gradient-checkpointing.html) · [Paired measurements](../benchmarks/extreme_sweeps.md)

## Streamed aligned-grain solve

The electric-dipole model reduces diffuse scattering to nine real coherency components per voxel. Each oblique direction uses one device-generated cell-centre characteristic template. A target block translates and truncates that template at the exact box exits. Axis-aligned directions sweep each column once. Stellar paths stream one source and one target block at a time. For a block of $B$ cells, their ray indices and lengths use $O(BL)$ storage, with $L\leq n_x+n_y+n_z-2$. The stored material, moment and Krylov arrays scale with the full number of cells. Optional spatial boundary stencils store $O(A n_x n_y n_z)$ indices and weights. Camera paths are prepared per aperture. [Transport equations](aligned_dipole.md) · [Finite-depth scaling runs](../benchmarks/milestones.md#m21b-validation-and-scaling)

JVP and VJP solve the linearized equations implicitly. Checkpointed block and segment sweeps recreate local intermediates when required by differentiation. Field and path arrays, compiler temporary storage and process RSS measure different memory costs.

## Lower-memory investigation

An exact transport alternative computes a direction and a block of target cells at a time, consumes those paths immediately and discards them before the next block. Its resident path storage scales with the target block size times the maximum path length. This permits the same piecewise-constant characteristics without storing all paths simultaneously. A complete production implementation must also define an efficient transpose and avoid retaining all block intermediates during AD.

The open-box Rayleigh and Mueller volume solvers can also translate per-direction templates and apply transport and its transpose in ray blocks. Axis directions sweep each column once, evaluating radiation at the cell centres. Explicit paths continue to support custom geometry. Mueller still stores a full-grid Stokes field per direction, and Krylov workspace scales with restart length. Measure host RSS, compiler temporary estimates and the CUDA allocator peak separately. [Runtime memory measurements](../benchmarks/extreme.md) · [Streamed geometry comparison](../benchmarks/results/scattering-validation.md#streamed-geometry-comparison)
