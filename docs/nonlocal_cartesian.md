# Cartesian non-LTE molecular excitation reference

English · [简体中文](nonlocal_cartesian.zh-CN.md)

For the optional Python solver with coupled lines and internal thermal dust, see [Shared frequency quadrature](shared_spectrum.md). The independent-window assumptions below describe the default.

M20 solves steady multilevel molecular populations in a uniform Cartesian grid. A cell emits and absorbs line radiation along directions sampled over the sphere. The radiation reaching other cells enters their rate equations, so a converged population field depends on material and velocity away from the camera sightline. Use the shared camera to turn these populations into scalar line spectra with `nonlocal` or overlapping Zeeman IQUV spectra with `zeeman_nonlocal`. See the walkthrough for a complete scene, the commands to run it, and examples of inspecting the outputs. [Three-dimensional non-LTE tutorial](tutorials/nonlocal-3d.md) · [Non-local OH and Zeeman spectra](tutorials/oh-nonlocal.md) · [Rate equations and collision data](references/excitation.md)

## Model assumptions

- The material is piecewise constant in uniform Cartesian voxels. Each spectral transition has its own transfer window. The line profiles are Gaussian, with complete frequency redistribution in the rest frame of the local gas.
- The excitation calculation uses scalar radiation at each transition with the unsplit line profile. The `zeeman_nonlocal` camera takes the resulting parent-level populations and applies the Zeeman patterns with statistical magnetic-sublevel populations. Magnetic sublevel alignment and the feedback of Zeeman splitting or line overlap on the excitation remain outside this closure.
- Every incoming ray at the open box faces starts with the same prescribed blackbody temperature. The occupation for each window is evaluated at the transition rest frequency. The excitation model omits dust and continuum sources inside the gas. For a camera that includes a line-window dust model, the camera coefficients use the converged gas populations and the supplied dust properties.
- The solver assumes steady rates, nonnegative line-center opacity in populated cells, and no maser saturation. A failed physical or numerical check invalidates the corresponding solution.

## Coordinates, units and ray geometry

Arrays use world `(x, y, z)` order. The flat cell index used in a prepared path follows C order, so `z` changes fastest. Choose a common world frame for positions, velocities and angular ordinates. The ray tracer uses grid-local positions from the lower corner, which is `(0, 0, 0)` for the low-level geometry builder.

For one transition at rest frequency $\nu_0$ the excitation grid is the signed offset coordinate

$$
u = c\,\frac{\nu-\nu_0}{\nu_0}.
$$

Each row of `directions` is a unit photon propagation vector $\hat{\boldsymbol n}$ pointing toward the target cell from the upstream boundary. A cell moving at $\boldsymbol v$ has a profile centered at $u=\hat{\boldsymbol n}\cdot\boldsymbol v$ on that ray. Positive $u$ means higher frequency. The public camera defines depth and positive recession along the sightline pointing **into** the box from the observer. For a specific camera ray its photon direction is the negative of that sightline, so a receding gas component has negative $u$. The configured camera velocity grid is therefore separate from the angular excitation grid. [Observer and Stokes conventions](forward.md#observer-convention)

`cell_center_ray_paths(shape, cell_size, directions)` supplies the near-to-far path from each cell centre backward to the illuminated box face. Its two arrays, `cell_index` and `length`, have shape `(angle, nx*ny*nz, segment)`. Lengths are in metres, and zero-length padding carries no optical depth or emissivity. The first segment runs from the target centre to the upstream face of that voxel. Its length is one half of the central chord, since the voxel is a box and the ray goes through its centre.

By default, for each target and direction the solver propagates from the boundary through the remote segments to the entrance of the target chord. It then integrates the mean intensity **exactly along the full central chord** under the constant-coefficient transfer equation. This uses one characteristic through the centre per voxel and direction. A full voxel-volume mean would also integrate over the impact parameters of parallel rays. In a general three-dimensional field, the difference is part of the spatial discretization error. For a plane-parallel layer with lateral widths large enough that every sampled upstream ray crosses only the $z$ boundaries, the central chords span the same layer segments as the plane-parallel solver. Match the directions and spectral quadrature when comparing the two discretizations.

### Optional volume quadrature

For orders 2–6 the solver samples parallel chords over pairs of entry and exit faces using positive Gauss–Legendre weights. Each chord receives a volume weight proportional to projected area times length. Each direction retains its total solid angle. The same photon direction sets the Doppler shift and projected variance $n^T\Sigma n$ for all its chords. Only the scalar excitation changes. Camera rays, apertures, boundary temperature and the piecewise-constant gas stay fixed. Increasing order cannot restore unresolved structure. Check spatial, angular, chord and spectral refinements separately.

For the low-level solver build geometry on the host before JIT. Use all three outputs together and omit `cell_size_m` from the solve. Rebuild when grid, directions, weights, order or layout change.

```python
from jaxpolrt import prepare_chord_quadrature, solve_nonlocal_cartesian

rays, weights, paths = prepare_chord_quadrature(
    shape, cell_size_m, directions, weights_sr, order=2, layout="grouped",
)
solution = solve_nonlocal_cartesian(
    **material_and_spectrum, directions=rays, angle_weights=weights, paths=paths,
)
```

At order $q$ each direction has at most $7q^2$ chords. Compact paths store one upstream sequence per chord, with at most $n_x+n_y+n_z$ segments, independent of target count. Grouping pads to the largest chord count with zero probability. Each target–chord pair consumes one lane of `ray_batch_size`, with up to four chords per tile. This limit does not cap host template storage, full-grid profiles or derivative workspaces. Start at order two with a small angular rule. [Geometry checks](../benchmarks/cats_co_oblique.md)

## Line profile and spectral coverage

The one-sigma Doppler standard deviation $\sigma_{\hat n}$ is in m/s. The base width comes from thermal and microturbulent broadening. If the three diagonal velocity variances $s_j^2$ are supplied, they contribute along a ray through

$$
\sigma_{\hat n}^2 = \sigma_{\rm base}^2 + \sum_j \hat n_j^2 s_j^2.
$$

The profile is expressed in signed offset velocity,

$$
\phi_{\hat n}(u)=
\frac{\exp[-(u-\hat{\boldsymbol n}\cdot\boldsymbol v)^2/(2\sigma_{\hat n}^2)]}
     {\sqrt{2\pi}\,\sigma_{\hat n}}.
$$

Given the increasing excitation grid `channel_velocity_m_s`, the solver applies trapezoidal quadrature in $u$. Separate profiles in every cell and direction determine the raw areas $q=\sum_k \phi_{\hat n}(u_k)\,\Delta u_k$. The profile weighting of the mean occupation divides by $q$. The formal transfer coefficients still use the continuous Gaussian at each channel centre. Angle weights are normalized by their total before angular averaging.

Both the minimum and maximum raw areas are reported across the directions and target cells. If `minimum_profile_coverage = p`, the accepted interval is $[p,\,2-p]$ around unity. A small area can indicate truncated wings or under-resolved narrow profiles. An area larger than one can also arise from a narrow profile sampled by too few points. A scene that fails this check has invalid physical outputs even if the discrete rate balance has converged.

For a usable starting grid, choose endpoints several projected Doppler widths beyond all extrema of $\hat{\boldsymbol n}\cdot\boldsymbol v$. Resolve the narrowest width with multiple samples across one sigma. Check that the profile areas are close to one and repeat with wider coverage and then finer sampling separately. Integrated line observables and their gradients should be stable at the scientific tolerance of your calculation.

## Radiation and statistical equilibrium

Let $f_l$ and $f_u$ denote the target cell's lower- and upper-level fractions, $r=g_u/g_l$ the statistical-weight ratio, and $\Delta=r f_l-f_u$. Stimulated emission reduces the net optical depth through $\Delta$. The line transfer variable is photon occupation $n_\nu$, using $I_\nu = 2h\nu_0^3 n_\nu/c^2$ at the transition rest frequency. In a constant cell the transfer equation and segment optical depth are

$$
\frac{d n_\nu}{ds}
 = a\,\phi_{\hat n}(u)\,[f_u-\Delta n_\nu],
\qquad
a = \frac{A_{ul}}{8\pi}\left(\frac{c}{\nu_0}\right)^3 n_{\rm mol},
\qquad \tau=a\,\phi_{\hat n}(u)\,\Delta\,\ell .
$$

Here $n_{\rm mol}$ is the molecular number density in m$^{-3}$ and $\ell$ is the segment length in m. In occupation units define the integrated spontaneous term $Q=a\,\phi_{\hat n}(u)\,f_u\,\ell$. For incoming occupation $n_{\rm in}$ the outgoing and segment-averaged occupations are

$$
\begin{aligned}
n_{\rm out} &= e^{-\tau} n_{\rm in}+\beta(\tau)Q, \\
n_{\rm mean} &= \beta(\tau)n_{\rm in}+\gamma(\tau)Q, \\
\beta(\tau)&=\frac{1-e^{-\tau}}{\tau},
\qquad
\gamma(\tau)=\frac{1-\beta(\tau)}{\tau}.
\end{aligned}
$$

The stable limits at zero optical depth are $\beta=1$ and $\gamma=1/2$. Emissivity and opacity enter independently, so a transparent segment can still emit. At the boundary the input is $[\exp(h\nu_0/k_B T_{\rm bg})-1]^{-1}$ with the physical zero-temperature limit.

During upstream propagation, the solver evaluates $T=\exp(-\tau)$ explicitly, preserving small transmitted signals and $dT/d\tau=-T$ even if $1-T$ rounds to one. For $0\leq\tau<1/4$ it evaluates $\beta$ as $\sum_{k=0}^{p}(-\tau)^k/(k+1)!$ with $p=12$ in FP64 and $p=6$ in FP32. The first omitted term bounds the absolute truncation error by $1.8\times10^{-19}$ and $1.6\times10^{-9}$, respectively, before roundoff. At larger depths it reuses $T$ in $(1-T)/\tau$. The target chord still uses the separate joint evaluation of $\beta,\gamma$ for its mean occupation. [Formal solution](references/README.md) · [Implementation](../jaxpolrt/nonlocal_transport.py)

The Gaussian and angular average of $n_{\rm mean}$ is $\bar n$. For a fixed $\bar n$ the downward and upward radiative rates are $A_{ul}(1+\bar n)$ and $A_{ul}r\,\bar n$. The net downward contribution to the rate equations is $A_{ul}(f_u-\Delta\bar n)$. The local segment contributes $\Delta\gamma Q=f_u(1-\beta)$ ray by ray. Substituting this identity gives the same radiative balance through

$$
A_{ul}\left[f_u\,\langle\beta\rangle-\Delta\,\langle\beta\,n_{\rm in}\rangle\right],
$$

where brackets denote the angular and profile average. The solver uses this local contribution to the Lambda operator when updating the populations. It treats the incoming remote radiation from the preceding iterate and the same-cell spontaneous term through the analytic segment factor. At convergence the full occupation including the same-cell emission is used to evaluate the physical rate balance.

Downward collisional rates are supplied per molecule in s$^{-1}$. The solver reconstructs upward rates using detailed balance, $C_{lu}=C_{ul}r\,\exp[-(E_u-E_l)/(k_B T_{\rm gas})]$. In the catalog workflow, the downward rates use the retained LAMDA tables and collider number densities derived from the abundances relative to H$_2$. The camera's `transitions` setting selects observed lines only. All radiative rows between retained levels enter the population calculation.

## Convergence and differentiation

Each global iteration evaluates the transport with the current fractions and solves the normalized local rate matrices. The returned diagnostic for each cell is the largest level imbalance divided by its total positive population rate turnover, with a numerical floor against zero turnover. The global gate requires that the maximum relative change between iterates be within `tolerance`, and that the physical balance residual and fraction sum error be within five times `tolerance` in every cell. It also checks nonnegative fractions and occupations, passive opacities in occupied cells, and valid inputs and spectral coverage. Trial iterations clip negative opacity to the passive limit. At zero net extinction the transport uses the derivative from the passive side. The final acceptance check still applies the original signed population difference. The solver retains its diagnostic scalars and balance errors and replaces all fraction and occupation arrays with NaNs after a failed check. The CLI reports a failed non-local excitation before publishing the archive.

The JVP and VJP differentiate the converged rate equations $F(f,\theta)=0$. The JVP solves $F_f\,\dot f=-F_\theta\,\dot\theta$ and the reverse pass solves the transposed system. The checked matrix-free GMRES solves verify their residuals separately from the nonlinear solve using the relative residual of the original linear equation. A valid primal can therefore have an invalid derivative when the tangent or transpose solve reaches its iteration limit. The derivative keeps geometry, angular and spectral sample counts, and the vacuum topology fixed. Cells with both zero molecule density and zero downward collision rates are treated as empty, have zero fractions by convention, and transmit radiation through their zero-opacity path. A derivative across the creation of a molecular and collisional medium in such a cell requires a separate limiting calculation.

Use FP64 for quantitative convergence and derivative checks. Applications should verify angle, frequency, spatial and iteration convergence separately. Match the forward observable and its discretization before interpreting a comparison of JVPs or VJPs. An exact solve of the discrete balance equations certifies the stated model at its sampling resolution.

### Local rate blocks in the implicit solve

Strongly coupled rotational levels can make GMRES apply the expensive radiation operator many times. The Cartesian solver automatically constructs a block diagonal right preconditioner $P$ with one normalized rate matrix per cell. Each block uses the supplied collision rates, spontaneous emission and the blackbody bath. In this auxiliary calculation the escape factor is one and the photon occupation is the background occupation. Empty cells use identity blocks. The converged populations, both derivative operators and the residual tests still include the complete spatial and spectral exchange.

Writing $J=F_f$, the tangent calculation solves $J P^{-1} y=b$ and returns $P^{-1}y$. The adjoint solves $J^T P^{-T} z=g$ and returns $P^{-T}z$. The two applications use the same pivoted LU factors with opposite solve orientations. A block falls back to the identity if any factor is nonfinite or a pivot magnitude is at most $\sqrt{\epsilon}$ in the normalized system. This check protects the numerical solve. The physical rates, including their density and temperature dependence, are differentiated through $F$. The preconditioner itself is held fixed because it cancels out of the exact solution. After the original relative residual test at unit right-hand-side scale, a nonfinite rescaled vector invalidates the whole derivative.

This is automatic for Python, TOML and CLI runs. Factoring the blocks adds $O(N L^2)$ storage for $N$ cells with $L$ levels, and can save repeated full-grid transport evaluations in a JVP or VJP. Forward-only runs do not need the factors. The gain depends on the rate hierarchy and radiation coupling. [Rate model and GMRES references](references/excitation.md#non-local-transport-and-differentiation) · [Independent three- and six-level CO checks](../benchmarks/results/extreme_multiline_report.json) · [Transpose and overflow regression](../tests/test_population_integrity.py)

The [independent SciPy benchmark](../benchmarks/nonlocal_cartesian.py) solves the full rate equations on a $2\times2\times3$ cloud. With `--levels 6 --streamed`, all five CO lines share one excitation state. Four peak optical depths exceed one and the fifth is about 0.27. The largest errors across lines in the spectrum and its directional derivative were $7.59\times10^{-11}$ and $3.44\times10^{-9}$ or less, each relative to the corresponding reference peak. The projected adjoint for a population in a different cell agreed within $6.05\times10^{-10}$. This comparison uses the same discrete angular and spectral grids on both sides.

For a weak response, vary `linear_tolerance` independently of the nonlinear tolerance. Right preconditioning changes the intermediate GMRES iterates. Agreement with a previous approximate solution can be worse than the residual target, particularly if the observable samples an ill-conditioned mode. Compare the same quantity after tightening the tolerance on both calculations. [Residual and gradient comparisons](../benchmarks/results/extreme_multiline_report.json)

### Memory for implicit derivatives

For a 3D line model, set `krylov_restart = 16` under `[lines.co.nonlocal_excitation]`, pass `--set lines.co.nonlocal_excitation.krylov_restart=16`, or supply `krylov_restart=16` to `solve_nonlocal_cartesian`. Substitute your own line name for `co`. The positive integer is static. Omitting it keeps JAX incremental GMRES with 32 steps per cycle.

Setting it selects the [row-oriented GMRES implementation](../jaxpolrt/_krylov.py) shared with scattering. It stores up to $m$ basis vectors as rows, plus the next direction, for $m$ steps per cycle. Projection uses two passes of classical Gram–Schmidt. Givens rotations estimate the residual during a cycle. Both orientations check the physical residual after the update. A smaller $m$ reduces the $O(mNL)$ basis storage, can require more radiation evaluations and can exhaust the cycle budget. The memory for preconditioning and transport remains. If a derivative is nonfinite, examine convergence, increase the basis or cycle budget and recheck the same observable. The option does not affect forward-only iterations. See the [M23 measurements](../benchmarks/cats_co_depth.md).

## Low-level Python API

Supply fixed open Cartesian geometry through `cell_size_m` to generate paths in device blocks. The usual TOML workflow uses this option. Pass `paths=RayPaths(...)` instead for custom characteristics. The forward and reverse calculations use JAX arrays for material properties, coefficients and radiation fields.

For multiple streamed batches with more than one target per batch, the oblique solver groups targets by distance to the upstream box boundary. Rays of similar lengths finish together. Empty tail steps can then be skipped for the entire batch. The solver restores the cell order before angular accumulation. The per-direction permutation uses $O(N)$ additional space for $N$ voxels. Segment order, chord lengths and quadrature are unchanged. The reverse pass recomputes local attenuation from the saved incident state. [Scaling and independent checks](../benchmarks/extreme.md#streamed-co-transport)

With generated paths and a fixed host NumPy array of signed coordinate unit vectors, each direction propagates through every column once per spectral tile and evaluates the same full-cell average occupation at each layer. `ray_batch_size` bounds the number of columns in a block in this case. General quadratures and dynamic direction arrays use target-ray blocks. Choose the angular rule by convergence of the excitation and camera observables. Six signed axes are useful for transport checks, while a molecular cloud can require finer angular sampling.

```python
import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import solve_nonlocal_cartesian

jax.config.update("jax_enable_x64", True)
shape = (2, 2, 2)
directions = np.concatenate((np.eye(3), -np.eye(3)))
angle_weights = np.full(6, 4 * np.pi / 6)


def populations(molecule_density_m3):
    return solve_nonlocal_cartesian(
        level_energies_k=jnp.array([0.0, 5.5319]),
        level_weights=jnp.array([1.0, 3.0]),
        upper_level=jnp.array([1]),
        lower_level=jnp.array([0]),
        frequency_hz=jnp.array([115.271202e9]),
        einstein_a_s=jnp.array([7.203e-8]),
        collision_down_s=jnp.array([[0.0, 0.0], [2e-7, 0.0]]),
        molecule_density_m3=molecule_density_m3,
        sigma_velocity_m_s=120.0,
        temperature_k=14.0,
        channel_velocity_m_s=jnp.linspace(-1200, 1200, 81),
        directions=directions,
        angle_weights=angle_weights,
        cell_size_m=1e14,
    )


density = jnp.full(shape, 2e5)
solution = jax.jit(populations)(density)
if not bool(solution.converged):
    raise RuntimeError("non-local populations did not meet the acceptance checks")
print(solution.fractions.shape)
```

This two-level example uses prescribed rates and the coarse six-axis direction rule to demonstrate the API. For application runs use a physical collision catalog and a converged angular rule. In the low-level solver, `level_energies_k` are $E/k_B$ in kelvin and `upper_level`/`lower_level` are zero-based array indices. Catalog IDs in the TOML configuration are one-based. `collision_down_s` ends in two level axes ordered `(from, to)`. Only downward off-diagonal rates are supplied. `molecule_density_m3` supplies the three-dimensional grid, and other material fields broadcast over it. Use `velocity_m_s` with world XYZ components for a general flow. A scalar denotes a uniform world $+z$ velocity component. `velocity_variance_m2_s2` is an optional XYZ vector of diagonal variances. A scalar variance has the same contribution in each direction. `background_temperature_k` is a nonnegative scalar with default 2.725 K.

Alternatively pass `velocity_covariance_m2_s2=Sigma` with shape `(..., 3, 3)` in world XYZ, m²/s². Omit the diagonal argument. Supply finite symmetric positive semidefinite tensors with nonnegative diagonals. The projected variance is nᵀΣn for every unit photon direction, added once to `sigma_velocity_m_s**2`. Host inputs are checked before transport. Invalid traced values invalidate the solve. Symmetry and eigenvalues allow roundoff of 32 machine epsilons times each matrix's largest absolute entry. For differentiation, vary symmetric entries together within the positive definite interior or parameterize Σ as L Lᵀ. A null projected variance lies on the boundary.

| Result | Shape and use |
| --- | --- |
| `fractions` | `(nx, ny, nz, level)`. Normalized fractions in populated cells. Multiply by the molecule number density for camera coefficients. |
| `mean_photon_occupation` | `(nx, ny, nz, transition)`. Angular and profile-averaged, dimensionless occupation in the radiative array order. |
| `iterations` | Scalar number of global nonlinear population updates. |
| `relative_balance_error` | `(nx, ny, nz)`. Per-cell physical rate residual. |
| `converged` | Scalar flag covering the entire scene. |
| `minimum_profile_coverage`, `maximum_profile_coverage` | Scalar extrema of the raw profile areas before normalization. |

For named groups, `prepare_nonlocal_geometry(config, fields)` prepares the path state used by `render_forward(..., nonlocal_geometry=geometry)`. Prepare the line catalogs and any oblique camera with their existing helpers. The shared `run_forward` and CLI handle those preparations. [Configuration and output tutorial](tutorials/nonlocal-3d.md)

## Configuration controls

The `[lines.<name>.nonlocal_excitation]` table is required for `mode = "nonlocal"` or `mode = "zeeman_nonlocal"`. Keep the excitation settings in this table and the camera's receding-positive channel settings in the line or observation table. `background_temperature_k` and `collider_fractions` belong to the line table, which also accepts `levels` to keep the first catalog levels. A non-local calculation uses true geometric path lengths between cells.

| Key in `nonlocal_excitation` | Default | Meaning |
| --- | --- | --- |
| `velocity_min_m_s`, `velocity_max_m_s` | Required | Endpoints of the excitation grid in signed frequency-offset velocity. |
| `channels` | Required | Number of evenly spaced excitation samples, including both endpoints. Supply at least two. The low-level Python API also accepts a nonuniform grid. |
| `polar_order`, `azimuth_count` | `4`, `8` | Gauss–Legendre nodes in direction cosine and uniform azimuths over the full sphere. |
| `directions`, `weights_sr` | Generated rule | Optional paired arrays of unit XYZ directions and strictly positive weights summing to $4\pi$. The pair overrides the generated rule. |
| `ray_batch_size` | `64` | Maximum number of target rays in a spectral transport block. |
| `chord_order` | `1` | Integer 1–6. One streams the central chord. Higher orders integrate transverse positions inside each target voxel. |
| `chord_layout` | `"compact"` | Flatten chords into the angle axis or use `"grouped"` (order ≥ 2) to reuse each direction's profile. |
| `spectral_batch_size` | `64` | Maximum excitation channels per profile and transport tile. The full grid and quadrature weights are retained. |
| `minimum_profile_coverage` | `0.995` | Lower endpoint of the profile area acceptance interval. The upper endpoint is `2 - minimum_profile_coverage`. |
| `max_iterations` | `500` | Maximum number of global population iterations. |
| `tolerance` | `2e-10` in FP64, `2e-5` in FP32 | Relative population update target. |
| `linear_tolerance` | `tolerance` | Relative residual target for the implicit tangent and transpose solves. |
| `linear_max_iterations` | `16` | Maximum GMRES restart cycles. |
| `krylov_restart` | omitted | Positive step limit per cycle for row-oriented GMRES. |

On the command line, a change like `--set lines.co.nonlocal_excitation.channels=161` affects the population solver. To change the observation channels, set the separate `line_channels` key in the active line or observation table. For local comparison, set the line's `mode` to `"escape_probability"`, clear the non-local table with `--set lines.co.nonlocal_excitation=false`, and supply `escape_length_m`. [Complete TOML examples](tutorials/nonlocal-3d.md)

## Working memory and scaling

With $N$ cells, $A$ directions, $L$ padded segments per path, $C$ excitation channels, $T$ radiative transitions and $B$ rays per block, the open-grid solver stores one characteristic template per direction, $O(AL)$. It translates each template to blocks of $B$ voxel centres and truncates it at each target's exact box exit. A live path block uses $O(BL)$ storage. Explicit `paths` still use $O(ANL)$ indices and lengths. The radiation sweeps stage one direction and transition at a time. For a tile of $S$ channels the per-segment radiation state scales with $BS$ and the profile for one direction scales with $NS$. The tiles retain the original spectral weights and are combined before profile normalization. The rate and population fields still scale with the whole grid.

A transport pass scales approximately as $O(TANLC)$, plus independent dense rate solves in each cell. The implicit tangent and adjoint solves repeatedly apply the linearized radiation and rate operators, and their cost depends on conditioning and the linear tolerance. Checkpointing recomputes transport intermediates in the reverse pass. It does not save every nonlinear iterate. Static path storage, compilations and actual peak memory remain important when increasing grid side length or angular resolution. For a larger cloud, quantify performance at the same angular and spectral accuracy as the independent reference. [Tutorial and convergence workflow](tutorials/nonlocal-3d.md)
