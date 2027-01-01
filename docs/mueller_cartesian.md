# Tabulated Cartesian Mueller scattering reference

English · [简体中文](mueller_cartesian.zh-CN.md)

The tabulated solver propagates Stokes IQUV through a Cartesian cloud whose dust absorption, scattering, temperature and phase matrices are supplied by the user. A phase table can represent a randomly oriented, mirror-symmetric ensemble whose response depends on scattering angle and frequency. The optional `[illumination]` mode uses the same data files, sources, camera and archive as the analytic Rayleigh mode. [Runnable tutorial](tutorials/tabulated-mueller.md) · [Illumination workflow](forward.md#illumination-from-toml-and-model-files) · [Phase matrix references](references/scattering.md)

## Optical coefficients and phase file

Select `phase_function = "mueller"` in `[illumination]` and give `optical_model` as a path relative to the scene TOML. The default `phase_function = "rayleigh"` selects the analytic Rayleigh solver. The optical model for Mueller scattering is a NumPy `.npz` archive with the following arrays.

| Array | Shape | Meaning |
| --- | --- | --- |
| `frequency_hz` | `(n_frequency,)` | Strictly increasing positive table frequencies in Hz. They must cover the requested illumination bands. |
| `kappa_abs_m2_kg` | `(n_frequency,)` | Nonnegative *absorption* mass opacity. |
| `kappa_sca_m2_kg` | `(n_frequency,)` | Nonnegative total *scattering* mass opacity. Its angular dependence is represented separately. |
| `scattering_cosine` | `(n_mu,)` | Strictly increasing $\mu=\hat{k}_{\rm in}\cdot\hat{k}_{\rm out}$. Include both endpoints $-1$ and $+1$. The same grid applies to every band. |
| `mueller_matrix` | `(n_frequency, n_mu, 4, 4)` | Signed, real, dimensionless phase matrices. Rows are outgoing IQUV and columns are incoming IQUV, both in the scattering-plane basis below. |

The two opacities use the mass basis of the input density. The rates in the transport equation are $\alpha_\nu=\rho\kappa_{\rm abs}$ and $\sigma_\nu=\rho\kappa_{\rm sca}$, both in m$^{-1}$. Extinction is the scalar sum $\chi_\nu=\alpha_\nu+\sigma_\nu$. Thermal emissivity uses $\alpha_\nu B_\nu(T)$ in Stokes I. Supply the dust temperature through the existing illumination settings or array inputs. Grain composition, size distribution, and their effect on the optical table come from the supplied model.

The phase matrices are normalized so that the differential scattering operator is $\sigma_\nu P_\nu/(4\pi)$ per steradian. For a single unpolarized incident beam its total scattered power is set by

$$
\frac{1}{4\pi}\int_{4\pi}P_{11}\,\mathrm d\Omega_{\rm out}
=\frac12\int_{-1}^{1}P_{11}(\mu)\,\mathrm d\mu=1.
$$

If the table comes from a differential cross section, convert it to a dimensionless phase matrix using $4\pi$ divided by the corresponding total scattering cross section. For an already relative angular table, divide **every entry** in a frequency band by the trapezoid integral $\frac12\sum_i (\mu_{i+1}-\mu_i)(P_{11,i}+P_{11,i+1})/2$ before saving. The latter operation fixes the phase normalization while leaving the chosen total mass scattering opacity in its own array. A tabulated Rayleigh polynomial can differ slightly from its analytic normalization because the solver uses its piecewise-linear interpolant.

The host function `validate_mueller_table` tests that integral in each band within an absolute tolerance of $10^{-6}$. It preserves the supplied entries. Linear interpolation in frequency is restricted to the table support. Linear interpolation in angle uses a common bracket for all elements of the matrix. These interpolants are convex combinations of the supplied matrices, so admissibility and the continuum normalization are preserved up to input roundoff. Resolve a narrow forward lobe in the table itself and in the separate angular quadrature. Use `[run] precision = "float64"` if closely spaced cosine nodes coincide in FP32.

Native scenes can supply `illumination_scattering_cosine` and `illumination_mueller_matrix` as fields. Supply a single `(n_mu, 4, 4)` table, a singleton frequency axis, or one table per configured band in order. When using this interface without `optical_model`, specify the opacities through the configuration or through the native opacity arrays. Call `prepare_forward_illumination(config, fields)` once for a fixed setup, then pass it as `illumination=` to subsequent calls to `render_forward`. The prepared cosine grid stays fixed. Values of the matrix, opacity, temperature, stellar luminosity and boundary intensity can vary continuously in those calls. Validate a replacement table before JAX tracing or parameterize it as a convex mixture of already validated tables. Preparation copies the cosine nodes. A different grid supplied to a prepared calculation raises a geometry error in eager mode. When the nodes are dynamic JIT inputs, a mismatch marks the solve unconverged and invalidates the diffuse image and phase derivatives. This check does not validate replacement matrix values. Rebuild preparation after changing the cosine grid or ray geometry. [Continuous forward parameters](forward.md#continuous-forward-parameters)

### Supported matrix family

Each angular sample has the mirror-symmetric form below. The symbols here refer to matrix entries rather than opacities.

$$
P(\mu)=\begin{pmatrix}
a & b & 0 & 0\\
b & c & 0 & 0\\
0 & 0 & d & e\\
0 & 0 & -e & f
\end{pmatrix}.
$$

The input validator checks the block pattern, $P_{11}\geq0$, and physically realizable scattering at each frequency and angle. In coherency language, a physical mixture of Jones maps has a positive semidefinite Cloude or Choi matrix. For this block family the lowest eigenvalues of the two blocks, up to a positive normalization, are

$$
\lambda_1=\frac{a+c}{2}-\sqrt{b^2+\left(\frac{d+f}{2}\right)^2+e^2},
\qquad
\lambda_2=\frac{a-c-|d-f|}{2}.
$$

Both are checked for nonnegativity within floating-point tolerance. The block, endpoint and realizability checks use a per-matrix scale-relative tolerance of $5\times10^{-7}$ to allow roundoff in FP32 optical tables. This checks sampled matrices, while resolution tests determine how well the interpolant represents the underlying particle model.

The scattering plane is undefined exactly at forward and backward scattering. The endpoints must give the same sky-to-sky operator for all choices of that plane. At both endpoints $b=e=0$. At $\mu=+1$, $c=d$. At $\mu=-1$, $c=-d$ because the two transverse bases rotate with opposite senses around their photon axes. These conditions are also checked when loading a table. Aligned grains with direction- or polarization-dependent extinction, general separate incident and outgoing azimuths, and frequency redistribution lie outside this angle-only model.

## Photon directions and Stokes bases

Incoming and outgoing directions are unit vectors in world XYZ and point along photon travel. A ray path starts at its target and traces upstream, opposite to that direction. For a sky reference $\hat{x}$ perpendicular to a photon vector $\hat{k}$, $\hat{y}=\hat{k}\times\hat{x}$. Positive Q denotes linear polarization along $\hat{x}$, and positive U is oriented at $45^\circ$ from $\hat{x}$ toward $\hat{y}$. The coherency convention is $2J_{12}=U-iV$. In particular, a table in which V has the opposite sign must be converted on both its input and output axes. Multiplication by $\operatorname{diag}(1,1,1,-1)$ on each side performs this conversion.

The phase table has positive Q **perpendicular to the scattering plane** on both sides. The first axis on each side is the normalized $\hat{k}_{\rm in}\times\hat{k}_{\rm out}$, and its second axis follows the appropriate photon direction. A table using positive Q parallel to the plane can be converted by multiplication on both sides by $\operatorname{diag}(1,-1,-1,1)$ when that is the only convention difference. With the supported block layout, the signed $e=P_{34}$ contributes to $U_{\rm out}$ through $+e V_{\rm in}$ and to $V_{\rm out}$ through $-e U_{\rm in}$. Keep these signs when converting between external table conventions.

For a passive rotation of the first sky axis toward its second axis by $\psi$, $Q+iU$ transforms by $e^{-2i\psi}$ and I and V stay invariant. Let $R(\psi)$ denote that Stokes rotation and let $\psi_{\rm in}$ and $\psi_{\rm out}$ give the angles from each sky frame to the corresponding plane frame. The discrete sky-to-sky operator is

$$
P_{\rm sky}(\hat{k}_{\rm out},\hat{k}_{\rm in})
= R(-\psi_{\rm out})\,P(\mu)\,R(\psi_{\rm in}).
$$

`mueller_phase_matrix(incoming_direction, outgoing_direction, scattering_cosine, mueller_matrix, *, incoming_sky_x=None, outgoing_sky_x=None)` evaluates this operator for a one-band table. The vectors broadcast in their leading axes and end in XYZ. The result has those broadcast axes followed by `(4, 4)`. The default sky reference is world $+x$ projected transverse to the photon direction, with $+y$ as the fallback on a parallel ray. Supplied sky references are also projected and must have a nonzero transverse component. At collinearity the code uses a transverse reference to pick a plane axis. The endpoint constraints make the physical result independent of that choice. `mueller_unpolarized_phase` computes just the first column for direct unpolarized stars. [Forward camera basis](forward.md#observer-convention)

## Discrete transfer and source bookkeeping

For direction $i$ in one cell, let $S_i$ be the diffuse Stokes specific intensity there. Let $F_s$ denote the attenuated monochromatic flux from point source $s$ at the cell, and let $k_s$ be its photon direction. The vector $e_I=(1,0,0,0)^\mathsf{T}$ selects unpolarized light. The piecewise-constant emitted and scattered source per metre is

$$
j_i=\alpha B_\nu(T)e_I
  + \frac{\sigma}{4\pi}\sum_j w_j P^{\rm sky}_{ij} S_j
  + \frac{\sigma}{4\pi}\sum_s F_s P^{\rm sky}(k_i,k_s)e_I.
$$

Here $w_j$ are positive diffuse solid-angle weights in steradians and sum to $4\pi$. For a direct star $F_s$ is already integrated over its unresolved angular beam. Apply no diffuse quadrature weight to that beam. Its unscattered path sees full $\alpha+\sigma$ extinction. The point-source term supplies scattering injection, and the diffuse solution transports subsequent scattering events. If the star lies in the camera aperture, the configured workflow adds its attenuated unresolved image separately. A diffuse camera image includes scattered light, thermal emission and transmitted diffuse boundary light. Use the configured face map for unpolarized boundary illumination. To prescribe polarized boundary light, pass IQUV directly through the Python solver and renderer.

An upstream path uses C-order flattened XYZ cell indices and near-to-far segment lengths from the cell centre or camera entry. The optical depth of a constant segment of length $\ell$ is $\tau=\chi\ell$. Rays propagate the contribution of its source using

$$
S_{\rm exit}=e^{-\tau}S_{\rm entry}
         +j\,\ell\frac{1-e^{-\tau}}{\tau}.
$$

The factor multiplying $j\,\ell$ tends to one at zero optical depth. A camera can evaluate the contrast relative to its own unattenuated incident Stokes vector using the attenuated difference $\operatorname{expm1}(-\tau_{\rm total})S_{\rm boundary}$. This retains small contrasts at low depth. The diffuse solve samples the field at each cell centre. The model is spatially piecewise constant, so spatial refinement and angular refinement both affect the physical accuracy.

For applications that use continuum illumination in a local molecular rate balance, the total angle-averaged Stokes I consists of the weighted diffuse Stokes I and the direct contribution $\sum_s F_s/(4\pi)$. Camera outputs evaluate the source in the selected viewing direction and its sky basis. [Point-source geometry and file workflow](forward.md#illumination-sources)

## Angular conservation and solver residual

The file integral controls the *continuous* scattering normalization. A separate diagnostic measures the discrete angular rule on the sky-to-sky matrices. For each incident ordinate $j$ form

$$
a_{j\beta}=\frac{1}{4\pi}\sum_i w_i P^{\rm sky}_{ij,I\beta}
                -\delta_{I\beta},
\qquad
\epsilon_\Omega=\max_{j,\beta}|a_{j\beta}|.
$$

The target outgoing-power row is $(1,0,0,0)$. Its first component measures integrated unpolarized power, and the remaining components measure spurious polarization dependence of that power in the sampled rule. The solver uses the supplied phase and weight normalization directly. The dimensionless `angular_conservation_error` measures diffuse angular quadrature only. The archive stores it per frequency as `illumination_angular_conservation_error`. Inspect this error along with observables when refining the number and placement of ordinates. Concentrated forward scattering can require many more angles than the six default Cartesian directions. In an optically thick, high-albedo cloud, a small per-scatter power error can accumulate over many scatterings. Angular refinement matters especially where the fractional absorption $\alpha/(\alpha+\sigma)$ is comparable to the quadrature error.

At fixed material the discrete transfer equation is $A S=b$, where $A=I-\Lambda\mathcal{S}$. Segment attenuation and geometric factors are in the formal transport $\Lambda$, and $\mathcal{S}$ is the local angular scattering operation. The source vector $b$ includes the boundary, thermal and direct-star scattering contributions. By default, GMRES solves the diffuse linear equation with a diagonal preconditioner built from same-angle, same-cell coupling. The reported `relative_residual` measures the unpreconditioned forward equation, separately from angular conservation. A small residual says that the discrete transport equation has been solved to the requested accuracy. Its accuracy as a cloud model also depends on spatial resolution, optical and spectral interpolation, and angular quadrature.

The solver rejects a Stokes field that violates $I\geq\sqrt{Q^2+U^2+V^2}$ beyond a tolerance scaled to the solved intensity and linear-solver accuracy. It also rejects same-angle, same-cell intensity feedback of one or more, including in a dark scene. A normalized but severely undersampled forward lobe can trigger this condition. The physical checks leave the equation residual available and mark the Stokes field invalid. Angular convergence of positive solutions still requires refinement. [Invalid transport regression](../tests/test_mueller_workflow.py)

The implicit tangent solves $A\,\dot S=\dot b-\dot A\,S$, and the VJP solves the transposed system for the chosen observable. Each independently checks the relative residual in the original linear equation. A failure makes the corresponding values or derivatives nonfinite. The residual and angular diagnostic are excluded from differentiation, as is the preconditioner. The primal solution retains its residual and exposes a convergence flag. The CLI checks convergence before writing the archive. With the low-level API, check `converged` before using physical values. Keep the ray topology, angular ordinates and sample counts fixed for differentiation. Vary optical or phase values within the physical domain, for example through a normalized mixture of admissible phase tables.

## Low-level Python API

The low-level API solves a single frequency. `absorption`, `scattering` and `thermal_intensity` must collectively broadcast to the material grid `(nx, ny, nz)`. The thermal value is the unpolarized source intensity in W m$^{-2}$ Hz$^{-1}$ sr$^{-1}$, before multiplying by the absorption coefficient. `directions` has shape `(n_angle, 3)` and `weights` has shape `(n_angle,)`. Build `paths` using `cell_center_ray_paths(shape, cell_size_m, directions)` outside JIT. The path arrays have axes `(angle, flat_cell, segment)`. Supply a previously validated one-band phase table.

```python
import jax
import jax.numpy as jnp
import numpy as np

from jaxpolrt import cell_center_ray_paths, solve_mueller_cartesian

jax.config.update("jax_enable_x64", True)
shape = (2, 2, 2)
directions = np.concatenate((np.eye(3), -np.eye(3)))
weights = np.full(6, 4 * np.pi / 6)
paths = cell_center_ray_paths(shape, 1e14, directions)

# Isotropic depolarizing phase for an API smoke test.
cosines = jnp.array([-1.0, 1.0])
phase = jnp.zeros((2, 4, 4)).at[:, 0, 0].set(1.0)
absorption = jnp.full(shape, 2e-15)


@jax.jit
def solve(scattering):
    return solve_mueller_cartesian(
        absorption, scattering, 1e-16, directions, weights, paths,
        cosines, phase,
    )


solution = solve(3e-15)
if not bool(solution.converged):
    raise RuntimeError("scattering transport did not converge")
print(solution.intensity.shape, solution.angular_conservation_error)
```

| Optional solver input | Shape and use |
| --- | --- |
| `incident_stokes` | Broadcastable to `(n_angle, flat_cell, 4)`. For angle-specific but spatially uniform boundary values, supply `(n_angle, 4)` or `(n_angle, 1, 4)`. The canonical sky axes apply separately to each angle. Use physical Stokes intensities with $I\ge\sqrt{Q^2+U^2+V^2}$. The default is vacuum. |
| `direct_flux`, `direct_directions` | Paired unpolarized point-source fluxes `(n_source, nx, ny, nz)` and unit directions `(n_source, nx, ny, nz, 3)`. Use attenuated fluxes from `point_source_flux` at this frequency. |
| `tol`, `maxiter` | Relative residual tolerance (default $10^{-10}$ in FP64 and $10^{-6}$ in FP32) and maximum GMRES restart cycles (default 32). Treat these as static options when tracing. |
| `linear_solver`, `krylov_restart` | Default `"gmres"` keeps up to 24 basis vectors per cycle. Set a shorter restart or select `"bicgstab"` or [`"source_iteration"`](scattering_scalability.md#source-iteration) to save memory. For source iteration the restart length multiplies the sweep budget. |
| `mueller_preconditioner` | Default `"diagonal"`. Try `"isotropic"` for local trapping or `"diffusion"` for spatial coupling (GMRES or BiCGSTAB). |
| `mueller_active_cells` | Optional upper bound on nonzero scattering cells per band, GMRES only. [Mueller solver controls](scattering_scalability.md#mueller-solver-controls) |
| `mueller_angular_rank` | Optional GMRES basis rank per cell, 1 to four times the direction count. The full field and residual are retained. |

The result provides `intensity` on `(n_angle, nx, ny, nz, 4)` in the canonical sky bases, `relative_residual`, `angular_conservation_error` and `converged`. The diffuse angular field excludes the unscattered point-source beams themselves. To render a parallel view call `render_mueller_cartesian` with the material, angular solution, input directions and weights, camera direction and paths, and one-band phase table. `sky_x` selects the camera's positive-Q reference. Supply the same direct source fields that entered the diffuse solve. The camera's optional `incident_stokes` is evaluated on its own rays in its sky basis. `return_contrast=True` returns `(absolute, contrast)`.

When tiling many camera rays, compute `mueller_cartesian_emissivity` once per viewing direction. It combines the diffuse field, thermal source, phase table and optional direct beams into a cell-grid emissivity with trailing IQUV. Pass that emissivity, scalar extinction and camera path tiles to `render_mueller_emissivity`. This avoids repeating the angular scattering calculation for every image tile. The configured forward workflow handles the band loop and camera preparation.

### Camera emissivity without the complete angular field

For a single camera, `solve_mueller_camera` takes the same material, quadrature, path and illumination inputs. Give `direction` the photon propagation vector **towards the observer**. `sky_x` is the positive-Q axis. Count every cell where `sigma` is nonzero in `capacity`. The following fragment assumes array-valued coefficients on the same XYZ grid and precomputed camera rays.

```python
from jaxpolrt import render_mueller_emissivity, solve_mueller_camera

source = solve_mueller_camera(
    alpha, sigma, thermal, directions, weights, paths, cosine, table,
    direction=photon, sky_x=sky_x, mueller_active_cells=capacity,
)
if not bool(source.converged):
    raise RuntimeError("Invalid Mueller camera solution")
image = render_mueller_emissivity(alpha + sigma, source.emissivity, camera_paths)
```

`source.emissivity` has shape `(nx, ny, nz, 4)`. Reuse it across all ray tiles for that view. Pass the diffuse incident field to the solver and the camera boundary to the renderer. Add any direct stellar image separately. In configured runs set `illumination.mueller_camera_only = true` and `illumination.mueller_active_cells`. [Requirements, derivative scope and residual](scattering_scalability.md#one-camera-with-localized-scattering)

## Working memory and scaling

For $N$ cells, $A$ diffuse directions and up to $L$ segments per cell-centre ray, explicit paths store $O(ANL)$ indices and lengths. An open regular grid can use `cell_size_m` with bounded batches controlled by `ray_batch_size`. Axial sweeps cost $O(AN)$ for the formal transport. General oblique sweeps cost approximately $O(ANL)$. The diffuse state still carries $4AN$ intensities and the number of Krylov vectors is controlled by `krylov_restart`. The angular scattering source costs about $O(NA^2)$. By default it reuses buffers direction by direction. With `oblique_sweep=True` and `cell_size_m`, one matrix product forms all directions together. A uniform boundary is stored once per ordinate. [Propagation and memory limits](scattering_scalability.md#oblique-sweeps) [Illumination memory controls](forward.md#illumination-memory-controls)

## Independent checks

The independent benchmark uses a finite-depth Cartesian cube, a star and polarized boundary illumination. It compares the complete angular field, the camera's absolute Stokes and contrast, and the derivatives of five physical controls. [Benchmark and reproduction command](../benchmarks/milestones.md#m21a-validation-for-tabulated-polarized-scattering) · [Numerical and resource report](../benchmarks/results/mueller_cartesian_report.json)

The [fixed-grid regression](../tests/test_mueller_grid.py) uses an oblique camera and one illuminated face. Its phase table mixes a complete depolarizer with Jones maps of opposite relative phase at two interior nodes. The independent reference transports complex coherencies by scattering order, interpolating after each Jones transformation. The first scatter polarizes the beam linearly. Subsequent scattering in other planes produces circular polarization, testing the sign of V and the sky rotations. Agreement tests the six axial ordinates at prescribed temperature only. Even a vanishing discrete energy defect does not establish angular convergence.
