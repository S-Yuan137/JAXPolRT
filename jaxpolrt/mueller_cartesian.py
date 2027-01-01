"""Full-Stokes discrete-ordinate scattering with user-supplied phase matrices."""

from math import prod
from operator import index
from typing import NamedTuple

from jax import Array, checkpoint, lax, linear_transpose
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from jax.typing import ArrayLike

from .mueller_phase import mueller_phase_matrix, mueller_unpolarized_phase
from .rayleigh_cartesian import (
    _angular_rule, _compact_volume_transport, _direction_valid, _integrate, _material_fields, _path_integrals,
    _prepare_volume_paths, _volume_paths_valid,
)
from ._mueller_camera import MuellerCameraResult, _solve_camera_sources
from ._diffusion import _diffusion_inverse
from ._parallel import map_ordinates, transport_mesh
from ._krylov import _solve_scattering_linear
from .rayleigh_slab import _exponential_integrals, _nonnegative, _normalized_weights
from .streamed_cartesian import is_cartesian_axis_rule


class MuellerCartesianResult(NamedTuple):
    """Diffuse Stokes ordinates, equation residual and angular energy diagnostic."""

    intensity: Array
    relative_residual: Array
    angular_conservation_error: Array

    @property
    def converged(self):
        """Whether the implicit solve returned usable Stokes ordinates."""
        return jnp.all(jnp.isfinite(self.intensity))


def _point_inputs(flux, directions, grid_shape, dtype):
    if flux is None and directions is None:
        return None
    if flux is None or directions is None:
        raise ValueError("supply direct_flux and direct_directions together")
    flux, directions = jnp.asarray(flux, dtype=dtype), jnp.asarray(directions, dtype=dtype)
    if flux.ndim != 4 or flux.shape[1:] != grid_shape or directions.shape != (*flux.shape, 3):
        raise ValueError("direct_flux must have shape (source, nx, ny, nz), with matching XYZ vectors")
    count = prod(grid_shape)
    return flux.reshape(flux.shape[0], count), directions.reshape(flux.shape[0], count, 3)


def _beam_source(points, outgoing, cosine, matrix, output, sky_x=None):
    """Accumulate flux-weighted first Mueller columns one source at a time."""
    if points is None:
        return output

    def accumulate(total, data):
        flux, incoming = data
        response = mueller_unpolarized_phase(incoming, outgoing, cosine, matrix, outgoing_sky_x=sky_x)
        return total + flux[:, None] * response / (4 * jnp.pi), None

    result, _ = lax.scan(checkpoint(accumulate), output, points)
    return result


def _positive_stokes(stokes, solve_tolerance=0):
    # Check the polarization cone using relative components to avoid
    # squaring extremely small SI intensities.
    scale = jnp.max(jnp.abs(stokes), axis=-1)
    solver_floor = solve_tolerance * jnp.max(scale)
    scale = jnp.maximum(scale, solver_floor)
    divisor = jnp.where(scale > 0, scale, 1)
    unit = stokes / divisor[..., None]
    tolerance = 32 * jnp.finfo(stokes.dtype).eps + solver_floor / divisor
    return jnp.all(jnp.isfinite(stokes)) & jnp.all(
        jnp.linalg.norm(unit[..., 1:], axis=-1) <= unit[..., 0] + tolerance
    )


def _isotropic_inverse(feedback, weights):
    """Sherman-Morrison inverse of I - u q^T on Stokes I, per voxel.

    u is the local scattered fraction for each outgoing direction and
    q the normalized quadrature. A nearly singular approximation falls
    back to the identity. Neither the phase table nor A is changed.
    """
    u, q = lax.stop_gradient((feedback, weights[:, None]))
    loss = (1 - q.sum()) + jnp.sum(q * (1 - u), axis=0)
    gain = jnp.where(loss > 32 * jnp.finfo(u.dtype).eps, 1 / loss, 0)

    def apply(vector, transpose):
        field = vector.reshape(*u.shape, 4)
        left, right = (q, u) if transpose else (u, q)
        mean = jnp.sum(right * field[..., 0], axis=0)
        return field.at[..., 0].add(left * (gain * mean)).reshape(vector.shape)

    return apply


def _scattering_support(scattering, count):
    """Select distinct cells, padding any spare slots with zero scatterers."""
    active = scattering.ravel() != 0
    _, ids = lax.top_k(active.astype(jnp.int32), min(count, active.size))
    return ids, jnp.count_nonzero(active) <= count


def _mueller_restriction(phase, scattering, count, rank, geometry, integrate_angle, angle_mesh):
    """Numerical coordinates for GMRES, outside the implicit derivative."""
    angles, cells = phase.shape[0], scattering.size
    fits = True
    ids = basis = None
    if count is not None and count < cells:
        ids, fits = _scattering_support(scattering, count)
    if rank is not None and rank < 4 * angles:
        # Leading right singular vectors of the actual weighted sky matrix.
        # The phase and its derivatives remain intact in the full operator.
        matrix = lax.stop_gradient(phase).transpose(0, 2, 1, 3).reshape(4 * angles, 4 * angles)
        _, _, vt = jnp.linalg.svd(matrix, full_matrices=False)
        basis = vt[:rank].reshape(rank, angles, 4)
    if ids is None and basis is None:
        return None, fits
    size = cells if ids is None else count

    def pack(vector):
        field = vector.reshape(angles, cells, 4)
        if ids is not None:
            field = field[:, ids, :]
        if basis is not None:
            field = jnp.einsum("rai,aci->rc", basis, field, precision=lax.Precision.HIGHEST)
        return field.reshape(-1, 1)

    def expand(vector):
        if basis is None:
            field = vector.reshape(angles, size, 4)
        else:
            field = jnp.einsum("rai,rc->aci", basis, vector.reshape(rank, size), precision=lax.Precision.HIGHEST)
        if ids is not None:
            field = jnp.zeros((angles, cells, 4), vector.dtype).at[:, ids, :].set(field, unique_indices=True)
        return field.reshape(-1, 1)

    projected = None
    if basis is not None:
        # Fold the expansion into the phase matrix once per band.
        emission = jnp.einsum("abij,rbj->air", phase, basis, precision=lax.Precision.HIGHEST)

        def reduced(vector):
            coefficients = vector.reshape(rank, size)
            if ids is not None:
                coefficients = jnp.zeros((rank, cells), vector.dtype).at[:, ids].set(coefficients, unique_indices=True)

            def transport(data):
                row, path = data
                source = jnp.einsum("ir,rc->ci", row, coefficients, precision=lax.Precision.HIGHEST)
                return integrate_angle(path, scattering * source)

            return vector - pack(map_ordinates(transport, (emission, geometry), angle_mesh))

        adjoint = linear_transpose(reduced, jnp.zeros((rank * size, 1), phase.dtype))
        projected = (reduced, lambda vector: adjoint(vector)[0])
    return (pack, expand, projected), fits


def solve_mueller_cartesian(
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    directions: ArrayLike,
    weights: ArrayLike,
    paths=None,
    scattering_cosine: ArrayLike | None = None,
    mueller_matrix: ArrayLike | None = None,
    *,
    cell_size_m: ArrayLike | None = None,
    ray_batch_size: int = 64,
    oblique_sweep: bool = False,
    incident_stokes: ArrayLike | None = None,
    direct_flux: ArrayLike | None = None,
    direct_directions: ArrayLike | None = None,
    tol: float | None = None,
    maxiter: int = 32,
    krylov_restart: int = 24,
    linear_solver: str = "gmres",
    mueller_preconditioner: str = "diagonal",
    mueller_active_cells: int | None = None,
    mueller_angular_rank: int | None = None,
    angle_mesh=None,
    shard_krylov_basis: bool = False,
) -> MuellerCartesianResult:
    """Solve multiple scattering on a Cartesian grid at one frequency.

    angle_mesh distributes outgoing sweeps over the last mesh axis.
    Every outgoing direction uses all incoming weighted Stokes components.
    With GMRES, shard_krylov_basis also partitions Arnoldi storage.

    Absorption and scattering are scalar coefficients in m^-1 and the
    prescribed thermal intensity is in W m^-2 Hz^-1 sr^-1. These three
    fields broadcast to the XYZ grid, with at least one field supplying
    its three spatial axes. Photon directions have shape
    (angle, 3) and solid-angle weights sum to 4*pi. Use near-to-far, C-order
    paths from each voxel centre towards its incoming boundary, prepared
    with cell_center_ray_paths. For an open Cartesian grid, supply
    cell_size_m instead of paths and use ray_batch_size to bound the live
    ray geometry. Fixed host axis quadratures sweep each column once.
    Set oblique_sweep=True to propagate all translated rays for one
    direction at once. This ignores the target batch size for the volume
    solve and can use more memory during differentiation. The default
    retains bounded ray tiles. Both methods use the same cell chords.

    Supply a validated phase table with axes (scattering_cosine, 4, 4),
    dimensionless P11 normalized to unit mean over outgoing solid angle,
    and +Q perpendicular to the scattering plane. The diffuse angular
    intensity uses +Q along projected world +x, falling back to +y. The
    optional incident_stokes broadcasts to (angle, cell, 4), with an
    optional (angle, 4) shorthand for a spatially uniform field. Its
    default is vacuum. Separately supply any attenuated direct flux in
    W m^-2 Hz^-1 with shape (source, nx, ny, nz) and its propagation
    directions with final XYZ axis. Such unpolarized beams illuminate
    scatterers without being added to the diffuse ordinates.

    Returns intensity on (angle, x, y, z, 4). The relative equation
    residual and angular conservation error are nondifferentiated. The
    latter measures the largest defect in the weighted outgoing first
    row from [1, 0, 0, 0], over the discrete incoming angles. It measures
    angular quadrature accuracy independently of GMRES convergence. No
    renormalization is applied to the supplied phase matrix. Nonconverged
    solutions and Stokes fields outside the physical polarization cone
    are invalidated. Both implicit JVPs and VJPs check their own
    unpreconditioned residual. krylov_restart bounds the GMRES basis per
    restart cycle and maxiter limits the number of cycles. The optional
    linear_solver="source_iteration" keeps no basis. It allows at most
    maxiter * krylov_restart sweeps and can converge slowly at high
    albedo or optical depth. All four Stokes components are retained.

    Optionally, mueller_preconditioner="isotropic" accelerates
    local intensity feedback in optically thick scattering cells. It
    leaves the full Mueller operator intact. For GMRES or BiCGSTAB
    "diffusion" adds a spatial correction to the mean intensity.
    For GMRES, mueller_active_cells
    bounds the number of cells with nonzero scattering. Only the Krylov
    basis is compressed. Exceeding this static bound invalidates the solve.
    Omit the bound for a dense grid or unknown support. For dense or
    sparse grids, mueller_angular_rank restricts each GMRES vector to
    this many angular modes per selected cell. Each restart corrects
    the full Stokes residual, including discarded angular modes.
    This can require more sweeps. Omit the rank for ordinary GMRES.
    A cell in which
    every ordinate has less than sqrt(machine epsilon) local escape plus
    absorption invalidates the result. Refine the spatial grid in that case.
    """
    return _solve_mueller(
        absorption, scattering, thermal_intensity, directions, weights, paths, scattering_cosine, mueller_matrix,
        cell_size_m=cell_size_m, ray_batch_size=ray_batch_size, oblique_sweep=oblique_sweep,
        incident_stokes=incident_stokes, direct_flux=direct_flux, direct_directions=direct_directions,
        tol=tol, maxiter=maxiter, krylov_restart=krylov_restart, linear_solver=linear_solver,
        mueller_preconditioner=mueller_preconditioner, mueller_active_cells=mueller_active_cells,
        mueller_angular_rank=mueller_angular_rank, camera=None,
        angle_mesh=angle_mesh, shard_krylov_basis=shard_krylov_basis,
    )


def solve_mueller_camera(
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    directions: ArrayLike,
    weights: ArrayLike,
    paths=None,
    scattering_cosine: ArrayLike | None = None,
    mueller_matrix: ArrayLike | None = None,
    *,
    direction: ArrayLike,
    mueller_active_cells: int,
    sky_x: ArrayLike | None = None,
    cell_size_m: ArrayLike | None = None,
    ray_batch_size: int = 64,
    oblique_sweep: bool = False,
    incident_stokes: ArrayLike | None = None,
    direct_flux: ArrayLike | None = None,
    direct_directions: ArrayLike | None = None,
    tol: float | None = None,
    maxiter: int = 32,
    krylov_restart: int = 24,
    linear_solver: str = "gmres",
    mueller_preconditioner: str = "diagonal",
    mueller_angular_rank: int | None = None,
) -> MuellerCameraResult:
    """Solve a sparse Mueller cloud for one outgoing direction.

    The physical inputs follow solve_mueller_cartesian. Pass a unit photon
    direction and optionally the camera's positive-Q sky_x. The result
    includes the XYZ+IQUV emissivity in W m^-3 Hz^-1 sr^-1, to integrate
    with render_mueller_emissivity. The camera boundary is supplied there.

    mueller_active_cells must cover every nonzero scattering coefficient.
    The relative residual is measured on the selected equations. All cells
    absorb and emit. First derivatives include activation of zero scatterers.
    For higher derivatives through a change of support, use the full solve.
    """
    if linear_solver != "gmres" or mueller_angular_rank is not None or mueller_preconditioner == "diffusion":
        raise ValueError("solve_mueller_camera requires full angular GMRES with diagonal or isotropic preconditioning")
    if mueller_active_cells is None:
        raise ValueError("solve_mueller_camera requires mueller_active_cells")
    return _solve_mueller(
        absorption, scattering, thermal_intensity, directions, weights, paths, scattering_cosine, mueller_matrix,
        cell_size_m=cell_size_m, ray_batch_size=ray_batch_size, oblique_sweep=oblique_sweep,
        incident_stokes=incident_stokes, direct_flux=direct_flux, direct_directions=direct_directions,
        tol=tol, maxiter=maxiter, krylov_restart=krylov_restart, linear_solver=linear_solver,
        mueller_preconditioner=mueller_preconditioner, mueller_active_cells=mueller_active_cells,
        mueller_angular_rank=None, camera=(direction, sky_x),
    )


def _solve_mueller(
    absorption, scattering, thermal_intensity, directions, weights, paths, scattering_cosine, mueller_matrix,
    *, cell_size_m, ray_batch_size, oblique_sweep, incident_stokes, direct_flux, direct_directions, tol, maxiter,
    krylov_restart, linear_solver, mueller_preconditioner, mueller_active_cells, mueller_angular_rank, camera,
    angle_mesh=None, shard_krylov_basis=False,
):
    if angle_mesh is not None and not transport_mesh(angle_mesh):
        raise ValueError("angle_mesh requires a 1D mesh or a (data, rt) mesh")
    if shard_krylov_basis and (angle_mesh is None or linear_solver != "gmres"):
        raise ValueError("shard_krylov_basis requires angle_mesh and Mueller GMRES")
    if scattering_cosine is None or mueller_matrix is None:
        raise ValueError("supply both scattering_cosine and mueller_matrix")
    if oblique_sweep and paths is not None:
        raise ValueError("oblique_sweep requires an open grid with cell_size_m instead of paths")
    if (paths is None) == (cell_size_m is None):
        raise ValueError("supply either explicit paths or cell_size_m for open Cartesian rays")
    if mueller_preconditioner not in ("diagonal", "isotropic", "diffusion"):
        raise ValueError("mueller_preconditioner must be diagonal, isotropic or diffusion")
    if mueller_preconditioner == "diffusion" and linear_solver == "source_iteration":
        raise ValueError("mueller_preconditioner=diffusion requires gmres or bicgstab")
    for name, value in (("mueller_active_cells", mueller_active_cells), ("mueller_angular_rank", mueller_angular_rank)):
        if value is not None and (isinstance(value, bool) or index(value) < 1 or linear_solver != "gmres"):
            raise ValueError(f"{name} requires a positive integer and gmres")
    axis_rule = is_cartesian_axis_rule(directions)
    directions, weights, cosine, matrix = map(jnp.asarray, (directions, weights, scattering_cosine, mueller_matrix))
    lengths = jnp.asarray(paths.length) if paths is not None else None
    incident = None if incident_stokes is None else jnp.asarray(incident_stokes)
    extra = () if camera is None else camera
    auxiliary = tuple(jnp.asarray(value) for value in (incident, direct_flux, direct_directions, *extra) if value is not None)
    (absorption, scattering, thermal), dtype = _material_fields(
        absorption, scattering, thermal_intensity, directions, weights, cosine, matrix,
        *(auxiliary if lengths is None else (*auxiliary, lengths)),
    )
    if jnp.issubdtype(dtype, jnp.complexfloating):
        raise ValueError("Mueller transport requires real physical inputs")
    _angular_rule(directions, weights)
    if tol is None:
        tol = 1e-10 if dtype == jnp.float64 else 1e-6
    maxiter = index(maxiter)
    if not 0 < tol < float("inf") or maxiter < 0:
        raise ValueError("tol must be positive and finite and maxiter must be nonnegative")
    n_angles, n_cells = directions.shape[0], absorption.size
    if mueller_angular_rank is not None and mueller_angular_rank > 4 * n_angles:
        raise ValueError("mueller_angular_rank cannot exceed four times the number of directions")
    directions, weights, cosine, matrix = (value.astype(dtype) for value in (directions, weights, cosine, matrix))
    points = _point_inputs(direct_flux, direct_directions, absorption.shape, dtype)
    extinction = (absorption + scattering).ravel()

    if paths is None:
        geometry, integrate_angle, geometry_valid = _compact_volume_transport(
            absorption.shape, cell_size_m, directions, extinction, ray_batch_size,
            axis_rule=axis_rule, oblique_sweep=oblique_sweep,
        )
        half_length = geometry.length[:, :1].astype(dtype)
        local_factor, _ = _exponential_integrals(half_length * extinction)
        local = half_length * local_factor
    else:
        if lengths.ndim != 3 or lengths.shape[:2] != (n_angles, n_cells) or not lengths.shape[-1]:
            raise ValueError("paths must contain one ray per voxel and angle, with a nonempty segment axis")
        lengths = lengths.astype(dtype)
        cell_index = jnp.asarray(paths.cell_index)
        geometry, local, _ = _prepare_volume_paths(
            cell_index, lengths, extinction, include_boundary=incident is not None,
        )
        geometry_valid = _volume_paths_valid(cell_index, lengths, n_cells)

        def integrate_angle(angle_geometry, source, boundary=None):
            ids, integrals, depth = angle_geometry
            radiation = _integrate(ids, integrals, source)
            return radiation if boundary is None else radiation + jnp.exp(-depth)[..., None] * boundary

    phase = mueller_phase_matrix(directions[None, :, :], directions[:, None, :], cosine, matrix)
    angular_weights = weights / (4 * jnp.pi)
    outgoing = jnp.einsum("a,aij->ij", angular_weights, phase[:, :, 0, :], precision=lax.Precision.HIGHEST)
    unpolarized = jnp.array([1, 0, 0, 0], dtype=dtype)
    angular_error = lax.stop_gradient(jnp.max(jnp.abs(outgoing - unpolarized)))
    phase *= angular_weights[None, :, None, None]
    scattering = scattering.ravel()[:, None]
    thermal_source = (absorption * thermal).ravel()[:, None] * unpolarized
    zero = jnp.zeros_like(thermal_source)

    incident_valid = True
    if incident is not None:
        if incident.shape[-1:] != (4,):
            raise ValueError("incident_stokes must end in four Stokes components")
        if incident.shape == (n_angles, 4):
            incident = incident[:, None, :]
        # A uniform boundary needs a single sample per ordinate. Broadcast
        # over cells inside the sweep, including in its transpose.
        samples = 1 if incident.ndim < 2 or incident.shape[-2] == 1 else n_cells
        incident = jnp.broadcast_to(incident.astype(dtype), (n_angles, samples, 4))
        incident_valid = _positive_stokes(incident)

    def incident_source(angle_data):
        direction, angle_geometry, boundary = angle_data
        direct = _beam_source(points, direction, cosine, matrix, zero)
        return integrate_angle(angle_geometry, thermal_source + scattering * direct, boundary)

    def operator(vector):
        intensity = vector.reshape(n_angles, n_cells, 4)

        # The whole-grid sweep trades a full angular source buffer for
        # one matrix product and one transpose. Tiled runs retain the
        # lower-memory contraction one outgoing direction at a time.
        angular = phase
        if oblique_sweep and angle_mesh is not None:
            # Mix all incoming angles at local cells, then redistribute
            # complete spatial fields for independent outgoing sweeps.
            cells = NamedSharding(angle_mesh, P(None, angle_mesh.axis_names[-1]))
            intensity = lax.with_sharding_constraint(intensity, cells)
        if oblique_sweep:
            angular = jnp.einsum("abij,bcj->aci", phase, intensity, precision=lax.Precision.HIGHEST)

        def transport(angle_data):
            row, angle_geometry = angle_data
            source = row if oblique_sweep else jnp.einsum(
                "bij,bcj->ci", row, intensity, precision=lax.Precision.HIGHEST,
            )
            return integrate_angle(angle_geometry, scattering * source)

        diffuse = map_ordinates(transport, (angular, geometry), angle_mesh)
        return vector - diffuse.reshape(-1, 1)

    # Same-angle scattering uses the forward endpoint of the phase table,
    # whose covariance and mirror symmetry make the Stokes block diagonal.
    # Store one inverse per component and ordinate, not dense local blocks.
    diagonal = jnp.diagonal(phase[jnp.arange(n_angles), jnp.arange(n_angles)], axis1=-2, axis2=-1)
    feedback = scattering[:, 0] * local
    valid = _nonnegative(absorption) & _nonnegative(scattering) & _nonnegative(thermal) & geometry_valid
    valid &= _direction_valid(directions, dtype) & incident_valid & jnp.all(jnp.isfinite(phase))
    valid &= _normalized_weights(angular_weights)
    if points is not None:
        valid &= _nonnegative(points[0]) & _direction_valid(points[1], dtype)
    # In a nearly conservative cell the angular mean is a trapped mode
    # even when every individual same-angle diagonal is small. Once all
    # local losses fall below sqrt(eps), roundoff in I - T can consume
    # half the precision and a zero residual no longer guarantees a field.
    resolved = jnp.all(jnp.min(feedback, axis=0) <= 1 - jnp.sqrt(jnp.finfo(dtype).eps))
    if camera is not None:
        direction, sky_x = (None if v is None else jnp.asarray(v, dtype=dtype) for v in camera)
        if direction is None or direction.shape != (3,) or (sky_x is not None and sky_x.shape != (3,)):
            raise ValueError("camera direction and optional sky_x must be single XYZ vectors")
        valid &= _direction_valid(direction, dtype)
        projection = mueller_phase_matrix(directions, direction, cosine, matrix, outgoing_sky_x=sky_x)
        projection *= angular_weights[:, None, None]
        base = thermal_source + scattering * _beam_source(points, direction, cosine, matrix, zero, sky_x)
        ids, fits = _scattering_support(scattering, mueller_active_cells)
        selected = feedback[:, ids]
        if mueller_preconditioner == "isotropic":
            inverse = _isotropic_inverse(selected, angular_weights)
        else:
            divisor = 1 - selected[..., None] * diagonal[:, None, :]
            inverse = lax.stop_gradient(1 / jnp.where(divisor != 0, divisor, 1))
        valid &= fits & resolved & jnp.all(1 - selected * diagonal[:, 0, None] > 0)
        return _solve_camera_sources(
            absorption.shape, scattering, phase, (directions, geometry, incident), integrate_angle,
            incident_source, projection, base, ids, inverse, valid, angular_error,
            tol=tol, maxiter=maxiter, restart=krylov_restart,
        )

    denominator = 1 - feedback[..., None] * diagonal[:, None, :]
    rhs = map_ordinates(incident_source, (directions, geometry, incident), angle_mesh)
    if mueller_preconditioner == "diffusion":
        inverse = _diffusion_inverse(feedback, angular_weights, absorption, scattering)
    elif mueller_preconditioner == "isotropic":
        inverse = _isotropic_inverse(feedback, angular_weights)
    else:
        inverse = 1 / jnp.where(denominator != 0, denominator, 1)
        inverse = lax.stop_gradient(jnp.where(jnp.isfinite(inverse), inverse, 1).reshape(-1, 1))

    restriction, fits = _mueller_restriction(
        phase, scattering, mueller_active_cells, mueller_angular_rank, geometry, integrate_angle, angle_mesh,
    )
    valid &= fits
    rhs *= jnp.where(resolved & valid, 1, jnp.nan)
    intensity, residual = _solve_scattering_linear(
        operator, rhs.reshape(-1, 1), inverse, tol, maxiter, krylov_restart=krylov_restart, linear_solver=linear_solver,
        restriction=restriction, basis_mesh=angle_mesh if shard_krylov_basis else None,
    )
    intensity = intensity.reshape(n_angles, *absorption.shape, 4)
    # An undersampled forward lobe can give local intensity feedback of at
    # least one even in an open grid. Reject that rule in a dark scene too,
    # where a zero solution alone would pass the Stokes cone check.
    physical = jnp.all(denominator[..., 0] > 0)
    physical &= _positive_stokes(lax.stop_gradient(intensity), solve_tolerance=tol)
    intensity = intensity * jnp.where(valid & physical, 1, jnp.nan)
    return MuellerCartesianResult(intensity, jnp.where(valid, residual, jnp.inf), angular_error)


def mueller_cartesian_emissivity(
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    intensity: ArrayLike,
    directions: ArrayLike,
    weights: ArrayLike,
    direction: ArrayLike,
    scattering_cosine: ArrayLike,
    mueller_matrix: ArrayLike,
    *,
    direct_flux: ArrayLike | None = None,
    direct_directions: ArrayLike | None = None,
    sky_x: ArrayLike | None = None,
) -> Array:
    """Compute thermal and scattering emissivity into one camera direction.

    This uses the solved angular intensity and any direct stellar beams to
    form an XYZ+Stokes source in W m^-3 Hz^-1 sr^-1. Positive Q is measured
    along sky_x after projection across the camera direction. Omitting sky_x
    selects projected world +x with a +y fallback. Prepare this source once
    per view and then pass it to render_mueller_emissivity for each ray tile.
    """
    intensity, directions, weights, direction, cosine, matrix = map(jnp.asarray, (
        intensity, directions, weights, direction, scattering_cosine, mueller_matrix,
    ))
    auxiliary = tuple(jnp.asarray(value) for value in (direct_flux, direct_directions, sky_x) if value is not None)
    (absorption, scattering, thermal), dtype = _material_fields(
        absorption, scattering, thermal_intensity, intensity, directions, weights, direction, cosine, matrix, *auxiliary,
    )
    _angular_rule(directions, weights)
    if direction.shape != (3,):
        raise ValueError("camera direction must be a single XYZ vector")
    if intensity.shape != (directions.shape[0], *absorption.shape, 4):
        raise ValueError("intensity must have shape (angle, nx, ny, nz, 4)")
    points = _point_inputs(direct_flux, direct_directions, absorption.shape, dtype)
    directions, weights, direction, cosine, matrix = (
        value.astype(dtype) for value in (directions, weights, direction, cosine, matrix)
    )
    sky_x = None if sky_x is None else jnp.asarray(sky_x, dtype=dtype)
    projection = mueller_phase_matrix(directions, direction, cosine, matrix, outgoing_sky_x=sky_x)
    projection *= (weights / (4 * jnp.pi))[:, None, None]
    diffuse = jnp.einsum(
        "aij,acj->ci", projection, intensity.astype(dtype).reshape(directions.shape[0], -1, 4),
        precision=lax.Precision.HIGHEST,
    )
    angular_source = _beam_source(points, direction, cosine, matrix, diffuse, sky_x)
    source = scattering[..., None] * angular_source.reshape(*absorption.shape, 4)
    return source.at[..., 0].add(absorption * thermal)


def render_mueller_emissivity(
    extinction: ArrayLike,
    emissivity: ArrayLike,
    paths,
    *,
    incident_stokes: ArrayLike | None = None,
    return_contrast: bool = False,
) -> Array | tuple[Array, Array]:
    """Integrate a prepared XYZ+Stokes emissivity along near-to-far paths.

    Extinction is scalar and broadcasts to the source's XYZ grid. The
    optional incident vector is in the same sky basis as the emissivity.
    The output's leading axes match the rays. With return_contrast=True,
    also return the boundary-subtracted signal, evaluated using expm1.
    """
    extinction, emissivity, lengths = map(jnp.asarray, (extinction, emissivity, paths.length))
    if emissivity.ndim != 4 or emissivity.shape[-1] != 4 or not emissivity.size:
        raise ValueError("emissivity must be a nonempty XYZ grid with a final Stokes axis")
    incident = None if incident_stokes is None else jnp.asarray(incident_stokes)
    dtype = jnp.promote_types(jnp.result_type(
        extinction, emissivity, lengths, *((incident,) if incident is not None else ()), 0.0,
    ), jnp.float32)
    extinction = jnp.broadcast_to(extinction.astype(dtype), emissivity.shape[:-1]).ravel()
    indices, integrals, depth = _path_integrals(
        jnp.asarray(paths.cell_index), lengths.astype(dtype), extinction, include_boundary=incident is not None,
    )
    result = _integrate(indices, integrals, emissivity.astype(dtype).reshape(-1, 4))
    if incident is None:
        return (result, result) if return_contrast else result
    if incident.shape[-1:] != (4,):
        raise ValueError("incident_stokes must end in four Stokes components")
    incident = jnp.broadcast_to(incident.astype(dtype), result.shape)
    absolute = result + jnp.exp(-depth)[..., None] * incident
    if return_contrast:
        return absolute, result + jnp.expm1(-depth)[..., None] * incident
    return absolute


def render_mueller_cartesian(
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    intensity: ArrayLike,
    directions: ArrayLike,
    weights: ArrayLike,
    direction: ArrayLike,
    paths,
    scattering_cosine: ArrayLike,
    mueller_matrix: ArrayLike,
    *,
    incident_stokes: ArrayLike | None = None,
    direct_flux: ArrayLike | None = None,
    direct_directions: ArrayLike | None = None,
    sky_x: ArrayLike | None = None,
    return_contrast: bool = False,
) -> Array | tuple[Array, Array]:
    """Render diffuse Stokes rays in a camera basis from a solved Mueller field."""
    emissivity = mueller_cartesian_emissivity(
        absorption, scattering, thermal_intensity, intensity, directions, weights, direction, scattering_cosine,
        mueller_matrix, direct_flux=direct_flux, direct_directions=direct_directions, sky_x=sky_x,
    )
    return render_mueller_emissivity(
        jnp.asarray(absorption) + jnp.asarray(scattering), emissivity, paths,
        incident_stokes=incident_stokes, return_contrast=return_contrast,
    )
