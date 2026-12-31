"""Self-consistent Rayleigh scattering on a Cartesian voxel grid."""

from operator import index
from typing import NamedTuple

from jax import Array, checkpoint, lax, vmap
import jax.numpy as jnp
from jax.sharding import Mesh
from jax.typing import ArrayLike

from ._parallel import angular_sum
from ._krylov import _solve_scattering_linear
from .rayleigh_slab import _exponential_integrals, _nonnegative, _normalized_weights
from .stokes import _multiply
from .streamed_cartesian import (
    is_cartesian_axis_rule,
    map_sharded_chords,
    scalar_sweep_axis,
    scalar_sweep_oblique,
    volume_ray_block_from_template,
    volume_ray_template,
)


class RayleighCartesianResult(NamedTuple):
    moments: Array
    relative_residual: Array

    @property
    def converged(self):
        """Whether the measured moment solve produced usable coherency values."""
        return jnp.all(jnp.isfinite(self.moments))


def _unpack(moments):
    xx, yy, zz, xy, xz, yz = jnp.moveaxis(moments, -1, 0)
    return jnp.stack(
        (
            jnp.stack((xx, xy, xz), axis=-1),
            jnp.stack((xy, yy, yz), axis=-1),
            jnp.stack((xz, yz, zz), axis=-1),
        ),
        axis=-2,
    )


def _pack(matrix):
    return jnp.stack(
        (
            matrix[..., 0, 0], matrix[..., 1, 1], matrix[..., 2, 2],
            matrix[..., 0, 1], matrix[..., 0, 2], matrix[..., 1, 2],
        ),
        axis=-1,
    )


def _angular_rule(directions, weights):
    if directions.ndim != 2 or directions.shape[-1] != 3 or not directions.shape[0]:
        raise ValueError("directions must have nonempty shape (n_angles, 3)")
    if weights.shape != directions.shape[:1]:
        raise ValueError("weights must contain one value per direction")


def _direction_valid(directions, dtype):
    tolerance = max(1e-10, 32 * jnp.finfo(dtype).eps)
    return jnp.all(jnp.abs(jnp.sum(directions**2, axis=-1) - 1) <= tolerance)


def _volume_paths_valid(indices, lengths, cells):
    # Zero-length padding may carry arbitrary sentinel indices.
    return _nonnegative(lengths) & jnp.all((lengths == 0) | ((indices >= 0) & (indices < cells)))


def _material_fields(absorption, scattering, thermal_intensity, *auxiliary):
    inputs = tuple(jnp.asarray(value) for value in (absorption, scattering, thermal_intensity))
    dtype = jnp.promote_types(jnp.result_type(*inputs, *auxiliary, 0.0), jnp.float32)
    fields = jnp.broadcast_arrays(*(value.astype(dtype) for value in inputs))
    if fields[0].ndim != 3 or fields[0].size == 0:
        raise ValueError("the material arrays must broadcast to a nonempty (nx, ny, nz) grid")
    return fields, dtype


def _path_integrals(indices, lengths, extinction, *, include_boundary=False):
    if indices.shape != lengths.shape or lengths.ndim == 0:
        raise ValueError("path indices and lengths must have matching shapes and a segment axis")
    if not jnp.issubdtype(indices.dtype, jnp.integer):
        raise ValueError("path cell indices must be integers")
    # Permit arbitrary integer sentinel values in zero-length padding.
    indices = jnp.where(lengths == 0, 0, indices)
    tau = extinction[indices] * lengths
    near_depth = jnp.concatenate(
        (jnp.zeros_like(tau[..., :1]), jnp.cumsum(tau[..., :-1], axis=-1)), axis=-1
    )
    mean, _ = _exponential_integrals(tau)
    integrals = jnp.exp(-near_depth) * lengths * mean
    boundary_depth = jnp.sum(tau, axis=-1) if include_boundary else None
    return indices, integrals, boundary_depth


def _integrate(indices, integrals, source):
    return jnp.sum(integrals[..., None] * source[indices], axis=-2)


def _prepare_volume_paths(cell_index, lengths, extinction, *, include_boundary=False):
    """Cache path weights one angle at a time and recompute their derivatives."""
    cells = jnp.arange(extinction.size)

    def prepare(path):
        indices, distance = path
        geometry = _path_integrals(indices, distance, extinction, include_boundary=include_boundary)
        indices, integrals, _ = geometry
        local = indices == cells[:, None]
        integral = jnp.sum(jnp.where(local, integrals, 0), axis=-1)
        length = jnp.sum(jnp.where(local, distance, 0), axis=-1)
        return geometry, integral, length

    return lax.map(checkpoint(prepare), (jnp.asarray(cell_index), lengths))


def _compact_volume_transport(
    shape, cell_size_m, directions, extinction, ray_batch_size, *, axis_rule=False, oblique_sweep=False, cell_mesh=None,
):
    """Prepare open ray templates and a bounded formal transport for one ordinate."""
    cells = extinction.size
    batch = min(index(ray_batch_size), cells)
    if batch <= 0:
        raise ValueError("ray_batch_size must be positive")
    templates = vmap(lambda direction: volume_ray_template(shape, cell_size_m, direction))(directions)
    lengths = templates.length.astype(extinction.dtype)
    valid = jnp.all(jnp.isfinite(lengths)) & jnp.all(lengths[:, 0] > 0)
    starts = jnp.arange(0, cells, batch)
    rows = jnp.arange(batch)

    def block(paths, target, alpha, emissivity, boundary=None):
        indices, integrals, depth = _path_integrals(
            *paths, alpha[:, 0], include_boundary=boundary is not None,
        )
        result = _integrate(indices, integrals, emissivity)
        if boundary is not None:
            result += jnp.exp(-depth[:, None]) * boundary[target]
        return result

    def integrate(template, source, incident=None):
        if axis_rule:
            return scalar_sweep_axis(shape, template, extinction, source, incident)
        if oblique_sweep:
            return scalar_sweep_oblique(shape, template, extinction, source, incident)
        fields = (extinction[:, None], source)
        if incident is not None:
            fields += (jnp.broadcast_to(incident, source.shape),)
        if cell_mesh is not None:
            return map_sharded_chords(shape, template, batch, fields, block, cell_mesh)

        def transport(start):
            paths = volume_ray_block_from_template(shape, template, start, batch, extinction.dtype)
            return block(paths, jnp.minimum(start + rows, cells - 1), *fields)

        return lax.map(checkpoint(transport), starts).reshape(-1, source.shape[-1])[:cells]

    return templates, integrate, valid


def _escape_or_absorption(depth, absorption_fraction):
    return jnp.exp(-depth) - absorption_fraction * jnp.expm1(-depth)


def _resolved_local_loss(projected_loss):
    """Require a roundoff margin in the same-cell conservative feedback.

    The Cartesian moment operators form I minus the scattered response. In
    a locally trapped mode, errors of order epsilon in that subtraction
    are amplified by the inverse loss. Reserve half the working precision
    before accepting an equation residual from the resulting solve.
    """
    eigenvalues = jnp.linalg.eigvalsh(lax.stop_gradient(projected_loss))
    return jnp.all(eigenvalues >= jnp.sqrt(jnp.finfo(projected_loss.dtype).eps))


def rayleigh_point_source_moments(flux: ArrayLike, directions: ArrayLike) -> Array:
    """Project direct, unpolarized stellar flux into mean Rayleigh coherency.

    Directions are unit photon propagation vectors, ordered (source, x, y, z, 3).
    Flux is the attenuated specific flux in W m^-2 Hz^-1 with corresponding last
    axes (source, x, y, z) and optional leading axes such as frequency. Each
    beam integrates to its flux over solid angle. The result sums over sources
    and has last axes (x, y, z, 6), in the solver's packed moment basis.
    """
    flux, directions = jnp.asarray(flux), jnp.asarray(directions)
    if directions.ndim != 5 or directions.shape[-1] != 3 or flux.shape[-4:] != directions.shape[:-1]:
        raise ValueError("requires flux (..., source, x, y, z) and directions (source, x, y, z, 3)")
    x, y, z = jnp.moveaxis(directions, -1, 0)
    projector = jnp.stack((y * y + z * z, x * x + z * z, x * x + y * y, -x * y, -x * z, -y * z), axis=-1)
    return jnp.einsum("...sxyz,sxyzc->...xyzc", flux / (8 * jnp.pi), projector, precision=lax.Precision.HIGHEST)


def solve_rayleigh_cartesian(
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    directions: ArrayLike,
    weights: ArrayLike,
    paths=None,
    *,
    cell_size_m: ArrayLike | None = None,
    ray_batch_size: int = 64,
    oblique_sweep: bool = False,
    incident_intensity: ArrayLike | None = None,
    direct_moments: ArrayLike | None = None,
    tol: float | None = None,
    maxiter: int = 32,
    krylov_restart: int = 24,
    linear_solver: str = "gmres",
    angle_mesh=None,
    cell_mesh=None,
    shard_krylov_basis: bool = False,
) -> RayleighCartesianResult:
    """Solve for six symmetric Rayleigh radiation moments per voxel.

    For compact non-axial central chords, cell_mesh distributes material,
    moments and the GMRES basis on X slabs. Supply a 1D mesh dividing
    both X and Y. Keep angle_mesh and oblique_sweep off in this mode.

    A static 1D or (data, rt) JAX angle_mesh distributes the directional
    sums of the incident, thermal and scattered radiation. The entire
    moment field and local preconditioner remain global. With GMRES,
    shard_krylov_basis=True partitions the stored basis on angle_mesh.

    The first three arguments broadcast to the (nx, ny, nz) material grid.
    At least one material field must supply the three spatial axes.
    Absorption and scattering are nonnegative rates in inverse metres.
    Thermal intensity is the unpolarized LTE Planck specific intensity.
    Directions are unit propagation vectors of shape (n_directions, 3).
    Positive solid-angle weights in steradians integrate over 4*pi.
    Invalid material, quadrature or path data give NaN moments and infinite residual.

    paths.cell_index and paths.length have shape (n_directions, n_cells,
    n_segments) with C-order flattened XYZ indices and lengths in metres.
    Each ray traces from its voxel centre towards the incoming boundary,
    opposite to its propagation direction. List segments near to far and
    pad with zero lengths. For a regular open box, omit paths and give the
    scalar or XYZ cell size in metres as cell_size_m. Direction templates
    and tiles of at most ray_batch_size targets replace the full path table.
    Set oblique_sweep=True to propagate all translated rays for one
    direction at once. This ignores the target batch size for the volume
    solve and can use more memory during differentiation. The default
    retains bounded ray tiles. Both methods use the same cell chords.
    Optional unpolarized incident_intensity in W m^-2
    Hz^-1 sr^-1 may be scalar, have shape (n_directions,) for a spatially
    uniform angular field, or have shape (n_directions, n_cells) for one
    boundary sample per path. The default is vacuum irradiation. Optional
    direct_moments in the packed basis below add an unscattered field already
    attenuated to each cell centre, such as rayleigh_point_source_moments(...).
    Supply the same extinction used for the diffuse solve when constructing
    these direct moments. Include each component of the illumination once.

    The result's moments have shape (nx, ny, nz, 6), ordered xx, yy, zz,
    xy, xz, yz. They represent the angular mean of the global transverse
    optical coherency matrix. The relative residual is a nondifferentiated
    diagnostic. Failed solves give NaN moments so camera observables cannot
    use partial iterates. Implicit tangent and adjoint solves check their
    own residual. The default tolerance is 1e-10 in float64 and 1e-6 in float32.
    maxiter limits GMRES restart cycles, with up to krylov_restart steps
    per cycle (24 by default). The
    spatial scattering source is represented by its values at voxel
    centres, so check spatial and angular convergence independently from
    the solver residual. Implicit derivatives apply to the converged moment
    equation with fixed ray paths. If the projected local escape and
    absorption fall below the precision margin, the solver reports an
    infinite residual and invalid moments. Refine the spatial grid for such
    optically thick, near-conservative cells.
    """
    axis_rule = paths is None and is_cartesian_axis_rule(directions)
    directions, angular_weights = jnp.asarray(directions), jnp.asarray(weights)
    if oblique_sweep and paths is not None:
        raise ValueError("oblique_sweep requires an open grid with cell_size_m instead of paths")
    if (paths is None) == (cell_size_m is None):
        raise ValueError("provide either explicit paths or cell_size_m for open geometry")
    lengths = None if paths is None else jnp.asarray(paths.length)
    incident = None if incident_intensity is None else jnp.asarray(incident_intensity)
    direct = None if direct_moments is None else jnp.asarray(direct_moments)
    (absorption, scattering, thermal), dtype = _material_fields(
        absorption, scattering, thermal_intensity, directions, angular_weights,
        *(value for value in (lengths, incident, direct) if value is not None),
    )
    if tol is None:
        tol = 1e-10 if dtype == jnp.float64 else 1e-6
    if not jnp.issubdtype(dtype, jnp.floating):
        raise ValueError("Rayleigh transport requires real inputs")
    if not 0 < tol < float("inf") or index(maxiter) < 0:
        raise ValueError("tol must be positive and finite and maxiter must be nonnegative")
    shape, cells = absorption.shape, absorption.size
    if cell_mesh is not None:
        if not isinstance(cell_mesh, Mesh) or len(cell_mesh.axis_names) != 1 or angle_mesh is not None:
            raise ValueError("cell_mesh requires a 1D mesh without angle_mesh")
        if paths is not None or axis_rule or oblique_sweep or linear_solver != "gmres":
            raise ValueError("cell_mesh requires non-axial compact Rayleigh transport and GMRES")
        if any(n % cell_mesh.size for n in shape[:2]):
            raise ValueError("cell_mesh must divide X and Y")
    _angular_rule(directions, angular_weights)
    if lengths is not None and (
        lengths.ndim != 3 or lengths.shape[:2] != (directions.shape[0], cells) or not lengths.shape[-1]
    ):
        raise ValueError("paths must contain one ray per voxel and direction, with a nonempty segment axis")

    extinction = (absorption + scattering).ravel()
    geometry_directions = directions
    directions = directions.astype(dtype)
    angular_weights = angular_weights.astype(dtype) / (4 * jnp.pi)
    projectors = jnp.eye(3, dtype=dtype) - directions[:, :, None] * directions[:, None, :]
    # A single six-component linear transform per angle represents P M P.
    symmetric_basis = _unpack(jnp.eye(6, dtype=dtype))
    projection = _pack(_multiply(_multiply(projectors[:, None], symmetric_basis), projectors[:, None]))
    projection *= (1.5 * angular_weights)[:, None, None]
    if axis_rule:
        # Signed-axis projectors are diagonal, as is P M P in the packed basis.
        projection = jnp.diagonal(projection, axis1=-2, axis2=-1)
    thermal_projection = _pack(projectors) * (0.5 * angular_weights)[:, None]
    local_thermal = (absorption * thermal).ravel()[:, None]
    scattering = scattering.ravel()[:, None]
    zeros = jnp.zeros((cells, 6), dtype=dtype)
    if incident is not None:
        incident = incident.astype(dtype)
        if incident.ndim < 2:
            incident = jnp.broadcast_to(incident, directions.shape[:1])[:, None]
        elif incident.shape != (directions.shape[0], cells):
            raise ValueError("spatial incident_intensity must have shape (n_directions, n_cells)")
        incident = incident[..., None]

    valid = _nonnegative(absorption) & _nonnegative(scattering) & _nonnegative(thermal)
    valid &= _direction_valid(directions, dtype) & _normalized_weights(angular_weights)
    if incident is not None:
        valid &= _nonnegative(incident)
    if paths is None:
        geometry, transport, geometry_valid = _compact_volume_transport(
            shape, cell_size_m, geometry_directions, extinction, ray_batch_size,
            axis_rule=axis_rule, oblique_sweep=oblique_sweep, cell_mesh=cell_mesh,
        )
    else:
        lengths = lengths.astype(dtype)
        cell_index = jnp.asarray(paths.cell_index)
        geometry, local_paths, local_length = _prepare_volume_paths(
            cell_index, lengths, extinction, include_boundary=incident is not None,
        )
        geometry_valid = _volume_paths_valid(cell_index, lengths, cells)

        def transport(path, source, incoming=None):
            indices, integrals, depth = path
            propagated = _integrate(indices, integrals, source)
            if incoming is not None:
                propagated += jnp.exp(-depth[:, None]) * incoming
            return propagated

    def gather(source, projections, boundary, *, thermal):
        def direction(total, data):
            factor, (path, incoming) = data
            result = transport(path, source, incoming)
            return total + (result * factor if thermal or axis_rule else _multiply(result, factor)), None

        # Rematerialize the gathered source for one ordinate. Keeping all
        # source vectors on all segments would dominate the reverse pass.
        return angular_sum(direction, zeros, projections, (geometry, boundary), angle_mesh)

    if shard_krylov_basis and (angle_mesh is None or linear_solver != "gmres"):
        raise ValueError("shard_krylov_basis requires angle_mesh and Rayleigh GMRES")
    rhs = gather(local_thermal, thermal_projection, incident, thermal=True)
    if direct is not None:
        if direct.shape[-1:] != (6,):
            raise ValueError("direct_moments must have six packed coherency components")
        direct = direct.astype(dtype)
        # Test positivity in relative units, before adding any diffuse light.
        norm = jnp.max(jnp.abs(direct), axis=-1, keepdims=True)
        unit = lax.stop_gradient(direct / jnp.where(norm > 0, norm, 1))
        valid &= jnp.all(jnp.linalg.eigvalsh(_unpack(unit)) >= -32 * jnp.finfo(dtype).eps)
        rhs += jnp.broadcast_to(direct, (*shape, 6)).reshape(cells, 6)

    def operator(moments):
        return moments - gather(scattering * moments, projection, None, thermal=False)

    # Approximate the global inverse with the same-voxel blocks. This
    # eliminates the strongest feedback on every Krylov step.
    absorption_fraction = absorption.ravel() / jnp.where(extinction > 0, extinction, 1)
    weighted_projectors = (1.5 * angular_weights)[:, None, None] * projectors
    loss_identity = jnp.eye(3, dtype=dtype)
    if axis_rule:
        weighted_projectors = jnp.diagonal(weighted_projectors, axis1=-2, axis2=-1)
        loss_identity = jnp.ones(3, dtype=dtype)
    angular_defect = loss_identity - weighted_projectors.sum(axis=0)
    if paths is None:
        def local_step(total, data):
            loss, response = total
            length, weight, factor = data
            tau = extinction * length
            local_loss = _escape_or_absorption(tau, absorption_fraction)
            mean, _ = _exponential_integrals(tau)
            return (
                loss + jnp.einsum("c,...->c...", local_loss, weight, precision=lax.Precision.HIGHEST),
                response + jnp.einsum("c,...->c...", length * mean, factor, precision=lax.Precision.HIGHEST),
            ), None

        initial = tuple(jnp.zeros((cells, *factors.shape[1:]), dtype=dtype) for factors in (
            weighted_projectors, projection,
        ))
        (projected_loss, local_response), _ = lax.scan(
            local_step, initial, (geometry.length[:, 0].astype(dtype), weighted_projectors, projection),
        )
    else:
        loss = _escape_or_absorption(extinction * local_length, absorption_fraction)
        projected_loss = jnp.einsum("ac,aij->cij", loss, weighted_projectors, precision=lax.Precision.HIGHEST)
        local_response = jnp.einsum("dn,dij->nij", local_paths, projection, precision=lax.Precision.HIGHEST)
    loss = angular_defect + projected_loss
    if axis_rule:
        loss = lax.stop_gradient(loss)
        resolved = jnp.all(jnp.isfinite(loss) & (loss >= jnp.sqrt(jnp.finfo(dtype).eps)))
        inverse = 1 / (1 - local_response * scattering)
        inverse = jnp.where(jnp.isfinite(inverse).all(axis=-1, keepdims=True), inverse, 1)
    else:
        resolved = _resolved_local_loss(loss)
        identity = jnp.eye(6, dtype=dtype)
        local_response *= scattering[:, :, None]
        inverse = jnp.linalg.inv(identity - local_response.swapaxes(-1, -2))
        finite_inverse = jnp.isfinite(inverse).all(axis=(-2, -1))
        inverse = jnp.where(finite_inverse[:, None, None], inverse, identity)
    inverse = lax.stop_gradient(inverse)

    # The linear solver rejects a nonfinite right-hand side before iterating,
    # and already invalidates derivatives of a rejected primal solve.
    rhs *= jnp.where(valid & resolved & geometry_valid, 1, jnp.nan)
    moments, residual = _solve_scattering_linear(
        operator, rhs, inverse, tol, maxiter, krylov_restart=krylov_restart, linear_solver=linear_solver,
        basis_mesh=angle_mesh if shard_krylov_basis else cell_mesh,
    )
    return RayleighCartesianResult(moments.reshape(*shape, 6), residual)


def render_rayleigh_cartesian(
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    moments: ArrayLike,
    direction: ArrayLike,
    paths,
    *,
    incident_intensity: ArrayLike | None = None,
    sky_x: ArrayLike | None = None,
    return_contrast: bool = False,
) -> Array | tuple[Array, Array]:
    """Render camera rays from the converged global coherency moments.

    direction is a unit propagation vector. paths uses the same indexing
    and near-to-far order as the solver, with arbitrary leading ray axes
    and one final segment axis. Rays start at the observer-facing boundary.
    Output has the leading ray shape followed by (I, Q, U, V). Positive Q
    is along projected +x, with +y used if +x is parallel to the ray.
    Optional sky_x specifies a nonparallel world vector whose projection
    sets positive Q. The positive-U reference is rotated toward direction
    cross this first axis.
    The LTE Rayleigh model produces zero circular polarization. Optional
    unpolarized incident_intensity in W m^-2 Hz^-1 sr^-1 broadcasts to the
    ray axes and is attenuated from the far boundary. A ray that misses the
    grid transmits this input without attenuation. Direct unresolved stellar
    flux at the detector is not part of this diffuse camera calculation.
    With return_contrast=True also return the boundary-subtracted IQUV,
    evaluated directly to retain the change from small optical depths.
    """
    moments, direction, lengths = (
        jnp.asarray(value) for value in (moments, direction, paths.length)
    )
    incident = None if incident_intensity is None else jnp.asarray(incident_intensity)
    (absorption, scattering, thermal), dtype = _material_fields(
        absorption, scattering, thermal_intensity, moments, direction, lengths,
        *((incident,) if incident is not None else ()),
    )
    if moments.shape != (*absorption.shape, 6):
        raise ValueError("moments must have shape (nx, ny, nz, 6) matching the material grid")
    if direction.shape != (3,):
        raise ValueError("camera direction must be one unit vector with shape (3,)")
    indices, integrals, boundary_depth = _path_integrals(
        jnp.asarray(paths.cell_index), lengths.astype(dtype), (absorption + scattering).ravel(),
        include_boundary=incident is not None,
    )
    source = 1.5 * scattering.ravel()[:, None] * moments.reshape(-1, 6).astype(dtype)
    coherency = _unpack(_integrate(indices, integrals, source))
    thermal_intensity = _integrate(indices, integrals, (absorption * thermal).reshape(-1, 1))[..., 0]

    direction = direction.astype(dtype)
    if sky_x is None:
        x, y, _ = jnp.eye(3, dtype=dtype)
        first = jnp.cross(jnp.cross(direction, x), direction)
        fallback = jnp.cross(jnp.cross(direction, y), direction)
        first = jnp.where(jnp.any(first != 0), first, fallback)
    else:
        sky_x = jnp.asarray(sky_x, dtype=dtype)
        if sky_x.shape != (3,):
            raise ValueError("sky_x must have shape (3,)")
        first = jnp.cross(jnp.cross(direction, sky_x), direction)
    first /= jnp.linalg.norm(first)
    basis = jnp.stack((first, jnp.cross(direction, first)), axis=-1)
    camera = _multiply(_multiply(basis.T, coherency), basis)
    intensity = camera[..., 0, 0] + camera[..., 1, 1] + thermal_intensity
    q = camera[..., 0, 0] - camera[..., 1, 1]
    u = camera[..., 0, 1] + camera[..., 1, 0]
    valid = jnp.where(jnp.all(jnp.isfinite(moments)), 1, jnp.nan)

    def stokes(i):
        return jnp.stack((i, q, u, jnp.zeros_like(i)), axis=-1) * valid

    if incident is None:
        result = stokes(intensity)
        return (result, result) if return_contrast else result
    incident = jnp.broadcast_to(incident.astype(dtype), lengths.shape[:-1])
    absolute = stokes(intensity + jnp.exp(-boundary_depth) * incident)
    if return_contrast:
        return absolute, stokes(intensity + jnp.expm1(-boundary_depth) * incident)
    return absolute
