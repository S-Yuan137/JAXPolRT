"""Self-consistent Rayleigh scattering on a Cartesian voxel grid."""

from typing import NamedTuple

from jax import Array, lax
import jax.numpy as jnp
from jax.scipy.sparse.linalg import gmres
from jax.typing import ArrayLike

from .rayleigh_slab import _exponential_integrals


class RayleighCartesianResult(NamedTuple):
    moments: Array
    relative_residual: Array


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


def _material_fields(absorption, scattering, thermal_intensity, *auxiliary):
    inputs = tuple(jnp.asarray(value) for value in (absorption, scattering, thermal_intensity))
    dtype = jnp.promote_types(jnp.result_type(*inputs, *auxiliary, 0.0), jnp.float32)
    fields = jnp.broadcast_arrays(*(value.astype(dtype) for value in inputs))
    if fields[0].ndim != 3 or fields[0].size == 0:
        raise ValueError("the material arrays must broadcast to a nonempty (nx, ny, nz) grid")
    return fields, dtype


def _path_integrals(indices, lengths, extinction):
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
    return indices, jnp.exp(-near_depth) * lengths * mean


def _integrate(indices, integrals, source):
    return jnp.sum(integrals[..., None] * source[indices], axis=-2)


def solve_rayleigh_cartesian(
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    directions: ArrayLike,
    weights: ArrayLike,
    paths,
    *,
    tol: float | None = None,
    maxiter: int = 32,
) -> RayleighCartesianResult:
    """Solve for six symmetric Rayleigh radiation moments per voxel.

    The first three arguments broadcast to the (nx, ny, nz) material grid.
    At least one material field must supply the three spatial axes.
    Absorption and scattering are nonnegative rates in inverse metres.
    Thermal intensity is the unpolarized LTE Planck specific intensity.
    Directions are unit propagation vectors of shape (n_directions, 3).
    The solid-angle weights in steradians integrate over 4*pi.

    paths.cell_index and paths.length have shape (n_directions, n_cells,
    n_segments) with C-order flattened XYZ indices and lengths in metres.
    Each ray traces from its voxel centre towards the incoming boundary,
    opposite to its propagation direction. List segments near to far and
    pad with zero lengths. Incident radiation at the boundary is zero.

    The result's moments have shape (nx, ny, nz, 6), ordered xx, yy, zz,
    xy, xz, yz. They represent the angular mean of the global transverse
    optical coherency matrix. The relative residual is a nondifferentiated
    diagnostic. The default tolerance is 1e-10 in float64 and 1e-6 in float32.
    maxiter limits GMRES restarts, of up to 24 Krylov steps each. The
    spatial scattering source is represented by its values at voxel
    centres, so check spatial and angular convergence independently from
    the solver residual. Implicit derivatives apply to the converged moment
    equation with fixed ray paths.
    """
    directions, angular_weights = jnp.asarray(directions), jnp.asarray(weights)
    lengths = jnp.asarray(paths.length)
    (absorption, scattering, thermal), dtype = _material_fields(
        absorption, scattering, thermal_intensity, directions, angular_weights, lengths
    )
    if tol is None:
        tol = 1e-10 if dtype == jnp.float64 else 1e-6
    shape, cells = absorption.shape, absorption.size
    if directions.ndim != 2 or directions.shape[1] != 3 or directions.shape[0] == 0:
        raise ValueError("directions must have nonempty shape (n_directions, 3)")
    if angular_weights.shape != directions.shape[:1]:
        raise ValueError("one solid-angle weight is required per direction")
    if lengths.ndim != 3 or lengths.shape[:2] != (directions.shape[0], cells):
        raise ValueError("paths must contain one ray per voxel and direction")

    indices, integrals = _path_integrals(
        jnp.asarray(paths.cell_index), lengths.astype(dtype), (absorption + scattering).ravel()
    )
    directions = directions.astype(dtype)
    angular_weights = angular_weights.astype(dtype) / (4 * jnp.pi)
    projectors = jnp.eye(3, dtype=dtype) - directions[:, :, None] * directions[:, None, :]
    # A single six-component linear transform per angle represents P M P.
    symmetric_basis = _unpack(jnp.eye(6, dtype=dtype))
    projection = _pack(projectors[:, None] @ symmetric_basis @ projectors[:, None])
    projection *= (1.5 * angular_weights)[:, None, None]
    thermal_projection = _pack(projectors) * (0.5 * angular_weights)[:, None]
    local_thermal = (absorption * thermal).ravel()[:, None]
    scattering = scattering.ravel()[:, None]
    zeros = jnp.zeros((cells, 6), dtype=dtype)

    def gather_thermal(accumulated, direction):
        direction_indices, direction_integrals, factor = direction
        source = _integrate(direction_indices, direction_integrals, local_thermal)
        return accumulated + source * factor, None

    rhs, _ = lax.scan(gather_thermal, zeros, (indices, integrals, thermal_projection))

    def operator(moments):
        source = scattering * moments

        def gather_scattered(accumulated, direction):
            direction_indices, direction_integrals, factor = direction
            projected = _integrate(direction_indices, direction_integrals, source) @ factor
            return accumulated + projected, None

        scattered, _ = lax.scan(gather_scattered, zeros, (indices, integrals, projection))
        return moments - scattered

    # Approximate the global inverse with the same-voxel blocks. This
    # eliminates the strongest feedback on every Krylov step.
    is_local = indices == jnp.arange(cells)[None, :, None]
    local_paths = jnp.sum(jnp.where(is_local, integrals, 0), axis=-1)
    identity = jnp.eye(6, dtype=dtype)
    local_response = jnp.einsum("dn,dij->nij", local_paths, projection) * scattering[:, :, None]
    inverse = jnp.linalg.inv(identity - local_response.swapaxes(-1, -2))
    finite_inverse = jnp.isfinite(inverse).all(axis=(-2, -1))
    inverse = lax.stop_gradient(jnp.where(finite_inverse[:, None, None], inverse, identity))

    def krylov(matvec, vector, preconditioner):
        scale = jnp.max(jnp.abs(vector))
        has_source = scale > 0

        def precondition(value):
            return jnp.einsum("nij,nj->ni", preconditioner, value)

        def nonzero(value):
            safe_scale = jnp.where(has_source, scale, 1)
            normalized = jnp.where(has_source, value / safe_scale, jnp.ones_like(value))
            solution, _ = gmres(
                lambda x: matvec(precondition(x)), normalized,
                tol=tol, maxiter=maxiter, restart=24, solve_method="incremental",
            )
            return scale * precondition(solution)

        return lax.cond(has_source, nonzero, jnp.zeros_like, vector)

    moments = lax.custom_linear_solve(
        operator,
        rhs,
        solve=lambda matvec, vector: krylov(matvec, vector, inverse),
        transpose_solve=lambda matvec, vector: krylov(matvec, vector, inverse.swapaxes(-1, -2)),
    )
    rhs_scale = jnp.max(jnp.abs(rhs))
    safe_scale = jnp.where(rhs_scale > 0, rhs_scale, 1)
    denominator = jnp.where(rhs_scale > 0, jnp.linalg.norm(rhs / safe_scale), 1)
    residual = jnp.linalg.norm((operator(moments) - rhs) / safe_scale) / denominator
    return RayleighCartesianResult(moments.reshape(*shape, 6), lax.stop_gradient(residual))


def render_rayleigh_cartesian(
    absorption: ArrayLike,
    scattering: ArrayLike,
    thermal_intensity: ArrayLike,
    moments: ArrayLike,
    direction: ArrayLike,
    paths,
) -> Array:
    """Render camera rays from the converged global coherency moments.

    direction is a unit propagation vector. paths uses the same indexing
    and near-to-far order as the solver, with arbitrary leading ray axes
    and one final segment axis. Rays start at the observer-facing boundary.
    Output has the leading ray shape followed by (I, Q, U, V). Positive Q
    is along projected +x, with +y used if +x is parallel to the ray. The
    positive-U reference is rotated toward direction cross this first axis.
    The LTE Rayleigh model produces zero circular polarization.
    """
    moments, direction, lengths = (
        jnp.asarray(value) for value in (moments, direction, paths.length)
    )
    (absorption, scattering, thermal), dtype = _material_fields(
        absorption, scattering, thermal_intensity, moments, direction, lengths
    )
    if moments.shape != (*absorption.shape, 6):
        raise ValueError("moments must have shape (nx, ny, nz, 6) matching the material grid")
    if direction.shape != (3,):
        raise ValueError("camera direction must be one unit vector with shape (3,)")
    indices, integrals = _path_integrals(
        jnp.asarray(paths.cell_index), lengths.astype(dtype), (absorption + scattering).ravel()
    )
    source = 1.5 * scattering.ravel()[:, None] * moments.reshape(-1, 6).astype(dtype)
    coherency = _unpack(_integrate(indices, integrals, source))
    thermal_intensity = _integrate(indices, integrals, (absorption * thermal).reshape(-1, 1))[..., 0]

    direction = direction.astype(dtype)
    x, y, _ = jnp.eye(3, dtype=dtype)
    first = jnp.cross(jnp.cross(direction, x), direction)
    fallback = jnp.cross(jnp.cross(direction, y), direction)
    first = jnp.where(jnp.any(first != 0), first, fallback)
    first /= jnp.linalg.norm(first)
    basis = jnp.stack((first, jnp.cross(direction, first)), axis=-1)
    camera = basis.T @ coherency @ basis
    intensity = camera[..., 0, 0] + camera[..., 1, 1] + thermal_intensity
    q = camera[..., 0, 0] - camera[..., 1, 1]
    u = camera[..., 0, 1] + camera[..., 1, 0]
    return jnp.stack((intensity, q, u, jnp.zeros_like(intensity)), axis=-1)
