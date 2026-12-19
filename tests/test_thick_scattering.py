import jax
import jax.numpy as jnp
import numpy as np
import pytest

from jaxpolrt import (
    aligned_cartesian_sources,
    cell_center_ray_paths,
    prepare_aligned_material,
    render_aligned_rays,
    render_mueller_cartesian,
    render_rayleigh_cartesian,
    solve_aligned_cartesian,
    solve_mueller_cartesian,
    solve_rayleigh_cartesian,
)
from jaxpolrt.cartesian_rays import RayPaths


@pytest.mark.parametrize("model", ["rayleigh", "aligned", "mueller", "mueller_isotropic"])
def test_thick_cartesian_scattering_requires_resolved_local_loss(model):
    shape = (1, 1, 1)
    identity = jnp.eye(3)
    directions = jnp.concatenate((identity, -identity))
    weights = jnp.full(6, 4 * jnp.pi / 6)
    volume_paths = cell_center_ray_paths(shape, 1., directions)
    camera_path = RayPaths(jnp.array([0]), jnp.array([1.]))
    unit_stokes = jnp.array([1., 0., 0., 0.])

    def observation(intensity, absorption, scattering):
        if model == "aligned":
            material = prepare_aligned_material(
                jnp.ones(shape), absorption * identity, jnp.zeros((3, 3)), jnp.sqrt(scattering) * identity[None],
            )
            result = solve_aligned_cartesian(
                material, intensity, directions, weights, 1., incident_stokes=intensity * unit_stokes,
                ray_batch_size=1,
            )
            extinction, source = aligned_cartesian_sources(material, intensity, result.moments, directions[2])
            image = render_aligned_rays(extinction, source, camera_path, incident_stokes=intensity * unit_stokes)
        elif model.startswith("mueller"):
            alpha = jnp.broadcast_to(absorption, shape)
            table = jnp.tile(jnp.diag(unit_stokes), (2, 1, 1))
            boundary = intensity * unit_stokes
            result = solve_mueller_cartesian(
                alpha, scattering, intensity, directions, weights, volume_paths, [-1., 1.], table,
                incident_stokes=boundary, mueller_preconditioner="diagonal" if model == "mueller" else "isotropic",
            )
            image = render_mueller_cartesian(
                alpha, scattering, intensity, result.intensity, directions, weights, directions[2],
                camera_path, [-1., 1.], table, incident_stokes=boundary,
            )
        else:
            alpha = jnp.broadcast_to(absorption, shape)
            result = solve_rayleigh_cartesian(
                alpha, scattering, intensity, directions, weights, volume_paths, incident_intensity=intensity,
            )
            image = render_rayleigh_cartesian(
                alpha, scattering, intensity, result.moments, directions[2], camera_path, incident_intensity=intensity,
            )
        return image, (result.converged, result.relative_residual)

    @jax.jit
    def verify(absorption, scattering):
        def response(intensity):
            return observation(intensity, absorption, scattering)

        image, tangent, (converged, residual) = jax.jvp(response, (1.,), (1.,), has_aux=True)
        adjoint = jax.grad(lambda intensity: response(intensity)[0][0])(1.)
        return image, tangent, adjoint, converged, residual

    # Equilibrium with an isotropic bath is exactly the bath field. Check a
    # conservative resolved cell and an even thicker cell with finite absorption.
    for absorption, scattering in [(0., 20.), (.5, 72.)]:
        image, tangent, adjoint, converged, residual = verify(absorption, scattering)
        assert converged and residual <= 1e-10
        np.testing.assert_allclose(image, unit_stokes, atol=1e-10, rtol=0)
        np.testing.assert_allclose(tangent, unit_stokes, atol=1e-10, rtol=0)
        np.testing.assert_allclose(adjoint, 1., atol=1e-10, rtol=0)

    # The same formal equilibrium exists with center-to-face tau=36 and
    # zero absorption, but its escape term is unresolved by this operator.
    image, tangent, adjoint, converged, residual = verify(0., 72.)
    assert not converged and jnp.isposinf(residual)
    assert jnp.all(jnp.isnan(image)) and jnp.all(jnp.isnan(tangent)) and jnp.isnan(adjoint)
