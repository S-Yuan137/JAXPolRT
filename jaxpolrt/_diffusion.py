"""A fixed-work spatial correction for the slow intensity mode of Mueller transfer."""

from math import cosh

from jax import lax
import jax.numpy as jnp


def _face_mean(x):
    """Symmetric six-face average with zero exterior corrections."""
    v = jnp.pad(x, 1)
    return (
        v[:-2, 1:-1, 1:-1] + v[2:, 1:-1, 1:-1]
        + v[1:-1, :-2, 1:-1] + v[1:-1, 2:, 1:-1]
        + v[1:-1, 1:-1, :-2] + v[1:-1, 1:-1, 2:]
    ) / 6


def _diffusion_inverse(feedback, weights, absorption, scattering):
    """Accelerate thick cells by coupling their scalar scattered source.

    For y = albedo times the angular mean, approximate incoming light by
    the nearest neighbours' y. Dividing the resulting source equation by
    local loss gives (I - diag(g) H) y = h with H the face mean. Only
    this preconditioner uses the approximation, never the physical solve.
    """
    u, q, a, s = lax.stop_gradient((feedback, weights[:, None], absorption.ravel(), scattering.ravel()))
    loss = (1 - q.sum()) + jnp.sum(q * (1 - u), axis=0)
    chi = jnp.where(a + s > 0, a + s, 1)
    omega = s / chi
    valid = (loss > 32 * jnp.finfo(u.dtype).eps) & (omega > 0)
    inverse = jnp.where(valid, 1 / loss, 0)
    gain = omega * inverse
    projection = u / jnp.where(omega > 0, omega, 1)
    # g = omega times the angular mean transmission divided by loss.
    # Clamp roundoff to its physical range and uncouple vacuum cells.
    g = jnp.where(valid, jnp.clip(1 - (a / chi) * inverse, 0, 1), 0).reshape(absorption.shape)

    # Chebyshev semi-iteration (Barrett et al. 1994, Templates, §2.3.9).
    # With m odd steps, the error polynomial T_m(t/r) / T_m(1/r)
    # vanishes at t=0 and is bounded by sech(2) for |t| <= r=sech(2/m).
    steps = 9
    scale = 2 / steps
    beta = jnp.array([cosh((j - 1) * scale) / cosh((j + 1) * scale) for j in range(1, steps)], dtype=u.dtype)

    def apply(vector, transpose):
        field = vector.reshape(*u.shape, 4)
        left, right = (q, projection) if transpose else (projection, q)
        seed = jnp.sum(right * field[..., 0], axis=0)
        h = (seed if transpose else gain * seed).reshape(absorption.shape)

        def step(j, state):
            previous, current = state
            image = _face_mean(g * current) if transpose else g * _face_mean(current)
            update = h + image
            return current, update + beta[j] * (update - previous)

        y = lax.fori_loop(0, steps - 1, step, (jnp.zeros_like(h), h))[1].ravel()
        return field.at[..., 0].add(left * (gain * y if transpose else y)).reshape(vector.shape)

    return apply
