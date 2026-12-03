"""Run numerical regression tests in double precision."""

import jax

jax.config.update("jax_enable_x64", True)
