"""Differentiable polarized radiative transfer in JAX."""

from .cartesian_rays import RayPaths, cell_center_ray_paths, trace_cartesian_rays
from .dust import (
    integrate_optically_thin,
    planck_nu,
    render_thermal_dust,
    thermal_dust_coefficients,
    thermal_dust_emissivity,
)
from .instrument import (
    apply_spectral_channels,
    convolve_stokes_beam,
    gaussian_beam_kernel,
    spectral_channel_weights,
)
from .interferometry import baselines_in_wavelengths, sample_stokes_visibilities
from .molecular import gaussian_doppler_parameters, lte_line_integrated_extinction
from .rayleigh_cartesian import render_rayleigh_cartesian, solve_rayleigh_cartesian
from .rayleigh_slab import solve_rayleigh_slab
from .scattering import rayleigh_scattering_emissivity
from .stokes import formal_solve, propagate_cell, propagation_matrix, rotate_stokes
from .zeeman import render_zeeman_triplet, weak_zeeman_emissivity, zeeman_triplet_coefficients

__all__ = [
    "RayPaths",
    "apply_spectral_channels",
    "baselines_in_wavelengths",
    "cell_center_ray_paths",
    "convolve_stokes_beam",
    "formal_solve",
    "gaussian_beam_kernel",
    "gaussian_doppler_parameters",
    "integrate_optically_thin",
    "lte_line_integrated_extinction",
    "planck_nu",
    "propagate_cell",
    "propagation_matrix",
    "rayleigh_scattering_emissivity",
    "render_rayleigh_cartesian",
    "render_thermal_dust",
    "render_zeeman_triplet",
    "rotate_stokes",
    "sample_stokes_visibilities",
    "solve_rayleigh_cartesian",
    "solve_rayleigh_slab",
    "spectral_channel_weights",
    "thermal_dust_coefficients",
    "thermal_dust_emissivity",
    "trace_cartesian_rays",
    "weak_zeeman_emissivity",
    "zeeman_triplet_coefficients",
]
