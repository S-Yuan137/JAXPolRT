"""Differentiable polarized radiative transfer in JAX."""

from .aligned_cartesian import (
    aligned_cartesian_sources,
    aligned_point_sources,
    render_aligned_rays,
    solve_aligned_cartesian,
)
from .aligned_optics import prepare_aligned_material
from .anomalous import render_zeeman_pattern, zeeman_pattern_coefficients, zeeman_population_pattern_coefficients
from .cartesian_rays import RayPaths, cell_center_ray_paths, trace_cartesian_rays
from .catalogs import load_anomalous_catalog, load_lamda_catalog
from .chord_quadrature import prepare_chord_quadrature
from .config import ForwardConfig, config_from_mapping, config_to_mapping, load_config
from .corefinder import load_corefinder
from .diagnostics import linear_polarization, weak_zeeman_fit
from .dust import (
    integrate_optically_thin,
    planck_nu,
    planck_nu_difference,
    render_thermal_dust,
    render_thermal_dust_contrast,
    thermal_dust_coefficients,
    thermal_dust_emissivity,
)
from .stellar import prepare_stellar_deposition
from .dust_equilibrium import solve_dust_equilibrium
from .excitation import downward_collision_rates, solve_escape_probability
from .forward import (
    observer_axes, observer_projection, prepare_forward_camera, prepare_forward_illumination, prepare_nonlocal_geometry,
    render_forward, view_product_prefix,
)
from .illumination import (
    PointSourcePaths,
    blackbody_spectral_luminosity,
    point_source_flux,
    point_source_mean_intensity,
    prepare_point_source_paths,
)
from .illumination_input import validate_mueller_table
from .instrument import (
    apply_spectral_channels,
    convolve_stokes_beam,
    gaussian_beam_kernel,
    spectral_channel_weights,
)
from .interferometry import baselines_in_wavelengths, sample_stokes_visibilities
from .line_model import prepare_line_catalogs
from .molecular import (
    gaussian_doppler_offsets,
    gaussian_doppler_parameters,
    lte_line_integrated_extinction,
    population_line_coefficients,
    radio_frequency_offset,
    render_gaussian_line,
    render_gaussian_spectrum,
)
from .mueller_cartesian import (
    mueller_cartesian_emissivity, render_mueller_cartesian, render_mueller_emissivity,
    solve_mueller_camera, solve_mueller_cartesian,
)
from .mueller_phase import mueller_phase_matrix
from .dipole import dipole_line_coefficients, dipole_rate_table, rotor_line_coefficients, rotor_rate_table
from ._overlap import SharedSpectrum, shared_frequency_grid
from .nonlocal_cartesian import solve_nonlocal_cartesian
from .nonlocal_excitation import solve_nonlocal_slab
from .oblique import prepare_oblique_camera
from .population_camera import render_population_spectrum
from .parameters import forward_parameters
from .projection import prepare_conservative_projection, project_column
from .rayleigh_cartesian import rayleigh_point_source_moments, render_rayleigh_cartesian, solve_rayleigh_cartesian
from .rayleigh_slab import solve_rayleigh_slab
from .scattering import rayleigh_scattering_emissivity
from .stokes import formal_solve, propagate_cell, propagation_matrix, rotate_stokes
from .voigt import voigt_line_profile
from .workflow import load_forward_fields, run_forward
from .zeeman import render_zeeman_triplet, weak_zeeman_emissivity, zeeman_triplet_coefficients

__all__ = [
    "RayPaths",
    "PointSourcePaths",
    "ForwardConfig",
    "aligned_cartesian_sources",
    "aligned_point_sources",
    "apply_spectral_channels",
    "baselines_in_wavelengths",
    "blackbody_spectral_luminosity",
    "cell_center_ray_paths",
    "convolve_stokes_beam",
    "config_from_mapping",
    "config_to_mapping",
    "downward_collision_rates",
    "formal_solve",
    "forward_parameters",
    "gaussian_beam_kernel",
    "gaussian_doppler_offsets",
    "gaussian_doppler_parameters",
    "integrate_optically_thin",
    "linear_polarization",
    "load_anomalous_catalog",
    "load_config",
    "load_corefinder",
    "load_forward_fields",
    "load_lamda_catalog",
    "lte_line_integrated_extinction",
    "mueller_cartesian_emissivity",
    "mueller_phase_matrix",
    "observer_axes",
    "observer_projection",
    "planck_nu",
    "planck_nu_difference",
    "point_source_flux",
    "point_source_mean_intensity",
    "prepare_stellar_deposition",
    "population_line_coefficients",
    "prepare_aligned_material",
    "prepare_chord_quadrature",
    "prepare_conservative_projection",
    "prepare_forward_camera",
    "prepare_forward_illumination",
    "prepare_line_catalogs",
    "prepare_nonlocal_geometry",
    "prepare_oblique_camera",
    "prepare_point_source_paths",
    "project_column",
    "propagate_cell",
    "propagation_matrix",
    "radio_frequency_offset",
    "rayleigh_point_source_moments",
    "rayleigh_scattering_emissivity",
    "render_aligned_rays",
    "render_forward",
    "render_gaussian_line",
    "render_gaussian_spectrum",
    "render_population_spectrum",
    "render_mueller_cartesian",
    "render_mueller_emissivity",
    "render_rayleigh_cartesian",
    "render_thermal_dust",
    "render_thermal_dust_contrast",
    "render_zeeman_pattern",
    "render_zeeman_triplet",
    "rotate_stokes",
    "run_forward",
    "sample_stokes_visibilities",
    "solve_aligned_cartesian",
    "solve_dust_equilibrium",
    "solve_escape_probability",
    "solve_nonlocal_slab",
    "SharedSpectrum",
    "dipole_rate_table",
    "rotor_line_coefficients",
    "rotor_rate_table",
    "dipole_line_coefficients",
    "shared_frequency_grid",
    "solve_nonlocal_cartesian",
    "solve_mueller_camera",
    "solve_mueller_cartesian",
    "solve_rayleigh_cartesian",
    "solve_rayleigh_slab",
    "spectral_channel_weights",
    "thermal_dust_coefficients",
    "thermal_dust_emissivity",
    "trace_cartesian_rays",
    "validate_mueller_table",
    "view_product_prefix",
    "voigt_line_profile",
    "weak_zeeman_emissivity",
    "weak_zeeman_fit",
    "zeeman_pattern_coefficients",
    "zeeman_population_pattern_coefficients",
    "zeeman_triplet_coefficients",
]
