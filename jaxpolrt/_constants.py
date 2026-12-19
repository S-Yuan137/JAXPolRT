"""SI constants and the gas-mass convention used by the forward models."""

# Exact defining constants of the SI.
_PLANCK_CONSTANT = 6.62607015e-34  # J s
_BOLTZMANN_CONSTANT = 1.380649e-23  # J K^-1
_LIGHT_SPEED = 299_792_458.0  # m s^-1

# Gas per H2 molecule including helium, assuming 2.8 hydrogen masses.
_MASS_PER_H2_KG = 2.8 * 1.6735575e-27
