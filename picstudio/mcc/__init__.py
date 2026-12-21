"""Monte Carlo collisions with a neutral background gas (the ``electrostatic_mcc`` solver).

See docs/MCC.md for the physics and picstudio/mcc/gases/README.md for the cross-section data.
"""
from .collisions import MCC_SOLVER, PRESSURE_UNITS, MonteCarloCollisions, is_mcc, settings, validate
from .gas import BUILTIN_GASES, GasData, available_gases, check_gas_folder, gas_dir

__all__ = ["MCC_SOLVER", "PRESSURE_UNITS", "MonteCarloCollisions", "is_mcc", "settings", "validate",
           "BUILTIN_GASES", "GasData", "available_gases", "check_gas_folder", "gas_dir"]
