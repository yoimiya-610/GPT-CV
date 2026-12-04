"""Reproducible synthetic electrochemistry fixtures and independent solvers."""

from .esw_cases import ESW_SCENARIO_IDS, generate_esw_case
from .fc_cases import FC_SCENARIO_IDS, generate_fc_case
from .fixtures import ESWCase, ESWTruth, FcCase, FcTruth
from .independent_cases import INDEPENDENT_ESW_IDS, INDEPENDENT_FC_IDS, independent_esw_case, independent_fc_case
from .physical import DiffusionGrid, ReactiveSweep, RedoxModel, solve_reactive_sweep, solve_redox_cv, triangular_program

__all__ = [
    "DiffusionGrid", "ESWCase", "ESWTruth", "ESW_SCENARIO_IDS", "FcCase", "FcTruth", "FC_SCENARIO_IDS",
    "INDEPENDENT_ESW_IDS", "INDEPENDENT_FC_IDS", "ReactiveSweep", "RedoxModel", "generate_esw_case",
    "generate_fc_case", "independent_esw_case", "independent_fc_case", "solve_reactive_sweep", "solve_redox_cv",
    "triangular_program",
]
