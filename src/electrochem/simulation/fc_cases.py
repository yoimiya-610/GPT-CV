"""Parametric multi-experiment CV fixtures with explicit species truth."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from electrochem.core import CVInput, CVTrace, IRStatus, TraceMetadata

from .fixtures import FcCase, FcTruth, measured_trace, simulation_metadata
from .physical import triangular_program


@dataclass(frozen=True, slots=True)
class CVSpecies:
    center_v: float
    separation_v: float
    anodic_ma: float
    cathodic_ratio: float = 1.0
    sigma_v: float = .045
    trailing_sigma_ratio: float = 1.0
    rate_exponent: float = .5


@dataclass(frozen=True, slots=True, kw_only=True)
class CVScenario:
    fc: CVSpecies | None = CVSpecies(.0123, .060, .160, trailing_sigma_ratio=1.03)
    background: tuple[CVSpecies, ...] = ()
    blank: bool = True
    doses: tuple[float, ...] = ()
    rates_v_s: tuple[float, ...] = ()
    step_v: float = .001
    noise_ma: float = .0002
    r_u_ohm: float = 0.0
    compensated_fraction: float = 0.0
    matrix_shift_per_mm_v: float = 0.0
    blank_reference_shift_v: float = 0.0
    background_decay_ma: float = 0.0
    reference: str = "Synthetic RE"
    publish: bool = True
    flags: tuple[str, ...] = ()


_FC = CVScenario().fc
_REV = CVSpecies(.205, .075, .31, sigma_v=.028)
_IRREV = CVSpecies(-.225, .08, .28, cathodic_ratio=0.0, sigma_v=.021, trailing_sigma_ratio=1.35)
_ADSORBED = CVSpecies(.222, .034, .28, sigma_v=.025, rate_exponent=1.0)
_SCENARIOS = {
    "fc_ideal": CVScenario(noise_ma=0.0),
    "fc_not_largest": CVScenario(background=(_REV,)),
    "fc_larger_irreversible_oxidation": CVScenario(background=(_IRREV,)),
    "fc_surface_adsorption_interference": CVScenario(background=(_ADSORBED,)),
    "fc_other_reversible_pair": CVScenario(background=(CVSpecies(-.17, .060, .25, sigma_v=.028),)),
    "fc_strong_blank_overlap": CVScenario(background=(replace(_FC, anodic_ma=.28),), publish=False,
                                         flags=("FC_MATRIX_INTERACTION_POSSIBLE",)),
    "fc_concentration_response": CVScenario(blank=False, doses=(.50, 1.50), background=(_REV,)),
    "fc_diffusion_scan_rates": CVScenario(rates_v_s=(.020, .100)),
    "fc_surface_scan_rates": CVScenario(fc=replace(_FC, rate_exponent=1.0), rates_v_s=(.020, .100), publish=False,
                                       flags=("FC_SURFACE_CONTROL_POSSIBLE",)),
    "fc_ir_broadening": CVScenario(r_u_ohm=320.0),
    "fc_partial_ir": CVScenario(r_u_ohm=360.0, compensated_fraction=.50),
    "fc_absent_reversible_interference": CVScenario(fc=None, background=(_REV,), publish=False, flags=("NO_FC_FOUND",)),
    "fc_ambiguous_pairs": CVScenario(fc=CVSpecies(-.13, .06, .17, sigma_v=.038),
                                    matrix_shift_per_mm_v=0, publish=False, flags=("MULTI_PEAK_AMBIGUOUS",)),
    "fc_oxidized_state_loss": CVScenario(fc=replace(_FC, cathodic_ratio=.45), publish=False,
                                        flags=("FC_INSTABILITY_POSSIBLE",)),
    "fc_matrix_peak_shift": CVScenario(fc=replace(_FC, center_v=-.103),
                                       background=(CVSpecies(.182, .06, .25, sigma_v=.030),),
                                       matrix_shift_per_mm_v=.017, publish=False, flags=("DIFFERENTIAL_ARTIFACT",)),
    "fc_reference_drift": CVScenario(fc=replace(_FC, center_v=-.103),
                                     background=(CVSpecies(.182, .06, .25, sigma_v=.030),),
                                     blank_reference_shift_v=-.017, publish=False, flags=("REFERENCE_DRIFT",)),
    "fc_severe_baseline_overlap": CVScenario(background=(CVSpecies(-.035, .08, .26, sigma_v=.060),),
                                            blank=False, background_decay_ma=.24, publish=False),
    "fc_sparse_peak_top": CVScenario(step_v=.018, publish=False, flags=("PEAK_REFINEMENT_FAILED",)),
    "fc_high_noise": CVScenario(noise_ma=.035, publish=False),
    "fc_without_identity_controls": CVScenario(blank=False, publish=False, flags=("IDENTITY_UNCERTAIN",)),
    "fc_missing_reference_calibration": CVScenario(reference="LTO", flags=("FC_LI_CALIBRATION_UNAVAILABLE",)),
}

FC_SCENARIO_IDS = tuple(_SCENARIOS)


def make_cv_trace(name: str, concentration_mm: float, metadata: TraceMetadata, potential_v, current_ma,
                  time_s, *, replicate_id: str | None = None, drift_bound_v: float = .001) -> CVTrace:
    return CVTrace(
        trace_id=name, trace=measured_trace(potential_v, current_ma, time_s, metadata),
        fc_concentration_mm=concentration_mm, replicate_id=replicate_id, formulation_id="synthetic-electrolyte",
        solvent_id="synthetic EC-DMC", dilution_fraction=.005, reference_drift_bound_v=drift_bound_v,
    )


def _species(potential: np.ndarray, sign: np.ndarray, species: CVSpecies, rate: float) -> np.ndarray:
    center = species.center_v + sign * species.separation_v / 2
    offset = sign * (potential - center)
    sigma = np.where(offset > 0, species.sigma_v * species.trailing_sigma_ratio, species.sigma_v)
    amplitude = species.anodic_ma * (rate / .05)**species.rate_exponent
    return sign * np.where(sign > 0, amplitude, amplitude * species.cathodic_ratio) * np.exp(-.5 * (offset / sigma)**2)


def _trace(case_id: str, scenario: CVScenario, concentration: float, rate: float,
           rng: np.random.Generator, *, role: str) -> CVTrace:
    potential, time = triangular_program(scan_rate_v_s=rate, max_step_v=scenario.step_v)
    switch = int(np.argmax(potential))
    sign = np.ones(potential.size)
    sign[switch + 1:] = -1
    current = .021 + .04 * potential
    if scenario.background_decay_ma:
        current[switch + 1:] += scenario.background_decay_ma * np.exp(-(time[switch + 1:] - time[switch]) / 2.6)
    for other in scenario.background:
        shifted = replace(other, center_v=other.center_v + scenario.matrix_shift_per_mm_v * concentration)
        current += _species(potential, sign, shifted, rate)
    if scenario.fc is not None and concentration > 0:
        current += concentration * _species(potential, sign, scenario.fc, rate)
    if case_id == "fc_ambiguous_pairs" and concentration > 0:
        current += concentration * _species(potential, sign, CVSpecies(.155, .060, .17, sigma_v=.038), rate)
    if scenario.noise_ma:
        current += rng.normal(0, scenario.noise_ma, potential.size)
    metadata = simulation_metadata(
        reference_electrode=scenario.reference, r_u_ohm=scenario.r_u_ohm, scan_rate_v_s=rate,
        ir_compensation_status=IRStatus.PARTIAL if scenario.compensated_fraction else IRStatus.NONE,
        ir_compensation_fraction=scenario.compensated_fraction or None,
    )
    export_axis = potential + scenario.blank_reference_shift_v if role == "blank" else potential
    return make_cv_trace(f"{case_id}-{role}", concentration, metadata, export_axis, current, time)


def generate_fc_case(
    case_id: str, seed: int = 42, *, noise_ma: float | None = None, step_v: float | None = None,
) -> FcCase:
    scenario = _SCENARIOS[case_id]
    scenario = replace(scenario, noise_ma=scenario.noise_ma if noise_ma is None else noise_ma,
                       step_v=scenario.step_v if step_v is None else step_v)
    rng = np.random.default_rng(seed)
    primary = _trace(case_id, scenario, 1.0, .05, rng, role="primary")
    control = _trace(case_id, scenario, 0.0, .05, rng, role="blank") if scenario.blank else None
    doses = tuple(_trace(case_id, scenario, dose, .05, rng, role=f"dose-{index}")
                  for index, dose in enumerate(scenario.doses))
    rates = tuple(_trace(case_id, scenario, 1.0, rate, rng, role=f"rate-{index}")
                  for index, rate in enumerate(scenario.rates_v_s))
    data = CVInput(
        sample_id=case_id, formulation_id="synthetic-electrolyte", traces=(primary, *rates),
        blank_cv=control, concentration_series=doses,
    )
    species = scenario.fc
    truth = FcTruth(
        None if species is None else species.center_v + species.separation_v / 2,
        None if species is None else species.center_v - species.separation_v / 2,
        scenario.publish, scenario.flags,
    )
    return FcCase(case_id, seed, "A", data, truth, {
        "generator": "parametric_signed_cv", **asdict(scenario),
        **({"competing_species": asdict(CVSpecies(.155, .060, .17, sigma_v=.038))} if case_id == "fc_ambiguous_pairs" else {}),
    })
