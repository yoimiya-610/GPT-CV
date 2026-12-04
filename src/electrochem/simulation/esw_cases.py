"""Parametric ESW stress cases with clean operational threshold references."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

from electrochem.core import Direction, IRStatus, LSVInput

from .fixtures import ESWCase, esw_truth, measured_trace, sampled_progress, simulation_metadata


@dataclass(frozen=True, slots=True)
class LocalPeak:
    progress_v: float
    sigma_v: float
    height: float
    trailing_sigma_ratio: float = 1.0


@dataclass(frozen=True, slots=True, kw_only=True)
class SweepScenario:
    kind: str = "exponential"
    direction: Direction = Direction.ANODIC
    span_v: float = 1.2
    peaks: tuple[LocalPeak, ...] = ()
    wall_start_v: float = .58
    wall_scale: float = .085
    wall_exponent_per_v: float = 5.5
    plateau_current: float = .22
    plateau_rise_v: float = .045
    scale: float = 1.0
    noise_sigma: float = .001
    baseline_intercept: float = .025
    baseline_slope: float = .12
    step_v: float = .001
    irregular: bool = False
    real_time: bool = True
    density: bool = True
    scan_rate_recorded: bool = True
    instrument_spike: float | None = None
    invalid_current: bool = False
    resistance_ohm: float = 0.0
    applied_fraction: float = 0.0
    ocp_progress_v: float | None = None
    second_cycle_fraction: float | None = None
    publish: bool = True
    flags: tuple[str, ...] = ()


_LOCAL = LocalPeak(.39, .032, .68, 1.2)
_SCENARIOS = {
    "esw_clean_anodic": SweepScenario(),
    "esw_clean_cathodic": SweepScenario(direction=Direction.CATHODIC),
    "esw_single_local_peak": SweepScenario(kind="quiet", peaks=(_LOCAL,), publish=False,
                                         flags=("CENSORED_NO_SUSTAINED_ONSET",)),
    "esw_multiple_local_peaks": SweepScenario(peaks=(LocalPeak(.30, .025, .70), LocalPeak(.60, .030, .55)),
                                             wall_start_v=.82, span_v=1.35),
    "esw_peak_wall_overlap": SweepScenario(kind="overlap", peaks=(LocalPeak(.59, .055, .64),),
                                          publish=False, noise_sigma=0, flags=("PEAK_WALL_OVERLAP",)),
    "esw_no_boundary": SweepScenario(kind="quiet", publish=False, flags=("CENSORED_NO_SUSTAINED_ONSET",)),
    "esw_high_noise_tilt": SweepScenario(noise_sigma=.027, baseline_slope=.22),
    "esw_cycle_decay": SweepScenario(kind="quiet", peaks=(_LOCAL,), second_cycle_fraction=.40, publish=False,
                                    flags=("REACTION_DEPLETION_POSSIBLE",)),
    "esw_plateau": SweepScenario(kind="plateau", wall_start_v=.48),
    "esw_short_subthreshold_gap": SweepScenario(kind="short_gap", wall_start_v=.48, span_v=1.25, noise_sigma=0,
                                               flags=("SUSTAINED_SHORT_GAP",)),
    "esw_passivation_like": SweepScenario(kind="decay", publish=False, flags=("PASSIVATION_LIKE_RESPONSE",)),
    "esw_truncated_peak": SweepScenario(kind="quiet", peaks=(LocalPeak(.80, .030, .95),), span_v=.827,
                                       noise_sigma=0, publish=False, flags=("INSUFFICIENT_TAIL",)),
    "esw_single_terminal_spike": SweepScenario(kind="quiet", instrument_spike=2.0, publish=False,
                                              flags=("UNSUPPORTED_THRESHOLD_EXCURSION",)),
    "esw_ocp_local_peak": SweepScenario(kind="quiet", peaks=(LocalPeak(.30, .028, .95),), ocp_progress_v=.30,
                                       publish=False, flags=("CENSORED_NO_SUSTAINED_ONSET",)),
    "esw_ir_axis_distortion": SweepScenario(resistance_ohm=140., instrument_spike=2.5, publish=False,
                                          flags=("IR_AXIS_DISTORTED",)),
    "esw_nonuniform": SweepScenario(irregular=True, direction=Direction.CATHODIC),
    "esw_missing_time_area_rate": SweepScenario(kind="quiet", peaks=(_LOCAL,), density=False, real_time=False,
                                               scan_rate_recorded=False, publish=False,
                                               flags=("CHARGE_TIME_OR_SCAN_RATE_UNAVAILABLE",)),
    "esw_low_current_density": SweepScenario(scale=.10, span_v=1.30, noise_sigma=.0002),
    "esw_high_current_density": SweepScenario(scale=8.0, noise_sigma=.002),
    "esw_invalid_current": SweepScenario(kind="quiet", invalid_current=True, publish=False),
}

ESW_SCENARIO_IDS = tuple(_SCENARIOS)


def _faradaic(x: np.ndarray, scenario: SweepScenario) -> np.ndarray:
    start = scenario.wall_start_v
    if scenario.kind == "exponential":
        result = scenario.wall_scale * np.expm1(np.maximum(x - start, 0) * scenario.wall_exponent_per_v)
    elif scenario.kind in ("plateau", "short_gap"):
        result = scenario.plateau_current * np.clip((x - start) / scenario.plateau_rise_v, 0, 1)
        if scenario.kind == "short_gap":
            result *= 1 - np.exp(-.5 * ((x - .90) / .0038)**2)
    elif scenario.kind == "overlap":
        result = .28 * np.clip((x - .54) / .29, 0, 1)
    elif scenario.kind == "decay":
        rise = .80 * np.clip((x - .30) / .10, 0, 1)
        result = np.where(x <= .40, rise, .045 + .755 * np.exp(-(x - .40) / .14))
    elif scenario.kind == "quiet":
        result = np.zeros_like(x)
    else:
        raise ValueError(f"Unknown synthetic sweep model {scenario.kind!r}")
    for peak in scenario.peaks:
        offset = x - peak.progress_v
        width = np.where(offset <= 0, peak.sigma_v, peak.sigma_v * peak.trailing_sigma_ratio)
        result += peak.height * np.exp(-.5 * (offset / width)**2)
    return result * scenario.scale


def generate_esw_case(
    case_id: str, seed: int = 42, *, noise_sigma: float | None = None, step_v: float | None = None,
) -> ESWCase:
    scenario = _SCENARIOS[case_id]
    scenario = replace(scenario,
                       noise_sigma=scenario.noise_sigma if noise_sigma is None else noise_sigma,
                       step_v=scenario.step_v if step_v is None else step_v)
    rng = np.random.default_rng(seed)
    x = sampled_progress(scenario.span_v, scenario.step_v, rng, irregular=scenario.irregular)
    direction = scenario.direction.sign
    origin = 3.0
    potential = origin + direction * x
    time = x / .05 if scenario.real_time else None
    metadata = simulation_metadata(
        electrode_area_cm2=.20 if scenario.density else None, scan_rate_v_s=.05 if scenario.scan_rate_recorded else None,
        r_u_ohm=scenario.resistance_ohm, cycle_index=1,
        ir_compensation_status=IRStatus.PARTIAL if scenario.applied_fraction else IRStatus.NONE,
        ir_compensation_fraction=scenario.applied_fraction or None,
    )
    background = scenario.baseline_intercept + scenario.baseline_slope * x
    current = background + direction * _faradaic(x, scenario) + rng.normal(0, scenario.noise_sigma, x.size)
    trace = measured_trace(
        potential, current, time, metadata, density=scenario.density, instrument_spike=scenario.instrument_spike,
        invalid_current_index=-1 if scenario.invalid_current else None,
    )
    cycle2 = None
    if scenario.second_cycle_fraction is not None:
        cycle2 = measured_trace(
            potential, background + direction * scenario.second_cycle_fraction * _faradaic(x, scenario)
            + rng.normal(0, scenario.noise_sigma, x.size), time, replace(metadata, cycle_index=2), density=scenario.density,
        )
    truth_grid = np.linspace(0, scenario.span_v, 24001)
    threshold = max(.10, 6 * scenario.noise_sigma)
    peak_locations = tuple(origin + direction * peak.progress_v for peak in scenario.peaks)
    peak_class = "LOCAL_PEAK" if peak_locations else None
    if scenario.kind == "overlap":
        peak_class = "OVERLAPPED"
    elif case_id == "esw_truncated_peak":
        peak_class = "TRUNCATED_EVENT"
    elif scenario.kind == "decay":
        peak_locations, peak_class = (origin + direction * .40,), "PASSIVATION_LIKE"
    truth = esw_truth(
        origin + direction * truth_grid, _faradaic(truth_grid, scenario), threshold,
        peak_locations, scenario.publish, scenario.flags, peak_class,
    )
    data = LSVInput(
        sample_id=case_id, formulation_id=case_id, trace=trace, cycle2_data=cycle2, direction=scenario.direction,
        ocp_v=None if scenario.ocp_progress_v is None else origin + direction * scenario.ocp_progress_v,
    )
    return ESWCase(case_id, seed, "A", data, truth, {"generator": "parametric_signed_sweep", **asdict(scenario)})
