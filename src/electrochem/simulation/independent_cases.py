"""Reference cases driven by transport rather than prescribed peaks or walls."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np

from electrochem.core import CVInput, Direction, LSVInput

from .fc_cases import make_cv_trace
from .fixtures import ESWCase, FcCase, FcTruth, esw_truth, measured_trace, peak_position, sampled_progress, simulation_metadata
from .physical import DiffusionGrid, ReactiveSweep, RedoxModel, solve_reactive_sweep, solve_redox_cv, triangular_program

INDEPENDENT_ESW_IDS = ("esw_fv_transport", "esw_fv_surface_loss")
INDEPENDENT_FC_IDS = ("fc_fv_nernst", "fc_fv_butler_volmer", "fc_fv_oxidized_loss")


def independent_esw_case(
    case_id: str, seed: int = 41, *, grid: DiffusionGrid | None = None, step_v: float = .001,
    noise_sigma: float = .0003,
) -> ESWCase:
    if case_id not in INDEPENDENT_ESW_IDS:
        raise KeyError(case_id)
    film = case_id == "esw_fv_surface_loss"
    rng = np.random.default_rng(seed)
    grid = DiffusionGrid() if grid is None else grid
    model = ReactiveSweep(film_capacity_mol_m2=.00030 if film else None)
    span, scan_rate = (1.2 if film else .83), .05
    progress = sampled_progress(span, step_v, rng)
    time = progress / scan_rate
    result = solve_reactive_sweep(progress, time, model, grid)
    reference_grid = DiffusionGrid(cells=480, length_m=result.conservation.domain_length_m)
    ref_progress = sampled_progress(span, .00025, rng)
    reference = solve_reactive_sweep(ref_progress, ref_progress / scan_rate, model, reference_grid)
    potential = 3.0 + progress
    trace = measured_trace(
        potential, .024 + .12 * progress + result.faradaic_density_ma_cm2 + rng.normal(0, noise_sigma, progress.size),
        time, simulation_metadata(scan_rate_v_s=scan_rate), density=True,
    )
    peak_locations = ()
    if film:
        peak_locations = (peak_position(3.0 + ref_progress, reference.faradaic_density_ma_cm2),)
    truth = esw_truth(3.0 + ref_progress, reference.faradaic_density_ma_cm2, max(.10, 6 * noise_sigma),
                      peak_locations, not film)
    data = LSVInput(sample_id=case_id, formulation_id="synthetic-finite-volume", trace=trace, direction=Direction.ANODIC)
    return ESWCase(case_id, seed, "B", data, truth, {
        "generator": "finite_volume_reactant", "model": asdict(model), "grid": asdict(grid),
        "reference_grid": asdict(reference_grid), "noise_sigma": noise_sigma, "step_v": step_v,
        "reference_step_v": .00025, "scan_rate_v_s": scan_rate, "span_v": span,
        "measured_conservation": asdict(result.conservation), "reference_conservation": asdict(reference.conservation),
        "final_active_fraction": float(result.active_fraction[-1]),
    })


def independent_fc_case(
    case_id: str, seed: int = 41, *, grid: DiffusionGrid | None = None, step_v: float = .001,
    noise_ma: float = .000025,
) -> FcCase:
    if case_id not in INDEPENDENT_FC_IDS:
        raise KeyError(case_id)
    rng = np.random.default_rng(seed)
    grid = DiffusionGrid() if grid is None else grid
    model = RedoxModel(concentration_mol_m3=1.0, electrode_area_cm2=.40)
    if case_id == "fc_fv_butler_volmer":
        model = replace(model, boundary="butler_volmer", k0_m_s=1.1e-6)
    elif case_id == "fc_fv_oxidized_loss":
        model = replace(model, oxidized_loss_s_1=.30)
    potential, time = triangular_program(max_step_v=step_v)
    result = solve_redox_cv(potential, time, model, grid)
    reference_grid = DiffusionGrid(cells=480, length_m=result.conservation.domain_length_m)
    ref_potential, ref_time = triangular_program(max_step_v=.00025)
    reference = solve_redox_cv(ref_potential, ref_time, model, reference_grid)
    vertex = int(np.argmax(potential))
    ref_vertex = int(np.argmax(ref_potential))
    direction = np.where(np.arange(time.size) <= vertex, 1.0, -1.0)
    background = .022 + .010 * potential + .004 * direction
    metadata = simulation_metadata(electrode_area_cm2=model.electrode_area_cm2)
    primary = make_cv_trace(
        case_id + "-sample", 1.0, metadata, potential,
        background + result.oxidation_current_ma + rng.normal(0, noise_ma, time.size), time,
    )
    blank = make_cv_trace(
        case_id + "-blank", 0.0, metadata, potential, background + rng.normal(0, noise_ma, time.size), time,
    )
    faradaic = reference.oxidation_current_ma
    truth = FcTruth(
        peak_position(ref_potential[:ref_vertex + 1], faradaic[:ref_vertex + 1]),
        peak_position(ref_potential[ref_vertex:], -faradaic[ref_vertex:]), case_id == "fc_fv_nernst",
    )
    data = CVInput(
        sample_id=case_id, formulation_id="synthetic-electrolyte", traces=(primary,), blank_cv=blank,
    )
    return FcCase(case_id, seed, "B", data, truth, {
        "generator": "finite_volume_redox", "model": asdict(model), "grid": asdict(grid),
        "reference_grid": asdict(reference_grid), "noise_ma": noise_ma, "step_v": step_v, "reference_step_v": .00025,
        "measured_conservation": asdict(result.conservation), "reference_conservation": asdict(reference.conservation),
    })
