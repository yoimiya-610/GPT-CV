import numpy as np
import pytest
from scipy.constants import R

from electrochem.simulation import DiffusionGrid, ReactiveSweep, RedoxModel, solve_reactive_sweep, solve_redox_cv, triangular_program
from electrochem.simulation.fixtures import peak_position, reference_crossings
from electrochem.simulation.physical import FARADAY


def _redox_positions(run):
    vertex = int(np.argmax(run.potential_v))
    return np.array([
        peak_position(run.potential_v[:vertex + 1], run.oxidation_current_ma[:vertex + 1]),
        peak_position(run.potential_v[vertex:], -run.oxidation_current_ma[vertex:]),
    ])


def test_cv_program_reuses_turns_without_duplicate_samples():
    e, t = triangular_program(vertex_low_v=-.3, vertex_high_v=.4, max_step_v=.002, scan_rate_v_s=.07, cycles=2)
    assert e[0] == e[-1] == -.3
    assert np.count_nonzero(e == .4) == 2
    np.testing.assert_allclose(np.abs(np.diff(e)) / np.diff(t), .07, atol=1e-12)
    assert t[-1] == pytest.approx(40)


@pytest.mark.parametrize(
    "model",
    [
        RedoxModel(oxidized_diffusion_m2_s=5e-10, bulk_oxidized_fraction=.20),
        RedoxModel(boundary="butler_volmer", k0_m_s=1.1e-5, alpha=.38),
        RedoxModel(oxidized_loss_s_1=.30),
    ],
)
def test_redox_budget_and_surface_concentrations(model):
    e, t = triangular_program(max_step_v=.002)
    run = solve_redox_cv(e, t, model)
    assert run.conservation.relative_budget_error < 1e-9
    assert run.conservation.minimum_concentration_mol_m3 >= -1e-12
    assert min(run.reduced_surface_mol_m3.min(), run.oxidized_surface_mol_m3.min()) >= -1e-12
    if model.boundary == "nernst":
        near = np.abs(e - model.e0_v) < .15
        ratio = run.oxidized_surface_mol_m3[near] / run.reduced_surface_mol_m3[near]
        np.testing.assert_allclose(np.log(ratio), FARADAY * (e[near] - model.e0_v) / (R * model.temperature_k), atol=2e-9)


def test_space_time_and_domain_independently_refine_reversible_cv():
    e, t = triangular_program(max_step_v=.001)
    coarse = solve_redox_cv(e, t, grid=DiffusionGrid(cells=80))
    medium = solve_redox_cv(e, t, grid=DiffusionGrid(cells=160))
    fine = solve_redox_cv(e, t, grid=DiffusionGrid(cells=320))
    assert np.linalg.norm(medium.oxidation_current_ma - fine.oxidation_current_ma) < .4 * np.linalg.norm(
        coarse.oxidation_current_ma - fine.oxidation_current_ma
    )
    base_positions = _redox_positions(fine)
    ideal_spacing = 2.218 * R * 298.15 / FARADAY
    assert base_positions[0] - base_positions[1] == pytest.approx(ideal_spacing, abs=.0015)
    long_domain = solve_redox_cv(e, t, grid=DiffusionGrid(cells=427, diffusion_lengths=8))
    np.testing.assert_allclose(base_positions, _redox_positions(long_domain), atol=.00012)
    e0, t0 = triangular_program(max_step_v=.004)
    ef, tf = triangular_program(max_step_v=.0005)
    time_coarse = solve_redox_cv(e0, t0, grid=DiffusionGrid(cells=320))
    time_fine = solve_redox_cv(ef, tf, grid=DiffusionGrid(cells=320))
    assert np.linalg.norm(base_positions - _redox_positions(time_fine)) < .4 * np.linalg.norm(
        _redox_positions(time_coarse) - _redox_positions(time_fine)
    )


def test_film_updates_active_sites_via_the_same_conserved_uptake():
    x = np.linspace(0, 1.2, 1201)
    time = x / .05
    capacity = .00030
    film = solve_reactive_sweep(x, time, ReactiveSweep(film_capacity_mol_m2=capacity))
    control = solve_reactive_sweep(x, time)
    expected = capacity * (1 - film.active_fraction[-1])
    measured = np.sum(film.faradaic_density_ma_cm2[1:] * np.diff(time)) / (.1 * FARADAY)
    assert measured == pytest.approx(expected, rel=1e-8)
    assert film.conservation.relative_budget_error < 1e-9
    assert control.conservation.relative_budget_error < 1e-9
    assert np.all(np.diff(film.active_fraction) <= 0)
    assert film.faradaic_density_ma_cm2.max() > .1
    assert film.faradaic_density_ma_cm2[-1] < .02 < control.faradaic_density_ma_cm2[-1]
    assert reference_crossings(x, film.faradaic_density_ma_cm2, .10)[1] is None


def test_reactive_sweep_threshold_converges_under_grid_and_time_refinement():
    boundaries = []
    for factor in (1, 2, 4):
        x = np.linspace(0, .83, 415 * factor + 1)
        run = solve_reactive_sweep(x, x / .05, grid=DiffusionGrid(cells=100 * factor))
        boundaries.append(reference_crossings(x, run.faradaic_density_ma_cm2, .10)[1])
    assert all(value is not None for value in boundaries)
    assert abs(boundaries[1] - boundaries[2]) < abs(boundaries[0] - boundaries[1]) < .0002


def test_film_consumes_its_inventory_even_when_active_fraction_rounds_to_zero():
    capacity = 1e-5
    time = np.array([0.0, .2, .4])
    run = solve_reactive_sweep([5.0, 5.01, 5.02], time, ReactiveSweep(film_capacity_mol_m2=capacity))
    uptake = np.dot(run.faradaic_density_ma_cm2[1:], np.diff(time)) / (.1 * FARADAY)
    assert np.all(np.diff(run.active_fraction) <= 0)
    assert uptake == pytest.approx(capacity * (1 - run.active_fraction[-1]), rel=1e-10)
    assert uptake > .99 * capacity


def test_physics_rejects_an_invalid_grid_or_clock():
    with pytest.raises(ValueError, match="cells"):
        DiffusionGrid(cells=2)
    with pytest.raises(ValueError, match="strictly increasing time"):
        solve_redox_cv([0, .1, .2], [0, 1, 1])
    with pytest.raises(ValueError, match="progress must be strictly increasing"):
        solve_reactive_sweep([0, .1, 0], [0, 1, 2])
