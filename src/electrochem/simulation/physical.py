"""One-dimensional finite-volume models independent of the analysis engine."""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite, log, sqrt
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.constants import R, physical_constants
from scipy.linalg import solve_banded
from scipy.optimize import brentq
from scipy.special import expit

FARADAY = physical_constants["Faraday constant"][0]
FloatVector = NDArray[np.float64]


def _positive(**numbers: float) -> None:
    for name, value in numbers.items():
        if not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class DiffusionGrid:
    cells: int = 160
    length_m: float | None = None
    diffusion_lengths: float = 6.0

    def __post_init__(self) -> None:
        if type(self.cells) is not int or self.cells < 4:
            raise ValueError("cells must be an integer >= 4")
        _positive(diffusion_lengths=self.diffusion_lengths)
        if self.length_m is not None:
            _positive(length_m=self.length_m)

    def spacing(self, duration_s: float, diffusivity_m2_s: float) -> float:
        length = self.length_m
        if length is None:
            length = self.diffusion_lengths * sqrt(duration_s * diffusivity_m2_s)
        return length / self.cells


@dataclass(frozen=True, slots=True, kw_only=True)
class RedoxModel:
    e0_v: float = 0.012
    concentration_mol_m3: float = 1.0
    reduced_diffusion_m2_s: float = 9.0e-10
    oxidized_diffusion_m2_s: float = 9.0e-10
    temperature_k: float = 298.15
    electrons: int = 1
    electrode_area_cm2: float = 0.2
    boundary: Literal["nernst", "butler_volmer"] = "nernst"
    k0_m_s: float = 2.0e-4
    alpha: float = 0.5
    oxidized_loss_s_1: float = 0.0
    bulk_oxidized_fraction: float = 0.0

    def __post_init__(self) -> None:
        _positive(concentration_mol_m3=self.concentration_mol_m3, reduced_diffusion_m2_s=self.reduced_diffusion_m2_s,
                  oxidized_diffusion_m2_s=self.oxidized_diffusion_m2_s, temperature_k=self.temperature_k,
                  electrode_area_cm2=self.electrode_area_cm2, k0_m_s=self.k0_m_s)
        if type(self.electrons) is not int or self.electrons < 1 or not 0 < self.alpha < 1:
            raise ValueError("An integer electron count and transfer coefficient in (0, 1) are required")
        if not isfinite(self.e0_v) or not isfinite(self.oxidized_loss_s_1) or self.oxidized_loss_s_1 < 0:
            raise ValueError("e0_v and the loss rate must be finite, with a nonnegative loss rate")
        if self.boundary not in ("nernst", "butler_volmer") or not 0 <= self.bulk_oxidized_fraction <= 1:
            raise ValueError("Invalid redox boundary or bulk oxidized fraction")


@dataclass(frozen=True, slots=True, kw_only=True)
class ReactiveSweep:
    """A one-way charge transfer with optional flux-driven surface deactivation."""

    kinetic_reference_v: float = 0.60
    concentration_mol_m3: float = 4.0
    diffusivity_m2_s: float = 8.0e-10
    temperature_k: float = 298.15
    k0_m_s: float = 1.5e-6
    alpha: float = 0.45
    electrons: int = 1
    film_capacity_mol_m2: float | None = None

    def __post_init__(self) -> None:
        _positive(concentration_mol_m3=self.concentration_mol_m3, diffusivity_m2_s=self.diffusivity_m2_s,
                  temperature_k=self.temperature_k, k0_m_s=self.k0_m_s)
        if not isfinite(self.kinetic_reference_v) or not 0 < self.alpha < 1 or type(self.electrons) is not int or self.electrons < 1:
            raise ValueError("Invalid reactive-sweep potential or transfer parameters")
        if self.film_capacity_mol_m2 is not None:
            _positive(film_capacity_mol_m2=self.film_capacity_mol_m2)


@dataclass(frozen=True, slots=True)
class Conservation:
    dx_m: float
    domain_length_m: float
    max_step_s: float
    minimum_concentration_mol_m3: float
    initial_inventory_mol_m2: float
    maximum_budget_error_mol_m2: float

    @property
    def relative_budget_error(self) -> float:
        return self.maximum_budget_error_mol_m2 / self.initial_inventory_mol_m2


@dataclass(frozen=True, slots=True, eq=False)
class RedoxRun:
    potential_v: FloatVector
    time_s: FloatVector
    oxidation_current_ma: FloatVector
    reduced_surface_mol_m3: FloatVector
    oxidized_surface_mol_m3: FloatVector
    conservation: Conservation


@dataclass(frozen=True, slots=True, eq=False)
class ReactiveSweepRun:
    scan_progress_v: FloatVector
    time_s: FloatVector
    faradaic_density_ma_cm2: FloatVector
    active_fraction: FloatVector
    surface_concentration_mol_m3: FloatVector
    conservation: Conservation


def triangular_program(
    *, vertex_low_v: float = -0.38, vertex_high_v: float = 0.38, scan_rate_v_s: float = 0.05,
    max_step_v: float = 0.001, cycles: int = 1,
) -> tuple[FloatVector, FloatVector]:
    """Build an anodic-first CV without double-recording switch samples."""
    _positive(scan_rate_v_s=scan_rate_v_s, max_step_v=max_step_v, span_v=vertex_high_v - vertex_low_v)
    if type(cycles) is not int or cycles < 1:
        raise ValueError("cycles must be a positive integer")
    count = max(2, int(np.ceil((vertex_high_v - vertex_low_v) / max_step_v)))
    forward = np.linspace(vertex_low_v, vertex_high_v, count + 1)
    cycle_tail = np.r_[forward[1:], forward[-2::-1]]
    values = np.r_[forward[0], np.tile(cycle_tail, cycles)]
    time = np.r_[0.0, np.cumsum(np.abs(np.diff(values))) / scan_rate_v_s]
    return values, time


def _waveform(potential_v: ArrayLike, time_s: ArrayLike) -> tuple[FloatVector, FloatVector]:
    potential, time = np.asarray(potential_v, dtype=float), np.asarray(time_s, dtype=float)
    if (potential.ndim != 1 or potential.size < 3 or time.shape != potential.shape
            or not np.all(np.isfinite(potential)) or not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0)):
        raise ValueError("The model requires a finite, aligned waveform with strictly increasing time")
    return potential, time


def _redox_rates(model: RedoxModel, potential: FloatVector, dx: float) -> tuple[FloatVector, FloatVector]:
    factor = model.electrons * FARADAY / (R * model.temperature_k)
    eta = factor * (potential - model.e0_v)
    r_half = dx / (2 * model.reduced_diffusion_m2_s)
    o_half = dx / (2 * model.oxidized_diffusion_m2_s)
    if model.boundary == "nernst":
        f_ox, f_red = expit(eta), expit(-eta)
        den = f_ox * r_half + f_red * o_half
        return f_ox / den, f_red / den
    a, c = log(model.k0_m_s) + (1 - model.alpha) * eta, log(model.k0_m_s) - model.alpha * eta
    den = np.logaddexp(0.0, np.logaddexp(a + log(r_half), c + log(o_half)))
    return np.exp(a - den), np.exp(c - den)


def solve_redox_cv(
    potential_v: ArrayLike, time_s: ArrayLike, model: RedoxModel | None = None, grid: DiffusionGrid | None = None,
) -> RedoxRun:
    """Solve planar transport with a Nernst or Butler–Volmer surface boundary."""
    model = RedoxModel() if model is None else model
    grid = DiffusionGrid() if grid is None else grid
    potential, time = _waveform(potential_v, time_s)
    dx = grid.spacing(float(time[-1] - time[0]), max(model.reduced_diffusion_m2_s, model.oxidized_diffusion_m2_s))
    bulk = model.concentration_mol_m3 * np.array([1 - model.bulk_oxidized_fraction, model.bulk_oxidized_fraction])
    state = np.tile(bulk, grid.cells)
    inventory = float(state.sum() * dx)
    diffusivity = np.array([model.reduced_diffusion_m2_s, model.oxidized_diffusion_m2_s])
    oxidation, reduction = _redox_rates(model, potential, dx)
    flux = np.empty_like(time)
    surface = np.empty((2, time.size))
    minimum = float(state.min())
    budget, maximum_residual = inventory, 0.0
    flux[0] = oxidation[0] * state[0] - reduction[0] * state[1]
    surface[:, 0] = state[:2] + np.array([-1, 1]) * flux[0] * dx / (2 * diffusivity)
    for i, dt in enumerate(np.diff(time), start=1):
        q = diffusivity * dt / dx**2
        loss = dt * model.oxidized_loss_s_1
        a, c = oxidation[i] * dt / dx, reduction[i] * dt / dx
        band = np.zeros((5, state.size))
        band[2] = np.tile(1 + 2 * q + np.array([0, loss]), grid.cells)
        band[2, :2] += np.array([a, c]) - q
        band[2, -2:] += q
        band[1, 1], band[3, 0] = -c, -a
        band[0, 2:] = band[4, :-2] = np.tile(-q, grid.cells - 1)
        rhs = state.copy()
        rhs[-2:] += 2 * q * bulk
        state = solve_banded((2, 2), band, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
        flux[i] = oxidation[i] * state[0] - reduction[i] * state[1]
        surface[:, i] = state[:2] + np.array([-1, 1]) * flux[i] * dx / (2 * diffusivity)
        flux_from_bulk = float(np.sum(2 * diffusivity / dx * (bulk - state[-2:])))
        budget += dt * flux_from_bulk - loss * float(state[1::2].sum()) * dx
        maximum_residual = max(maximum_residual, abs(float(state.sum() * dx) - budget))
        minimum = min(minimum, float(state.min()))
    current = flux * model.electrons * FARADAY * model.electrode_area_cm2 * 0.1
    audit = Conservation(dx, grid.cells * dx, float(np.diff(time).max()), minimum, inventory, maximum_residual)
    return RedoxRun(potential, time, current, surface[0], surface[1], audit)


def solve_reactive_sweep(
    progress_v: ArrayLike, time_s: ArrayLike, model: ReactiveSweep | None = None, grid: DiffusionGrid | None = None,
) -> ReactiveSweepRun:
    """Solve an irreversible, transport-limited reaction with optional film growth."""
    model = ReactiveSweep() if model is None else model
    grid = DiffusionGrid() if grid is None else grid
    progress, time = _waveform(progress_v, time_s)
    if np.any(np.diff(progress) <= 0):
        raise ValueError("Reactive sweep progress must be strictly increasing")
    diffusivity = model.diffusivity_m2_s
    dx = grid.spacing(float(time[-1] - time[0]), diffusivity)
    bulk = model.concentration_mol_m3
    state = np.full(grid.cells, bulk)
    inventory = float(state.sum() * dx)
    budget, maximum_residual, minimum = inventory, 0.0, bulk
    log_rate = log(model.k0_m_s) + model.alpha * model.electrons * FARADAY / (
        R * model.temperature_k
    ) * (progress - model.kinetic_reference_v)
    log_half_cell = log(dx / (2 * diffusivity))
    active = 1.0
    activity, surface, flux = np.empty_like(time), np.empty_like(time), np.empty_like(time)
    surface[0] = bulk * exp(-float(np.logaddexp(0.0, log_rate[0] + log_half_cell)))
    activity[0] = 1.0
    flux[0] = bulk * exp(float(log_rate[0] - np.logaddexp(0.0, log_rate[0] + log_half_cell)))
    for i, dt in enumerate(np.diff(time), start=1):
        q = diffusivity * dt / dx**2
        band = np.full((3, grid.cells), -q)
        band[1] = 1 + 2 * q
        band[1, 0] -= q
        band[1, -1] += q
        rhs = state.copy()
        rhs[-1] += 2 * q * bulk
        capacity = model.film_capacity_mol_m2
        if capacity is None:
            local_rate = log_rate[i]
            log_resistance = float(np.logaddexp(0.0, local_rate + log_half_cell))
            rate = exp(float(local_rate - log_resistance))
            band[1, 0] += rate * dt / dx
            state = solve_banded((1, 1), band, rhs, overwrite_ab=True, overwrite_b=True, check_finite=False)
            flux[i] = rate * state[0]
            surface[i] = state[0] * exp(-log_resistance)
        else:
            response = np.zeros_like(rhs)
            response[0] = dt / dx
            free, compliance = solve_banded(
                (1, 1), band, np.column_stack((rhs, response)), overwrite_ab=True, check_finite=False,
            ).T
            log_transport = log(compliance[0] + dx / (2 * diffusivity))

            def uptake(fraction: float) -> float:
                if fraction <= 0.0:
                    return 0.0
                log_k = log_rate[i] + log(fraction)
                return free[0] * exp(float(log_k - np.logaddexp(0.0, log_k + log_transport)))

            # Scale the root by the remaining active fraction. When that
            # fraction rounds to zero, its lost inventory still consumed reactant.
            previous = active
            if previous > 0:
                ratio = brentq(lambda fraction: fraction + dt * uptake(previous * fraction) / capacity / previous - 1,
                               0.0, 1.0, xtol=1e-14)
                active = previous * ratio
                flux[i] = capacity * (previous - active) / dt if ratio <= .5 else uptake(active)
            else:
                flux[i] = 0.0
            state = free - compliance * flux[i]
            surface[i] = state[0] - flux[i] * dx / (2 * diffusivity)
        activity[i] = active
        budget += dt * (2 * diffusivity / dx * (bulk - state[-1]) - flux[i])
        maximum_residual = max(maximum_residual, abs(float(state.sum() * dx) - budget))
        minimum = min(minimum, float(state.min()))
    audit = Conservation(dx, grid.cells * dx, float(np.diff(time).max()), minimum, inventory, maximum_residual)
    return ReactiveSweepRun(progress, time, flux * model.electrons * FARADAY * 0.1, activity, surface, audit)
