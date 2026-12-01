"""Reference-aware voltage conversion using a qualified Fc midpoint only."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from electrochem.core.models import FloatArray, readonly_array

from .experiments import label
from .models import FcResult


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ReferencedPotential:
    values_v: float | FloatArray
    reference_electrode: str
    reference_scale_id: str | None = None
    uncertainty_v: float | FloatArray | None = None
    calibration_uncertainty_v: float | None = None
    midpoint_numerical_sensitivity_v: float | None = None
    unquantified_sources: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        values = np.asarray(self.values_v, dtype=float)
        if values.ndim > 1 or not values.size or not np.all(np.isfinite(values)) or not label(self.reference_electrode):
            raise ValueError("Potential requires finite scalar or one-dimensional values and a named reference")
        object.__setattr__(self, "values_v", float(values) if values.ndim == 0 else readonly_array(values))
        if self.uncertainty_v is not None:
            uncertainty = np.asarray(self.uncertainty_v, dtype=float)
            if (uncertainty.ndim and uncertainty.shape != values.shape
                    or not np.all(np.isfinite(uncertainty)) or np.any(uncertainty < 0)):
                raise ValueError("Potential uncertainty must be nonnegative and scalar or match the values")
            object.__setattr__(self, "uncertainty_v", float(uncertainty) if uncertainty.ndim == 0 else readonly_array(uncertainty))


def is_lithium_reference(reference: str | None) -> bool:
    return label(reference).replace(" ", "") in {"li/li+", "li+/li"}


def lithium_reference_midpoint(fc_result: FcResult) -> tuple[float | None, float | None]:
    """Return Li versus Fc and its separate RE/Li calibration contribution."""
    midpoint = fc_result.e_half_v
    if midpoint is None:
        return None, None
    reference = fc_result.diagnostics.reference_electrode
    if is_lithium_reference(reference):
        return -midpoint, None
    calibration = fc_result.diagnostics.reference_calibration
    if (calibration is None or not label(reference) or label(reference) != label(calibration.reference_electrode)
            or calibration.uncertainty_v is None):
        return None, None
    return -(midpoint + calibration.potential_vs_li_v), calibration.uncertainty_v


def convert_potential_to_fc(potential: ReferencedPotential, fc_result: FcResult) -> ReferencedPotential:
    """Convert compatible RE/Li potentials to Fc/Fc⁺ and preserve uncertainty components."""
    if fc_result.e_half_v is None:
        raise ValueError("Potential conversion requires a qualified Fc internal reference")
    reference = fc_result.diagnostics.reference_electrode
    trace = fc_result.diagnostics.prepared_spiked
    scale_id = None if trace is None else trace.trace.metadata.reference_scale_id
    lithium = is_lithium_reference(potential.reference_electrode)
    same_source = label(reference) == label(potential.reference_electrode) or (
        lithium and is_lithium_reference(reference)
    )
    calibration_uncertainty = None
    if same_source:
        if (scale_id is not None or potential.reference_scale_id is not None) and scale_id != potential.reference_scale_id:
            raise ValueError("Potential and Fc midpoint reference-scale identifiers differ")
        shift = -fc_result.e_half_v
    elif lithium:
        shift, calibration_uncertainty = lithium_reference_midpoint(fc_result)
        if shift is None:
            raise ValueError("Conversion from Li/Li+ requires a matching RE-to-Li calibration with uncertainty")
    else:
        raise ValueError("Potential must use the same reference scale as the Fc midpoint or a calibrated Li/Li+ scale")
    uncertainty = fc_result.diagnostics.uncertainty
    missing = list(potential.unquantified_sources)
    if uncertainty is not None:
        missing.extend(uncertainty.unresolved_sources)
    if potential.uncertainty_v is None:
        missing.append("input_potential_uncertainty")
    return ReferencedPotential(
        values_v=np.asarray(potential.values_v) + shift, reference_electrode="Fc/Fc+",
        reference_scale_id=f"{fc_result.sample_id}/{fc_result.formulation_id}",
        uncertainty_v=potential.uncertainty_v, calibration_uncertainty_v=calibration_uncertainty,
        midpoint_numerical_sensitivity_v=fc_result.uncertainty_v, unquantified_sources=tuple(dict.fromkeys(missing)),
    )
