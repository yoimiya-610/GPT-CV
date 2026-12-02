"""Standalone, headless diagnostic plotting for voltammetric analyses."""

from __future__ import annotations

from math import ceil
from pathlib import Path
from textwrap import fill
from typing import Literal

import numpy as np
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from electrochem.core import CVInput, LSVInput, TraceData
from electrochem.core.validation import measured_total_current_a
from electrochem.esw import ESWResult
from electrochem.esw.models import CurrentMode
from electrochem.fc import FcResult
from electrochem.fc.baseline import evaluate_baseline

Style = Literal["color", "monochrome"]


def _colors(style: Style) -> tuple[str, ...]:
    if style == "monochrome":
        return "#252525", "#777777", "#444444", "#aaaaaa", "#222222"
    if style == "color":
        return "#17365d", "#737e89", "#b45d25", "#7c6889", "#227a6e"
    raise ValueError("style must be color or monochrome")


def _layout(panels: int, title: str, subtitle: str) -> tuple[Figure, tuple[Axes, ...]]:
    rows = ceil(panels / 2)
    figure = Figure(figsize=(11.5, 3.0 * rows + .9), layout="constrained", facecolor="white")
    FigureCanvasAgg(figure)
    figure.suptitle(f"{title}\n{subtitle}", fontsize=12.5, fontweight="bold")
    axes = tuple(figure.subplots(rows, 2, squeeze=False).ravel())
    for axis in axes[:panels]:
        axis.tick_params(direction="in", labelsize=9)
        axis.xaxis.set_major_locator(MaxNLocator(6))
        axis.yaxis.set_major_locator(MaxNLocator(5))
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
    for axis in axes[panels:]:
        axis.set_visible(False)
    return figure, axes


def _save(figure: Figure, target: str | Path, dpi: int) -> Path:
    path = Path(target)
    if path.suffix.lower() not in (".png", ".svg", ".pdf"):
        raise ValueError("Diagnostic figure format must be PNG, SVG, or PDF")
    if isinstance(dpi, bool) or not isinstance(dpi, int) or dpi < 1:
        raise ValueError("dpi must be a positive integer")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=dpi, facecolor="white")
    figure.clear()
    return path


def _legend(axis: Axes) -> None:
    handles, labels = axis.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    if unique:
        axis.legend(unique.values(), unique.keys(), frameon=False, fontsize=8, loc="best", ncol=2 if len(unique) >= 5 else 1)


def _caption(axis: Axes, title: str, x: str = "", y: str = "") -> None:
    axis.set_title(title, loc="left", fontsize=10.5, fontweight="bold")
    if x:
        axis.set_xlabel(x, fontsize=10)
    if y:
        axis.set_ylabel(y, fontsize=10)


def _axis_label(reference: str | None) -> str:
    return f"Potential (V vs {reference or 'undocumented reference'})"


def _rate(metadata) -> str:
    return "scan rate unrecorded" if metadata.scan_rate_v_s is None else f"{metadata.scan_rate_v_s * 1000:g} mV/s"


def _data_origin_label(traces) -> str:
    origins = {trace.source.synthetic for trace in traces if trace is not None}
    if origins == {True, False}:
        return " · Includes Synthetic Data"
    return " · Synthetic Data" if origins == {True} else ""


def _marker(axis: Axes, value: float | None, color: str, linestyle: str, label: str) -> None:
    if value is not None:
        axis.axvline(value, color=color, ls=linestyle, lw=1, label=label)


def _qc(axis: Axes, flags) -> None:
    axis.set_axis_off()
    _caption(axis, "Quality control")
    if flags:
        lines = dict.fromkeys((flag.severity.value.upper(), flag.code) for flag in flags)
        text = "\n".join(fill(f"{severity}  {code}", 53) for severity, code in lines)
    else:
        text = "No QC flags"
    axis.text(.02, .94, text, va="top", transform=axis.transAxes, fontsize=8.5, linespacing=1.30)


def _bar_scores(axis: Axes, labels: list[str], scores: list[float], color: str, title: str) -> None:
    positions = list(range(len(scores)))
    axis.barh(positions, scores, color=color, height=.52, alpha=.87)
    axis.set_yticks(positions, labels)
    axis.tick_params(axis="y", labelsize=8)
    axis.invert_yaxis()
    axis.set_xlim(0, 1.05)
    _caption(axis, title, "Score (0–1)")


def _esw_current(trace: TraceData, mode: CurrentMode | None) -> tuple[np.ndarray | None, str]:
    if mode is CurrentMode.DENSITY or (mode is None and trace.current_density_ma_cm2 is not None):
        density = trace.current_density_ma_cm2
        if density is None and trace.current_a is not None and trace.metadata.electrode_area_cm2:
            density = trace.current_a * 1000 / trace.metadata.electrode_area_cm2
        return density, "mA/cm²"
    total = measured_total_current_a(trace)
    return (None if total is None else total * 1000), "mA"


def _esw_observation(axis, lsv_input, result, colors, potential_label) -> None:
    ink, gray, amber, purple, green = colors
    raw = lsv_input.trace
    current, unit = _esw_current(raw, result.current_mode)
    if current is not None:
        axis.plot(raw.potential_v, current, color=gray, lw=.85, label="Exported sweep")
    if lsv_input.cycle2_data is not None:
        second, unit2 = _esw_current(lsv_input.cycle2_data, result.current_mode)
        if second is not None and unit2 == unit:
            axis.plot(lsv_input.cycle2_data.potential_v, second, color=purple, ls=":", lw=.9, label="Cycle 2 exported")
    for segment in result.diagnostics.segments:
        if result.diagnostics.axis_basis == "ir_corrected" and not np.allclose(
            raw.potential_v[segment.source_indices], segment.potential_v, atol=1e-9, rtol=0, equal_nan=True,
        ):
            axis.plot(segment.potential_v, segment.current_signal, color=ink, lw=.7, label="iR corrected")
        axis.plot(segment.potential_v, segment.filtered.smooth, color=ink, lw=1.1, label="Smoothed")
        if segment.baseline is not None:
            axis.plot(segment.potential_v, segment.baseline, color=green, ls="--", lw=1, label="Background")
    tangent = result.diagnostics.tangent
    if tangent is not None and tangent.valid:
        for fit, name in ((tangent.background, "Background tangent"), (tangent.reaction, "Reaction tangent")):
            x = np.linspace(*fit.interval_v, 100)
            axis.plot(x, fit.slope_per_v * x + fit.intercept, color=amber, ls="-.", lw=.9, label=name)
        _marker(axis, tangent.intersection_v, amber, ":", "Tangent intersection")
    _caption(axis, "Observed sweep and background", potential_label, f"Current ({unit})")
    _legend(axis)


def _esw_boundary_panel(axis, result, colors, potential_label, unit) -> None:
    ink, gray, amber, purple, green = colors
    for segment in result.diagnostics.segments:
        if segment.normalized_corrected_smooth is not None:
            axis.plot(segment.potential_v, segment.normalized_corrected_smooth, color=ink, lw=1.1,
                      label="Direction-normalized signal")
    threshold = result.threshold_used_ma_cm2 if unit == "mA/cm²" else result.threshold_used_ma
    if threshold is not None:
        axis.axhline(threshold, color=amber, ls="--", lw=1, label=f"Threshold {threshold:.3g}")
    region = result.diagnostics.reverse_sustained_region
    if region is not None:
        axis.axvspan(region.start_v, region.end_v, color=green, alpha=.12, label="Reverse candidate")
        for low, high in region.subthreshold_intervals_v:
            axis.axvspan(low, high, color=gray, alpha=.27, label="Subthreshold gap")
    overlap = result.diagnostics.overlap
    if overlap is not None and overlap.candidate_interval_v is not None:
        axis.axvspan(*overlap.candidate_interval_v, color=purple, alpha=.22, hatch="///", label="Peak/wall overlap")
    for peak in result.localized_reaction_peaks:
        height = peak.corrected_peak_height_ma_cm2 if unit == "mA/cm²" else peak.corrected_peak_height_ma
        if height is not None:
            axis.scatter(peak.e_peak_v, result.direction.sign * height, marker="o", s=26,
                         color=amber, facecolors="none", label=peak.reaction_class.value.replace("_", " ").title())
    _marker(axis, result.first_onset_potential_v, amber, ":", "First event")
    _marker(axis, result.onset_potential_v, green, "--", "Sustained onset")
    _marker(axis, result.censored_limit_v, gray, ":", "Censor limit")
    _caption(axis, "Reaction evidence and limits", potential_label, f"Corrected current ({unit})")
    _legend(axis)


def plot_esw_diagnostics(
    lsv_input: LSVInput, esw_result: ESWResult, save_path: str | Path, *, dpi: int = 300, style: Style = "color",
) -> Path:
    """Render an ESW result and only the auxiliary evidence actually available."""
    colors = _colors(style)
    diagnostic = esw_result.diagnostics
    raw = lsv_input.trace
    potential_label = _axis_label(raw.metadata.reference_electrode)
    _, unit = _esw_current(raw, esw_result.current_mode)
    derivatives = any(segment.normalized_first_derivative is not None for segment in diagnostic.segments)
    exponential = diagnostic.exponential is not None and diagnostic.exponential.log10_fit is not None
    grade = esw_result.score_breakdown
    count = 3 + int(derivatives) + int(exponential) + int(grade is not None)
    synthetic = _data_origin_label((raw, lsv_input.cycle2_data))
    title = f"{lsv_input.sample_id} · Apparent ESW{synthetic}"
    subtitle = (f"{esw_result.status.value} · {_rate(raw.metadata)} · "
                f"MAD multiplier {esw_result.analysis_config.noise_multiplier:g} · "
                f"sustain ≥ {esw_result.analysis_config.minimum_sustained_width_v * 1000:g} mV")
    figure, axes = _layout(count, title, subtitle)
    _esw_observation(axes[0], lsv_input, esw_result, colors, potential_label)
    _esw_boundary_panel(axes[1], esw_result, colors, potential_label, unit)
    ix = 2
    if derivatives:
        axis, right = axes[ix], axes[ix].twinx()
        ix += 1
        lines = []
        for segment in diagnostic.segments:
            if segment.normalized_first_derivative is None:
                continue
            lines += axis.plot(segment.potential_v, segment.normalized_first_derivative, color=colors[0], lw=.9, label="First")
            lines += right.plot(segment.potential_v, segment.normalized_second_derivative, color=colors[2],
                                lw=.75, ls="--", label="Second")
        if diagnostic.derivative is not None:
            _marker(axis, diagnostic.derivative.onset_v, colors[4], ":", "Derivative onset")
        _caption(axis, "Derivative support", potential_label, f"First ({unit}/V)")
        right.set_ylabel(f"Second ({unit}/V²)", fontsize=9)
        right.tick_params(labelsize=8)
        combined = {line.get_label(): line for line in (*lines, *axis.lines) if not line.get_label().startswith("_")}
        axis.legend(combined.values(), combined.keys(), frameon=False, fontsize=8)
    if exponential:
        fit = diagnostic.exponential.log10_fit
        a, b = sorted(fit.interval_v)
        axis = axes[ix]
        ix += 1
        for segment in diagnostic.segments:
            signal = segment.normalized_corrected_smooth
            if signal is not None:
                active = (signal > 0) & (segment.potential_v >= a) & (segment.potential_v <= b)
                axis.plot(segment.potential_v[active], np.log10(signal[active]), color=colors[0], label="Log response")
        x = np.linspace(a, b, 100)
        axis.plot(x, fit.slope_per_v * x + fit.intercept, color=colors[2], ls="--", label="Log-linear fit")
        _caption(axis, "Growth model", potential_label, f"log₁₀(current / {unit})")
        _legend(axis)
    if grade is not None:
        names = [part.name.replace("_", " ").capitalize() for part in grade.components]
        _bar_scores(axes[ix], names, [part.score for part in grade.components], colors[4],
                    f"{grade.grade.value} · {grade.score_kind} {esw_result.confidence_score:.2f}")
        ix += 1
    _qc(axes[ix], esw_result.qc_flags)
    return _save(figure, save_path, dpi)


def _fc_overview(axis, sample, result, colors, label) -> None:
    selected = result.diagnostics.prepared_spiked
    raw = sample.traces[0].trace if selected is None else selected.trace
    axis.plot(raw.potential_v, raw.current_ma, lw=.8, color=colors[1], label="Exported CV")
    for curve in result.diagnostics.spiked_curves:
        axis.plot(curve.potential_v, curve.current_ma, lw=1.0, color=colors[0], label="Selected add-back cycle")
    for curve in result.diagnostics.blank_curves:
        axis.plot(curve.potential_v, curve.current_ma, lw=.8, ls="--", color=colors[4], label="Blank")
    for peak in result.diagnostics.native_peaks:
        if peak.measured_current_ma is not None:
            axis.scatter(peak.potential_v, peak.measured_current_ma, s=18, color=colors[2], facecolors="none",
                         marker="^" if peak.direction.sign > 0 else "v", label="Native candidate peaks")
    _marker(axis, result.e_half_v, colors[4], "--", "Published midpoint")
    if result.e_half_v is None:
        _marker(axis, result.e_mid_candidate_v, colors[2], ":", "Candidate midpoint")
    _caption(axis, "Recorded CV and candidate peaks", label, "Current (mA)")
    _legend(axis)


def _fc_peak_fits(axis, result, colors, label) -> None:
    diagnostics = result.diagnostics
    pairs = result.top_candidates
    curves = {curve.curve_id: curve for curve in diagnostics.spiked_curves}
    curves.update({item.curve.curve_id: item.curve for item in diagnostics.differential_curves})
    for item in diagnostics.differential_curves:
        axis.plot(item.curve.potential_v, item.curve.current_ma, lw=.9, color=colors[1], label="Blank difference")
    if pairs:
        for index, peak in enumerate((pairs[0].anodic, pairs[0].cathodic)):
            curve = curves.get(peak.curve_id)
            if curve is None:
                continue
            side = peak.direction.value.capitalize()
            color = colors[index * 2]
            axis.plot(curve.potential_v, curve.current_ma, lw=.8, color=color, label=f"{side} fit source")
            baseline = peak.baseline.selected
            if baseline is not None:
                y = evaluate_baseline(baseline, curve)
                interval = (*baseline.potential_interval_v, peak.potential_v)
                low, high = min(interval), max(interval)
                mask = (curve.potential_v >= low) & (curve.potential_v <= high)
                axis.plot(curve.potential_v[mask], y[mask], color=color, ls="--", lw=.9,
                          label=f"{side} {baseline.method} baseline")
            fit = peak.peak_fit
            if fit is not None and fit.potential_v is not None:
                _marker(axis, fit.potential_v, color, ":", f"{side} refined peak")
                if baseline is not None and fit.interval_v is not None:
                    x = np.linspace(*fit.interval_v, 70)
                    signed = curve.direction.sign
                    bg = np.interp(signed * x, signed * curve.potential_v, y)
                    model = fit.signal_value + .5 * fit.curvature_per_v2 * (x - fit.potential_v)**2 + bg
                    axis.plot(x, model, lw=2, color=colors[4], label="Continuous quadratic fit")
    _caption(axis, "Aligned difference and peak fits", label, "Current (mA)")
    _legend(axis)


def _fc_doses(axis, summary, colors, label) -> None:
    for i, spectrum in enumerate(summary.concentration_profiles):
        axis.plot(spectrum.potential_v, spectrum.slope_ma_per_mm, color=colors[i * 2],
                  ls="-" if i == 0 else "--", label=f"{spectrum.direction.value.capitalize()} response")
    _caption(axis, "Pointwise concentration response", label, "Slope (mA per mmol/L)")
    _legend(axis)


def _fc_concentration_peaks(axis, evidence, colors) -> None:
    for i, branch in enumerate((evidence.anodic, evidence.cathodic)):
        if branch is None:
            continue
        measured = [point for point in branch.points if point.peak_current_ma is not None]
        amounts = np.asarray([point.concentration_mm for point in measured])
        current = [point.peak_current_ma for point in measured]
        direction = branch.direction.value.capitalize()
        axis.scatter(amounts, current, s=23, color=colors[i * 2], label=f"{direction} peak")
        if branch.peak_fit is not None and amounts.size:
            x = np.linspace(amounts.min(), amounts.max(), 60)
            axis.plot(x, branch.peak_fit.intercept + branch.peak_fit.slope * x, color=colors[i * 2],
                      ls="-" if i == 0 else "--", label=f"{direction} peak fit")
    _caption(axis, "Peak current vs dose", "Fc concentration (mmol/L)", "Peak current (mA)")
    _legend(axis)


def _fc_rates(axis, scan, colors) -> None:
    rates = np.asarray([point.scan_rate_v_s for point in scan.points])
    for i, (branch, values) in enumerate(((scan.anodic, [point.anodic_current_ma for point in scan.points]),
                                        (scan.cathodic, [-point.cathodic_current_ma for point in scan.points]))):
        name = ("Anodic", "Cathodic magnitude")[i]
        color = colors[i * 2]
        axis.scatter(rates * 1000, values, color=color, s=23, label=name)
        if branch is None:
            continue
        x = np.linspace(rates.min(), rates.max(), 80)
        for fit, basis, line, model in ((branch.diffusion, np.sqrt(x), "-", "diffusion"),
                                        (branch.surface, x, "--", "surface")):
            if fit is not None:
                axis.plot(x * 1000, fit.intercept + fit.slope * basis, color=color, ls=line, lw=.9, label=f"{name} {model}")
    _caption(axis, "Scan-rate model comparison", "Scan rate (mV/s)", "Peak magnitude (mA)")
    _legend(axis)


def _fc_experiment_curves(axis, records, colors, label) -> None:
    styles = ("-", "--", ":", "-.")
    for i, (cv, legend) in enumerate(records):
        axis.plot(cv.trace.potential_v, cv.trace.current_ma, color=colors[i % len(colors)], lw=.9,
                  ls=styles[(i // len(colors)) % len(styles)], label=legend)
    _caption(axis, "Supporting CV traces", label, "Exported current (mA)")
    _legend(axis)


def plot_fc_diagnostics(
    cv_input: CVInput, fc_result: FcResult, save_path: str | Path, *, dpi: int = 300, style: Style = "color",
) -> Path:
    """Render candidate, fit and independent-evidence panels for an Fc result."""
    colors = _colors(style)
    diagnostic = fc_result.diagnostics
    raw = cv_input.traces[0].trace if diagnostic.prepared_spiked is None else diagnostic.prepared_spiked.trace
    label = _axis_label(diagnostic.reference_electrode)
    summary = diagnostic.cross_experiment
    doses = fc_result.concentration_fit_results
    scan = fc_result.scan_rate_fit_results
    supporting = [item.trace for item in (*cv_input.traces, *cv_input.concentration_series)]
    if cv_input.blank_cv is not None:
        supporting.append(cv_input.blank_cv.trace)
    if cv_input.swv_data is not None:
        supporting.append(cv_input.swv_data.net_current_trace)
    synthetic = _data_origin_label(supporting)
    cycle = None if diagnostic.spiked_selection is None else diagnostic.spiked_selection.cycle_index
    header = f"{cv_input.sample_id} · Fc/Fc⁺{synthetic}"
    subtitle = (f"{fc_result.status.value} · {_rate(raw.metadata)} · "
                f"Level {fc_result.evidence_level} · cycle {cycle if cycle is not None else 'unresolved'} · "
                f"identity gate {fc_result.analysis_config.identity_pass_score:.2f}")
    panels = [lambda axis: _fc_overview(axis, cv_input, fc_result, colors, label)]
    if diagnostic.differential_curves or fc_result.top_candidates:
        panels.append(lambda axis: _fc_peak_fits(axis, fc_result, colors, label))
    if summary is not None and summary.concentration_profiles:
        panels.append(lambda axis: _fc_doses(axis, summary, colors, label))
    if doses is not None and any(branch is not None and branch.points for branch in (doses.anodic, doses.cathodic)):
        panels.append(lambda axis: _fc_concentration_peaks(axis, doses, colors))
    if scan is not None and scan.points:
        panels.append(lambda axis: _fc_rates(axis, scan, colors))
    active = [*cv_input.traces, *cv_input.concentration_series]
    records = []
    for cv in {trace.trace_id: trace for trace in active}.values():
        parts = []
        if cv.fc_concentration_mm is not None:
            parts.append(f"{cv.fc_concentration_mm:g} mmol/L")
        if cv.trace.metadata.scan_rate_v_s is not None:
            parts.append(_rate(cv.trace.metadata))
        records.append((cv, " · ".join(parts) if parts else cv.trace_id))
    if len(records) > 1 and (summary is not None and summary.concentration_profiles or scan is not None and scan.points):
        panels.append(lambda axis: _fc_experiment_curves(axis, records, colors, label))
    if fc_result.top_candidates:
        def scores(axis):
            names, values = [], []
            for i, pair in enumerate(fc_result.top_candidates, start=1):
                for name, value in (("Identity", pair.identity_score), ("Reference quality", pair.reference_quality_score)):
                    if value is not None:
                        names.append(f"{i} · {name}")
                        values.append(value)
            _bar_scores(axis, names, values, colors[4], "Candidate scores")
        panels.append(scores)
    panels.append(lambda axis: _qc(axis, fc_result.qc_flags))
    figure, axes = _layout(len(panels), header, subtitle)
    for panel, axis in zip(panels, axes):
        panel(axis)
    return _save(figure, save_path, dpi)
