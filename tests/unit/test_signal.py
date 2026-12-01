import numpy as np
import pytest

from electrochem.core import SignalConfig, detect_peaks, fit_robust_line, mad_sigma, refine_peak, smooth_and_differentiate


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("regular", [False, True])
def test_first_and_second_derivatives_use_actual_potential(regular, descending):
    axis = np.linspace(-0.05, 0.05, 101)
    if not regular:
        axis = axis + 0.0003 * np.sin(np.arange(axis.size))
    if descending:
        axis = axis[::-1]
    signal = 2 * axis**3 - 3 * axis**2 + 5 * axis + 1
    result = smooth_and_differentiate(axis, signal)
    assert result.method == ("savitzky_golay" if regular else "local_polynomial")
    assert result.effective_window_v == pytest.approx(0.020, abs=1e-12)
    assert not result.qc_flags
    np.testing.assert_allclose(result.smooth, signal, atol=1e-11)
    np.testing.assert_allclose(result.first_derivative, 6 * axis**2 - 6 * axis + 5, atol=1e-9)
    np.testing.assert_allclose(result.second_derivative, 12 * axis - 6, atol=1e-7)


def test_filter_sparse_support_is_explicit():
    result = smooth_and_differentiate([0, 0.05, 0.10], [0, 1, 0])
    assert np.isnan(result.first_derivative).all()
    assert result.qc_flags[0].code == "FILTER_INSUFFICIENT_SUPPORT"
    with pytest.raises(ValueError, match="strictly monotonic"):
        smooth_and_differentiate([0, 0.05, 0.05], [0, 1, 0])


def test_robust_line_and_mad_resist_outlier():
    axis = np.linspace(3.0, 3.2, 101)
    y = 0.2 * axis - 0.5
    y[75] += 5.0
    result = fit_robust_line(axis, y)
    assert result.slope == pytest.approx(0.2, abs=1e-8)
    assert result.intercept == pytest.approx(-0.5, abs=1e-7)
    assert result.noise_sigma < 1e-7
    assert mad_sigma([1, 2, 3, np.nan]) == pytest.approx(1.4826)
    assert mad_sigma([np.nan]) is None


@pytest.mark.parametrize("sign", [1, -1])
def test_peak_widths_in_volts_and_subsample_peak_on_either_branch(sign):
    axis = np.linspace(-0.035, 0.035, 71)
    axis += 0.00015 * np.sin(np.arange(axis.size))
    if sign < 0:
        axis = axis[::-1]
    true_peak = 0.00241
    sigma = 0.008
    signal = sign * np.exp(-0.5 * ((axis - true_peak) / sigma) ** 2)
    candidate, = detect_peaks(axis, signal, sign=sign, minimum_prominence=0.5, minimum_width_v=0.01)
    assert candidate.width_v == pytest.approx(2.355 * sigma, abs=1e-4)
    refined = refine_peak(axis, signal, candidate.sample_index, sign=sign)
    assert refined.potential_v == pytest.approx(true_peak, abs=0.0001)
    assert abs(refined.potential_v - true_peak) < abs(refined.discrete_potential_v - true_peak)
    assert np.sign(refined.curvature_per_v2) == -sign
    assert refined.numerical_standard_error_v >= 0


def test_peak_sparse_top_exposes_only_discrete_candidate():
    axis = np.linspace(-0.02, 0.02, 5)
    fit = refine_peak(axis, [0, 0.1, 1, 0.1, 0], 2, SignalConfig())
    assert fit.potential_v is None
    assert fit.discrete_potential_v == 0
    assert fit.qc_flags[0].code == "PEAK_REFINEMENT_FAILED"
