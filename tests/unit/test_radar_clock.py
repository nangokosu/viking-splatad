"""Radar clock calibration: Doppler ego velocity, affine fit, search domain, safe-fit mask and velocity noise."""

from types import SimpleNamespace

import numpy as np
import pytest

from viking_splatad.radar_init.clock import (
    clock_search_domain, doppler_ego_velocity, fit_affine_clock, regularize_velocity_noise, safe_clock_fit_mask,
)


@pytest.mark.covers("T73")
def test_doppler_velocity_recovers_known_vector_from_axis_rays():
    """Signed stationary Doppler on six axis rays uniquely identifies ego translation."""
    directions = np.concatenate([np.eye(3), -np.eye(3)])
    expected = np.array([1., 2., 3.])
    velocity, radial_sigma, velocity_sigma = doppler_ego_velocity(directions * 10, -directions @ expected)
    np.testing.assert_allclose(velocity, expected)
    assert radial_sigma > 0 and velocity_sigma > 0


@pytest.mark.covers("T75")
def test_clock_fit_mask_rejects_any_candidate_that_can_cross_a_holdout():
    """Even nominally training measurements are excluded if timing uncertainty can reach test."""
    frames = [SimpleNamespace(time_s=float(position), split="test" if position == 2 else "train")
              for position in range(5)]
    kept = safe_clock_fit_mask(np.array([1., 1.45, 2., 3.]), frames, 0.1, 0.01, 2.)
    np.testing.assert_array_equal(kept, [True, False, False, True])


@pytest.mark.covers("T74")
def test_affine_clock_recovers_injected_offset_and_drift():
    """Linear acceleration yields an exact two-parameter timing solution across the stretch."""
    reference_times = np.linspace(0., 10., 101)
    reference_velocity = np.column_stack([reference_times, 2 * reference_times, -reference_times])
    radar_times = np.linspace(0.5, 9.5, 31)
    offset, drift, centre = 0.02, 0.001, 5.
    corrected = radar_times + offset + drift * (radar_times - centre)
    observed = np.column_stack([corrected, 2 * corrected, -corrected])
    report = fit_affine_clock(radar_times, observed, np.full(len(radar_times), 0.05), reference_times,
                               reference_velocity, 0.1, 0.01, centre, 0.95)
    tolerance = np.sqrt(np.finfo(float).eps)
    assert report["offset_seconds"] == pytest.approx(offset, abs=tolerance)
    assert report["drift_rate"] == pytest.approx(drift, abs=tolerance)
    with pytest.raises(ValueError, match="unidentifiable"):
        fit_affine_clock(radar_times, np.ones_like(observed), np.ones(len(radar_times)), reference_times,
                           np.ones_like(reference_velocity), 0.1, 0.01, centre, 0.95)


@pytest.mark.covers("T77")
def test_clock_domain_comes_from_available_training_corridors():
    """Two known corridors give an analytic median correction budget and retain train-only samples."""
    frames = [SimpleNamespace(time_s=float(position), split="test" if position == 2 else "train")
              for position in range(5)]
    times = np.array([0.75, 1., 1.25, 2.75, 3., 3.25])
    centre, offset_limit, drift_limit = clock_search_domain(times, frames, 0.5)
    numerical_guard = 1 - np.sqrt(np.finfo(float).eps)
    assert centre == 2.
    # Median budget: 2*0.5/(1+1/2) = 2/3; half goes to offset.
    assert offset_limit == pytest.approx((1 / 3) * numerical_guard)
    assert drift_limit == pytest.approx(offset_limit / 2)
    safe = safe_clock_fit_mask(times, frames, offset_limit, drift_limit, centre)
    np.testing.assert_array_equal(safe, [True, True, False, False, True, True])


@pytest.mark.covers("T76")
def test_measured_doppler_cells_bound_velocity_noise_without_guessing_a_floor():
    """A noiseless quantized scan keeps its geometric factor but gains the measured cell variance."""
    numerical_floor = np.finfo(float).eps
    cell_width = 0.12  # Synthetic observed full bin width, not a deployment constant.
    radial = np.array([numerical_floor, 0.01])
    geometry_factors = np.array([2., 3.])
    sigma, velocities = regularize_velocity_noise(radial, radial * geometry_factors,
                                                  np.array([cell_width, cell_width]))
    expected = cell_width / np.sqrt(12)
    assert sigma == pytest.approx(expected)
    np.testing.assert_allclose(velocities, geometry_factors * expected)
    with pytest.raises(ValueError, match="Doppler spread"):
        regularize_velocity_noise(radial, radial * geometry_factors, np.array([]))
