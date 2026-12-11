"""Synthetic known-answer tests for the radar-supported LiDAR loss."""

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from viking_splatad.splatad.radar_lidar_loss import compute_radar_lidar_loss, radar_support_gate
from viking_splatad.splatad.radar_support_index import RadarSupportIndex


@pytest.mark.parametrize("chunk_size", [1, 3])
def test_radar_lidar_loss_matches_supported_static_gaussians(chunk_size):
    """The loss includes only static Gaussians inside the seed ellipsoid."""
    gaussian_means = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0]])
    opacity_logits = torch.tensor([0.0, 1.0, -2.0])
    static_gaussian_mask = torch.tensor([True, False, True])
    radar_seed_means = torch.tensor([[0.0, 0.0, 0.0]])
    radar_seed_covariances = torch.eye(3).unsqueeze(0)

    result = compute_radar_lidar_loss(
        gaussian_means,
        opacity_logits,
        static_gaussian_mask,
        radar_seed_means,
        radar_seed_covariances,
        loss_weight=2.0,
        gate_quantile=0.95,
        chunk_size=chunk_size,
    )
    expected_loss = 2.0 * (-torch.log(torch.sigmoid(opacity_logits[0])))

    assert torch.allclose(result.loss, expected_loss)
    assert result.supported_gaussian_count == 1
    assert result.supported_seed_fraction == 1.0
    assert not result.empty_support


def test_radar_lidar_loss_excludes_point_outside_ellipsoid():
    """A Gaussian outside the configured Mahalanobis gate is excluded."""
    result = compute_radar_lidar_loss(
        torch.tensor([[2.0, 0.0, 0.0]]),
        torch.tensor([0.0]),
        torch.tensor([True]),
        torch.zeros((1, 3)),
        torch.eye(3).unsqueeze(0),
        loss_weight=1.0,
        gate_quantile=0.5,
        chunk_size=1,
    )

    assert result.loss.item() == 0.0
    assert result.supported_gaussian_count == 0
    assert result.supported_seed_fraction == 0.0
    assert result.empty_support


def test_zero_weight_preserves_zero_radar_term():
    """A disabled radar term returns a differentiable zero on the input device."""
    opacity_logits = torch.tensor([0.25], requires_grad=True)
    result = compute_radar_lidar_loss(
        torch.zeros((1, 3)),
        opacity_logits,
        torch.tensor([True]),
        torch.zeros((1, 3)),
        torch.eye(3).unsqueeze(0),
        loss_weight=0.0,
        gate_quantile=0.95,
        chunk_size=1,
    )

    result.loss.backward()
    assert result.loss.item() == 0.0
    assert opacity_logits.grad is not None
    assert opacity_logits.grad.item() == 0.0


def test_spatial_index_matches_dense_masks_and_analytic_loss():
    """Conservative radius buckets eliminate pairs without capping neighbors or changing support."""
    random = np.random.default_rng(7)  # Fixed synthetic geometry, unrelated to trainer initialization.
    means = torch.tensor(random.normal(size=(31, 3)), dtype=torch.float64)
    anchors = torch.tensor(random.normal(size=(19, 3)), dtype=torch.float64)
    anchors[1] = anchors[0]
    scales = torch.tensor(random.uniform(0.05, 1., size=(19, 3)), dtype=torch.float64)
    covariances = torch.diag_embed(scales.square())
    for chunk_size in (2, 7):
        index = RadarSupportIndex(anchors, covariances, 0.95, chunk_size)
        expected = radar_support_gate(means, anchors, covariances, 0.95, chunk_size)
        actual = radar_support_gate(means, anchors, covariances, 0.95, chunk_size, support_index=index)
        assert torch.equal(actual[0], expected[0]) and torch.equal(actual[1], expected[1])
        logits = torch.zeros(len(means), dtype=torch.float64, requires_grad=True)
        result = compute_radar_lidar_loss(means, logits, torch.ones(len(means), dtype=torch.bool),
                                         anchors, covariances, 1., 0.95, chunk_size, support_index=index)
        assert result.loss.item() == pytest.approx(np.log(2))
        assert result.supported_gaussian_count == int(expected[0].sum())
        assert index.last_candidate_pairs <= len(means) * len(anchors)
        with pytest.raises(ValueError, match="immutable"):
            radar_support_gate(means, anchors.clone(), covariances, 0.95, chunk_size, support_index=index)


def test_spatial_index_requeries_current_gaussian_positions():
    """Moving a Gaussian changes support immediately; only target indexes are cached."""
    anchors, covariance = torch.zeros((1, 3)), torch.eye(3)[None]
    means = torch.zeros((1, 3))
    index = RadarSupportIndex(anchors, covariance, 0.95, 1)
    assert radar_support_gate(means, anchors, covariance, 0.95, 1, support_index=index)[0].item()
    means[0, 0] = 100.
    assert not radar_support_gate(means, anchors, covariance, 0.95, 1, support_index=index)[0].item()


def test_transparent_supported_gaussian_has_finite_loss_and_opacity_gradient():
    """Extreme transparency must retain the analytic gradient sigma(o) minus one."""
    # Twice log(float32 tiny) makes sigmoid underflow, although the log-loss is finite.
    transparent_logit = math.log(torch.finfo(torch.float32).tiny) * 2
    opacity_logits = torch.tensor([transparent_logit], requires_grad=True)
    result = compute_radar_lidar_loss(
        gaussian_means=torch.zeros((1, 3)),
        opacity_logits=opacity_logits,
        static_gaussian_mask=torch.tensor([True]),
        radar_seed_means=torch.zeros((1, 3)),
        radar_seed_covariances=torch.eye(3).unsqueeze(0),
        loss_weight=1.0,
        gate_quantile=0.5,
        chunk_size=1,
    )
    result.loss.backward()

    # For negative o, -log(sigmoid(o)) = -o + log1p(exp(o)); compute in Python doubles.
    expected_loss = -transparent_logit + math.log1p(math.exp(transparent_logit))
    expected_gradient = math.exp(transparent_logit) / (1 + math.exp(transparent_logit)) - 1
    assert result.loss.item() == pytest.approx(expected_loss)
    assert opacity_logits.grad.item() == pytest.approx(expected_gradient)
    assert result.supported_gaussian_count == 1
