"""Unit tests for extract/pose.py (T3, T4)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.unit.random_transforms import RANDOM_SEED, random_pose, random_rotation
from viking_splatad.extract.pose import (
    TfEdge,
    Trajectory,
    check_world_z_up,
    compose_tf_chain,
    interpolate_pose_se3,
    mean_up_vector_from_orientations,
)

VELOCITY = np.array([1.0, -2.0, 0.5])  # m/s, arbitrary non-axis-aligned
YAW_RATE = 0.3  # rad/s, small enough that adjacent samples are < pi apart


def analytic_pose(time_seconds: float) -> np.ndarray:
    """Ground-truth 4x4 pose of constant-velocity, constant-yaw-rate motion."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", YAW_RATE * time_seconds).as_matrix()
    pose[:3, 3] = VELOCITY * time_seconds
    return pose


def build_trajectory() -> Trajectory:
    """Trajectory sampled at 0..4 s every 1 s from the analytic motion."""
    timestamps = np.arange(5, dtype=np.float64)
    positions = np.stack([VELOCITY * time_value for time_value in timestamps])
    quaternions = Rotation.from_rotvec(np.outer(YAW_RATE * timestamps, [0.0, 0.0, 1.0])).as_quat()
    return Trajectory(timestamps, positions, quaternions)


@pytest.mark.covers("T3")
def test_interpolation_matches_analytic_pose():
    """Mid-interval query equals the analytic pose (slerp is exact for constant yaw rate)."""
    trajectory = build_trajectory()
    query_times = np.array([0.0, 0.25, 2.5, 3.9])
    poses = interpolate_pose_se3(trajectory, query_times)
    for query_index, query_time in enumerate(query_times):
        np.testing.assert_allclose(poses[query_index], analytic_pose(query_time), atol=1e-9)
        rotation = poses[query_index][:3, :3]
        np.testing.assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(rotation) == pytest.approx(1.0)


@pytest.mark.covers("T4")
def test_tf_chain_composes_to_expected_matrix():
    """world->base (translate + yaw 90deg) then base->cam (translate), plus an inverted edge."""
    yaw_quaternion = Rotation.from_euler("z", np.pi / 2).as_quat()
    identity_quaternion = np.array([0.0, 0.0, 0.0, 1.0])
    world_base = TfEdge(np.array([10.0, 0.0, 0.0]), yaw_quaternion)
    base_cam = TfEdge(np.array([1.0, 0.0, 0.0]), identity_quaternion)
    composed = compose_tf_chain([world_base, base_cam])
    # Origin of cam in world: base position + R_yaw90 @ [1,0,0] = [10,0,0] + [0,1,0].
    np.testing.assert_allclose(composed[:3, 3], [10.0, 1.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(composed[:3, :3], Rotation.from_euler("z", np.pi / 2).as_matrix(), atol=1e-12)
    # An edge followed by its own inverse cancels to identity.
    inverse_edge = TfEdge(world_base.translation, world_base.quaternion_xyzw, invert=True)
    np.testing.assert_allclose(compose_tf_chain([world_base, inverse_edge]), np.eye(4), atol=1e-12)


@pytest.mark.covers("T4")
def test_tilted_world_is_flagged_and_level_world_passes():
    """Orientations rolled 20deg about x give tilt 20deg; tolerance 5deg raises, 30deg passes."""
    tilt_radians = np.deg2rad(20.0)
    quaternions = np.tile(Rotation.from_euler("x", tilt_radians).as_quat(), (4, 1))
    mean_up = mean_up_vector_from_orientations(quaternions)
    # First principles: roll about x maps body z to (0, -sin(a), cos(a)); angle to world z is a.
    np.testing.assert_allclose(mean_up, [0.0, -np.sin(tilt_radians), np.cos(tilt_radians)], atol=1e-12)
    assert check_world_z_up(mean_up, tolerance_radians=np.deg2rad(30.0)) == pytest.approx(tilt_radians)
    with pytest.raises(ValueError):
        check_world_z_up(mean_up, tolerance_radians=np.deg2rad(5.0))
    level = mean_up_vector_from_orientations(np.tile([0.0, 0.0, 0.0, 1.0], (3, 1)))
    assert check_world_z_up(level, tolerance_radians=1e-6) == pytest.approx(0.0)


@pytest.mark.covers("T3")
def test_interpolation_nonuniform_spacing_piecewise_path_and_knots():
    """Unequal knot gaps and per-segment rates: expected from np.interp on angle and position."""
    rng = np.random.default_rng(RANDOM_SEED + 4)
    spin_axis = rng.normal(size=3)
    spin_axis /= np.linalg.norm(spin_axis)
    start_rotation = random_rotation(rng)
    knot_times = np.array([0.0, 0.5, 2.0, 2.2, 5.0])  # gaps 0.5, 1.5, 0.2, 2.8
    # Piecewise path: angle and position change at different rates on each segment
    # (accelerating then reversing), so index-based or global-linear interpolation is wrong.
    knot_angles = np.array([0.0, 0.1, 0.9, 0.5, 1.2])
    knot_positions = rng.uniform(-3, 3, size=(5, 3))
    quaternions = np.stack([
        (start_rotation * Rotation.from_rotvec(spin_axis * angle)).as_quat() for angle in knot_angles
    ])
    trajectory = Trajectory(knot_times, knot_positions, quaternions)
    query_times = np.array([0.0, 0.2, 0.5, 1.0, 1.9, 2.0, 2.1, 2.2, 3.5, 4.99, 5.0])
    poses = interpolate_pose_se3(trajectory, query_times)
    for pose_index, query_time in enumerate(query_times):
        # np.interp is the independent piecewise-linear reference for angle and position.
        angle = np.interp(query_time, knot_times, knot_angles)
        position = np.array([np.interp(query_time, knot_times, knot_positions[:, axis]) for axis in range(3)])
        expected_rotation = (start_rotation * Rotation.from_rotvec(spin_axis * angle)).as_matrix()
        np.testing.assert_allclose(poses[pose_index, :3, :3], expected_rotation, atol=1e-9)
        np.testing.assert_allclose(poses[pose_index, :3, 3], position, atol=1e-9)
    # Exact-knot queries reproduce the keyframes bit-for-bit within rounding.
    knot_poses = interpolate_pose_se3(trajectory, knot_times)
    np.testing.assert_allclose(knot_poses[:, :3, 3], knot_positions, atol=1e-12)
    np.testing.assert_allclose(
        knot_poses[:, :3, :3], Rotation.from_quat(quaternions).as_matrix(), atol=1e-9
    )


@pytest.mark.covers("T3")
def test_interpolation_range_boundaries_and_clamping():
    """First and last knot are in range; just outside raises; extrapolation clamps to the end poses."""
    rng = np.random.default_rng(RANDOM_SEED + 5)
    knot_times = np.array([1.0, 1.5, 4.0])
    knot_positions = rng.uniform(-3, 3, size=(3, 3))
    quaternions = Rotation.from_rotvec(rng.normal(size=(3, 3)) * 0.3).as_quat()
    trajectory = Trajectory(knot_times, knot_positions, quaternions)
    interpolate_pose_se3(trajectory, np.array([knot_times[0], knot_times[-1]]))  # must not raise
    for outside in (np.nextafter(knot_times[0], -np.inf), np.nextafter(knot_times[-1], np.inf)):
        with pytest.raises(ValueError):
            interpolate_pose_se3(trajectory, np.array([outside]))
    clamped = interpolate_pose_se3(trajectory, np.array([-100.0, 100.0]), allow_extrapolation=True)
    np.testing.assert_allclose(clamped[0, :3, 3], knot_positions[0], atol=1e-12)
    np.testing.assert_allclose(clamped[1, :3, 3], knot_positions[-1], atol=1e-12)
    np.testing.assert_allclose(clamped[0, :3, :3], Rotation.from_quat(quaternions[0]).as_matrix(), atol=1e-9)
    np.testing.assert_allclose(clamped[1, :3, :3], Rotation.from_quat(quaternions[-1]).as_matrix(), atol=1e-9)


@pytest.mark.covers("T4")
def test_tf_chain_with_inverted_edge_differs_from_forward_edge_random_rotations():
    """[A, inv(B)] with A != B and rotated edges equals A @ inv(B); inv via general np.linalg.inv."""
    rng = np.random.default_rng(RANDOM_SEED + 6)
    rotation_a, translation_a, matrix_a = random_pose(rng)
    rotation_b, translation_b, matrix_b = random_pose(rng)
    rotation_c, translation_c, matrix_c = random_pose(rng)
    edge_a = TfEdge(translation_a, Rotation.from_matrix(rotation_a).as_quat())
    edge_b_inverted = TfEdge(translation_b, Rotation.from_matrix(rotation_b).as_quat(), invert=True)
    edge_c = TfEdge(translation_c, Rotation.from_matrix(rotation_c).as_quat())
    np.testing.assert_allclose(compose_tf_chain([edge_a, edge_b_inverted]), matrix_a @ np.linalg.inv(matrix_b), atol=1e-9)
    # Three edges with an inverted middle edge: pins left-to-right (root first) order.
    np.testing.assert_allclose(
        compose_tf_chain([edge_a, edge_b_inverted, edge_c]),
        matrix_a @ np.linalg.inv(matrix_b) @ matrix_c,
        atol=1e-9,
    )
    # Reordering gives a different matrix, so the assertion above can tell the order.
    assert not np.allclose(matrix_a @ np.linalg.inv(matrix_b), np.linalg.inv(matrix_b) @ matrix_a, atol=1e-3)
    # Empty chain is identity.
    np.testing.assert_allclose(compose_tf_chain([]), np.eye(4), atol=0)


@pytest.mark.covers("T4")
def test_mean_up_vector_over_distinct_orientations_is_normalised_mean():
    """Rolls about x and pitches about y give known up vectors; the mean is renormalised."""
    roll_angles = np.deg2rad([10.0, -30.0])
    pitch_angles = np.deg2rad([40.0, 5.0])
    quaternions = np.concatenate([
        Rotation.from_euler("x", roll_angles).as_quat(),
        Rotation.from_euler("y", pitch_angles).as_quat(),
    ])
    # First principles: roll a about x maps z to (0, -sin a, cos a); pitch b about y to (sin b, 0, cos b).
    up_vectors = np.concatenate([
        np.stack([np.zeros(2), -np.sin(roll_angles), np.cos(roll_angles)], axis=1),
        np.stack([np.sin(pitch_angles), np.zeros(2), np.cos(pitch_angles)], axis=1),
    ])
    raw_mean = up_vectors.mean(axis=0)
    mean_up = mean_up_vector_from_orientations(quaternions)
    np.testing.assert_allclose(mean_up, raw_mean / np.linalg.norm(raw_mean), atol=1e-12)
    assert np.linalg.norm(mean_up) == pytest.approx(1.0)
    # Non-default body axis: body +x under yaw a about z is (cos a, sin a, 0).
    yaw_angles = np.deg2rad([0.0, 90.0])
    mean_x = mean_up_vector_from_orientations(
        Rotation.from_euler("z", yaw_angles).as_quat(), body_up_axis=(1.0, 0.0, 0.0)
    )
    np.testing.assert_allclose(mean_x, np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0), atol=1e-12)


@pytest.mark.covers("T4")
def test_check_world_z_up_normalises_input_and_tolerance_boundary():
    """Scaled input has the same tilt; tolerance just below the tilt raises, just above passes."""
    tilt = np.deg2rad(12.0)
    direction = np.array([np.sin(tilt) * np.cos(0.4), np.sin(tilt) * np.sin(0.4), np.cos(tilt)])
    # A non-unit vector (norm 5) must give the same tilt as the unit one.
    assert check_world_z_up(5.0 * direction, tolerance_radians=tilt + 1e-6) == pytest.approx(tilt, abs=1e-12)
    with pytest.raises(ValueError):
        check_world_z_up(5.0 * direction, tolerance_radians=tilt - 1e-6)
    # An upside-down vector is a tilt of pi, not 0 (no abs() on the dot product).
    with pytest.raises(ValueError):
        check_world_z_up(np.array([0.0, 0.0, -2.0]), tolerance_radians=3.0)
    assert check_world_z_up(np.array([0.0, 0.0, 3.0]), tolerance_radians=1e-9) == pytest.approx(0.0)
