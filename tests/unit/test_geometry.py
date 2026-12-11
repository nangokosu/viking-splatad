"""Unit tests for extract/geometry.py (T9a, T9b, T18, T20)."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.unit.random_transforms import ALGEBRA_TOLERANCE, RANDOM_SEED, random_pose, random_rotation
from viking_splatad.extract.geometry import (
    apply_opencv_to_nerfstudio,
    assign_sensor_indices,
    camera_to_world_opencv,
    lidar_to_world_at_reference_time,
)
from viking_splatad.extract.pose import Trajectory


def make_pose(yaw_radians: float, translation) -> np.ndarray:
    """4x4 pose with yaw about z and given translation."""
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("z", yaw_radians).as_matrix()
    pose[:3, 3] = translation
    return pose


@pytest.mark.covers("T9b")
def test_nerfstudio_flip_is_involution_and_flips_optical_axis():
    """Applying twice is identity; OpenCV +z axis point lands on -z of the new camera frame."""
    c2w_opencv = make_pose(0.7, [1.0, 2.0, 3.0])
    flipped = apply_opencv_to_nerfstudio(c2w_opencv)
    np.testing.assert_allclose(flipped[:3, 3], c2w_opencv[:3, 3])
    np.testing.assert_allclose(apply_opencv_to_nerfstudio(flipped), c2w_opencv, atol=1e-12)
    # World point 1 m along the OpenCV optical axis (camera +z).
    point_world = c2w_opencv @ np.array([0.0, 0.0, 1.0, 1.0])
    # Express in the nerfstudio camera frame through the inverse of the new c2w.
    point_nerfstudio_camera = np.linalg.inv(flipped) @ point_world
    np.testing.assert_allclose(point_nerfstudio_camera[:3], [0.0, 0.0, -1.0], atol=1e-12)
    # 3x4 input stays 3x4.
    assert apply_opencv_to_nerfstudio(c2w_opencv[:3, :]).shape == (3, 4)


@pytest.mark.covers("T18")
def test_lidar_reference_time_start_mid_end_give_distinct_analytic_poses():
    """Linear motion along x at 2 m/s; sweep starts at 10 s, lasts 0.1 s."""
    timestamps = np.array([0.0, 20.0])
    speed = 2.0
    positions = np.array([[0.0, 0.0, 0.0], [speed * 20.0, 0.0, 0.0]])
    quaternions = np.tile([0.0, 0.0, 0.0, 1.0], (2, 1))
    trajectory = Trajectory(timestamps, positions, quaternions)
    lidar_extrinsic = make_pose(0.0, [0.0, 0.0, 1.5])
    sweep_start, sweep_duration = 10.0, 0.1
    expected_times = {"start": 10.0, "mid": 10.05, "end": 10.1}
    for mode, expected_time in expected_times.items():
        pose, reference_time = lidar_to_world_at_reference_time(
            trajectory, lidar_extrinsic, sweep_start, sweep_duration, mode
        )
        assert reference_time == pytest.approx(expected_time)
        np.testing.assert_allclose(pose[:3, 3], [speed * expected_time, 0.0, 1.5], atol=1e-9)
    with pytest.raises(ValueError):
        lidar_to_world_at_reference_time(trajectory, lidar_extrinsic, sweep_start, sweep_duration, "bogus")


@pytest.mark.covers("T9a")
def test_camera_to_world_with_random_rotations_on_both_transforms():
    """c2w rotation = R_base R_ext and translation = R_base t_ext + t_base (order matters)."""
    rng = np.random.default_rng(RANDOM_SEED + 1)
    base_rotation, base_translation, base_pose = random_pose(rng)
    extrinsic_rotation, extrinsic_translation, extrinsic = random_pose(rng)
    c2w_float32, c2w_float64 = camera_to_world_opencv(base_pose, extrinsic)
    assert c2w_float32.shape == (3, 4) and c2w_float32.dtype == np.float32
    assert c2w_float64.shape == (4, 4) and c2w_float64.dtype == np.float64
    np.testing.assert_allclose(c2w_float64[:3, :3], base_rotation @ extrinsic_rotation, atol=ALGEBRA_TOLERANCE)
    np.testing.assert_allclose(
        c2w_float64[:3, 3], base_rotation @ extrinsic_translation + base_translation, atol=ALGEBRA_TOLERANCE
    )
    np.testing.assert_allclose(c2w_float64[3], [0, 0, 0, 1], atol=0)
    # The float32 3x4 block is the float64 matrix cast down.
    np.testing.assert_allclose(c2w_float32, c2w_float64[:3, :], atol=1e-5)
    # The swapped product would give a different matrix: the fixture must be able to tell.
    assert not np.allclose(base_pose @ extrinsic, extrinsic @ base_pose, atol=1e-3)


@pytest.mark.covers("T9b")
def test_nerfstudio_flip_maps_all_three_axes_for_random_rotation():
    """Columns (right, down, forward) become (right, up, backward): x kept, y and z negated."""
    rng = np.random.default_rng(RANDOM_SEED + 2)
    rotation, translation, camera_to_world = random_pose(rng)
    flipped = apply_opencv_to_nerfstudio(camera_to_world)
    np.testing.assert_allclose(flipped[:3, 0], rotation[:, 0], atol=ALGEBRA_TOLERANCE)
    np.testing.assert_allclose(flipped[:3, 1], -rotation[:, 1], atol=ALGEBRA_TOLERANCE)
    np.testing.assert_allclose(flipped[:3, 2], -rotation[:, 2], atol=ALGEBRA_TOLERANCE)
    np.testing.assert_allclose(flipped[:3, 3], translation, atol=ALGEBRA_TOLERANCE)
    # Still a proper rotation (det +1), not a reflection.
    assert np.linalg.det(flipped[:3, :3]) == pytest.approx(1.0)
    # Input untouched, 3x4 float32 input keeps shape and dtype and gets the same column map.
    assert np.array_equal(camera_to_world[:3, :3], rotation)
    flipped_float32 = apply_opencv_to_nerfstudio(camera_to_world[:3, :].astype(np.float32))
    assert flipped_float32.shape == (3, 4) and flipped_float32.dtype == np.float32
    np.testing.assert_allclose(flipped_float32[:, :3], flipped[:3, :3], atol=1e-6)


@pytest.mark.covers("T18")
def test_lidar_to_world_with_rotating_base_and_rotated_extrinsic():
    """T_world_lidar = T_world_base(t_ref) T_base_lidar with both rotations non-identity."""
    rng = np.random.default_rng(RANDOM_SEED + 3)
    start_rotation = random_rotation(rng, maximum_angle=1.0)
    spin_axis = rng.normal(size=3)
    spin_axis /= np.linalg.norm(spin_axis)
    spin_rate = 0.05  # rad/s: small so the slerp segment is far from antipodal
    velocity = np.array([1.5, -0.5, 0.2])
    # Two keyframes bound the motion; slerp on a constant-rate spin is exact at any time.
    timestamps = np.array([0.0, 40.0])
    positions = np.stack([velocity * time_value for time_value in timestamps])
    quaternions = np.stack([
        (start_rotation * Rotation.from_rotvec(spin_axis * spin_rate * time_value)).as_quat()
        for time_value in timestamps
    ])
    trajectory = Trajectory(timestamps, positions, quaternions)
    extrinsic_rotation, extrinsic_translation, extrinsic = random_pose(rng)
    sweep_start, sweep_duration = 12.0, 0.4
    for mode, fraction in {"start": 0.0, "mid": 0.5, "end": 1.0}.items():
        pose, reference_time = lidar_to_world_at_reference_time(
            trajectory, extrinsic, sweep_start, sweep_duration, mode
        )
        time_value = sweep_start + fraction * sweep_duration
        assert reference_time == pytest.approx(time_value)
        base_rotation = (start_rotation * Rotation.from_rotvec(spin_axis * spin_rate * time_value)).as_matrix()
        base_translation = velocity * time_value
        np.testing.assert_allclose(pose[:3, :3], base_rotation @ extrinsic_rotation, atol=1e-7)
        np.testing.assert_allclose(
            pose[:3, 3], base_rotation @ extrinsic_translation + base_translation, atol=1e-7
        )


@pytest.mark.covers("T20")
@pytest.mark.parametrize(
    "camera_names,lidar_names,expected_mapping",
    [
        (["cam_front"], ["lidar_top"], {"cam_front": 0, "lidar_top": 1}),
        (["cam_a", "cam_b"], ["lidar_top"], {"cam_a": 0, "cam_b": 1, "lidar_top": 2}),
        (
            ["cam_a", "cam_b", "cam_c"],
            ["lidar_x", "lidar_y"],
            {"cam_a": 0, "cam_b": 1, "cam_c": 2, "lidar_x": 3, "lidar_y": 4},
        ),
        # Two cameras, two lidars: lidars start at 2 (offset equals camera count, not 1).
        (["cam_a", "cam_b"], ["lidar_x", "lidar_y"], {"cam_a": 0, "cam_b": 1, "lidar_x": 2, "lidar_y": 3}),
        # No cameras: nothing to collide with, lidars keep their own 0..n-1.
        ([], ["lidar_x", "lidar_y"], {"lidar_x": 0, "lidar_y": 1}),
    ],
)
def test_sensor_indices_offset_lidars_by_camera_count_and_keep_order(camera_names, lidar_names, expected_mapping):
    """Every lidar index is offset by the camera count, input order preserved."""
    mapping, names = assign_sensor_indices(camera_names, lidar_names)
    assert mapping == expected_mapping
    assert names == camera_names + lidar_names
