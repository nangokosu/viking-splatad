"""Tests for the Viking Hill dataparser (T27).

Pure-numpy tests run in the project venv. The pipeline test needs torch + neurad-studio
with the T28 patch and skips cleanly elsewhere. To run everything on a CPU-only Mac::

    # one-off: neurad env (python 3.11, numpy<2, cpu torch, jaxtyping, matplotlib, tyro, rich,
    # viser, tensorboard, wandb, opencv, scipy, pytest) + `pip install -e .` of this repo
    src/viking_splatad/splatad/install_into_neurad.sh          # patch third_party checkout
    PYTHONPATH=third_party/neurad-studio <neurad_env>/bin/python -m pytest \
        tests/unit/test_viking_dataparser.py tests/unit/test_ouster_patch.py
"""

import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.unit.test_writer import build_synthetic_dataset
from viking_splatad.contract.splatad_contract import AZIMUTH_INTEGER_RTOL
from viking_splatad.dataset.writer import write_dataset
from viking_splatad.extract.lidar import assemble_scan_array
from viking_splatad.splatad.viking_conversions import (
    DatasetView,
    build_sensor_arrays,
    load_lidar_sweep,
    neurad_lidar_model_from_manifest,
    open_dataset_view,
    parse_ego_filter,
)

SYNTHETIC_CAMERA, SYNTHETIC_LIDAR = "cam_front", "lidar_top"
FRAME_COUNT = 10


def _write_synthetic(tmp_path):
    """Write the synthetic dataset (lidar typed OUSTER_OS0_32) and return (dataset, root)."""
    dataset = build_synthetic_dataset(num_frames=FRAME_COUNT)
    dataset.lidar = dataclasses.replace(dataset.lidar, lidar_type="OUSTER_OS0_32")
    # Give the camera a non-identity rotation so the axis flip is observable.
    angle = 0.3
    rotation_z = np.array([[math.cos(angle), -math.sin(angle), 0.0],
                           [math.sin(angle), math.cos(angle), 0.0],
                           [0.0, 0.0, 1.0]])
    dataset.streams[SYNTHETIC_CAMERA].poses_world_sensor[:, :3, :3] = rotation_z
    root = tmp_path / "session"
    write_dataset(root, dataset)
    return dataset, root


@pytest.mark.covers("T27")
def test_sensor_arrays_counts_dtypes_and_single_axis_flip(tmp_path):
    """Shapes/dtypes follow the contract; the OpenCV->nerfstudio flip is applied exactly once."""
    dataset, root = _write_synthetic(tmp_path)
    cameras, lidars = build_sensor_arrays(open_dataset_view(root), (SYNTHETIC_CAMERA,), (SYNTHETIC_LIDAR,), 0.5)
    assert cameras.camera_to_worlds.shape == (FRAME_COUNT, 3, 4)
    assert cameras.camera_to_worlds.dtype == np.float32
    assert cameras.widths.dtype == np.int32 and cameras.widths[0] == dataset.cameras[SYNTHETIC_CAMERA].width
    assert cameras.times.dtype == np.float64 and np.all(np.diff(cameras.times) > 0)
    assert lidars.lidar_to_worlds.shape == (FRAME_COUNT, 3, 4)
    assert np.all(np.diff(lidars.times) > 0) and np.isfinite(lidars.lidar_to_worlds).all()
    assert len(cameras.image_paths) == len(lidars.sweep_paths) == FRAME_COUNT
    # Expected: stored rotation with its y and z COLUMNS negated (R @ diag(1,-1,-1)), once.
    stored = dataset.streams[SYNTHETIC_CAMERA].poses_world_sensor
    expected_rotation = stored[:, :3, :3].copy()
    expected_rotation[:, :, 1:] *= -1.0
    np.testing.assert_allclose(cameras.camera_to_worlds[:, :, :3], expected_rotation, atol=1e-6)
    np.testing.assert_allclose(cameras.camera_to_worlds[:, :, 3], stored[:, :3, 3], atol=1e-6)
    # Lidar poses are not flipped.
    np.testing.assert_allclose(lidars.lidar_to_worlds, dataset.streams[SYNTHETIC_LIDAR].poses_world_sensor[:, :3], atol=1e-6)
    # Rolling shutter from the manifest; centre row at half the readout.
    readout = dataset.rolling_shutter[SYNTHETIC_CAMERA].readout_seconds
    assert cameras.rolling_shutter_seconds == readout
    assert cameras.time_to_center_pixel_seconds == pytest.approx(0.5 * readout)


@pytest.mark.covers("T27")
def test_lidar_model_units_and_azimuth_snap():
    """Radians -> degrees; 1024 columns snap to exactly 360/1024 so tile_width == 32."""
    ring_count = 32
    elevations_degrees = np.linspace(45.0, -42.0, ring_count)
    manifest_lidar = {
        "lidar_type": "OUSTER_OS0_32",
        "elevation_mapping": {str(ring): float(np.deg2rad(angle)) for ring, angle in enumerate(elevations_degrees)},
        "azimuth_resolution": 2.0 * np.pi / 1024,
        "azimuth_tile_width": 32, "min_lidar_dist": 0.8, "intensity_scale": 1.0, "sweep_period": 0.1,
    }
    model = neurad_lidar_model_from_manifest(manifest_lidar)
    assert model.azimuth_resolution_degrees == 360.0 / 1024
    # Datamanager formula: tile_width = ceil(360 / (res * 32 azimuth columns per tile)).
    azimuth_columns_per_tile = 32
    assert math.ceil(360.0 / (model.azimuth_resolution_degrees * azimuth_columns_per_tile)) == 1024 // azimuth_columns_per_tile
    assert len(model.elevation_mapping_degrees) % 8 == 0
    np.testing.assert_allclose(
        [model.elevation_mapping_degrees[ring] for ring in range(ring_count)], elevations_degrees, atol=1e-9)
    assert model.min_lidar_radius == 0.8 and model.revolution_time_seconds == 0.1


@pytest.mark.covers("T27")
def test_load_lidar_sweep_drops_ego_and_nonfinite_rows(tmp_path):
    """Rows closer than the radius or non-finite are removed; others untouched."""
    sweep = np.array([[0.1, 0.0, 0.0, 0.5, 0.0, 1.0],      # ego (r = 0.1)
                      [3.0, 4.0, 0.0, 0.5, 0.0, 2.0],      # r = 5 keep
                      [np.nan, 0.0, 0.0, 0.5, 0.0, 3.0]],  # non-finite
                     dtype=np.float32)
    path = tmp_path / "sweep.npy"
    np.save(path, sweep)
    kept = load_lidar_sweep(path, min_lidar_radius=1.0)
    assert kept.shape == (1, 6) and kept.dtype == np.float32 and kept[0, 5] == 2.0


# Arbitrary fixed seed: only reproducibility of the random poses.
RANDOM_SEED = 90210
# Frame counts differ per sensor so a concatenation-order or per-sensor-length mix-up shows up.
FRAME_COUNTS = {"cam_left": 3, "cam_right": 2, "lidar_front": 4, "lidar_rear": 2}
# Distinct intrinsics per camera (non-square pixels, off-centre principal points, different sizes).
CAMERA_INTRINSICS = {
    "cam_left": dict(fx=1000.5, fy=1010.25, cx=640.5, cy=480.25, width=1280, height=960),
    "cam_right": dict(fx=720.75, fy=715.5, cx=300.25, cy=250.5, width=640, height=512),
}
# Readouts differ so "first camera defines the rolling shutter" is observable.
ROLLING_SHUTTER_SECONDS = {"cam_left": 0.03, "cam_right": 0.05}
# Box half-extents in the shape and magnitude of the real may_chunks0_1_smoke manifest.
REAL_FORMAT_BOX = [0.4791892945766449, 0.44140546321868895, 0.3919963717460632]


def random_poses(rng, frame_count, translation_offset):
    """Random rigid poses [n,4,4]; frame k has translation x = translation_offset + k (a row tag)."""
    poses = np.tile(np.eye(4), (frame_count, 1, 1))
    for frame_index in range(frame_count):
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        poses[frame_index, :3, :3] = Rotation.from_rotvec(axis * rng.uniform(0.3, 3.0)).as_matrix()
        poses[frame_index, :3, 3] = [translation_offset + frame_index, rng.uniform(-9, 9), rng.uniform(-9, 9)]
    return poses


def build_view(rng):
    """In-memory two-camera two-lidar view. Row tag: pose translation x = 1000*sensor_position + frame."""
    sensor_names = list(FRAME_COUNTS)
    view_poses, view_times, view_paths = {}, {}, {}
    for sensor_position, name in enumerate(sensor_names):
        count = FRAME_COUNTS[name]
        view_poses[name] = random_poses(rng, count, 1000.0 * sensor_position)
        view_times[name] = 50.0 * sensor_position + np.arange(count) * 0.1
        view_paths[name] = [Path(f"/dataset/{name}/frame_{frame:06d}.bin") for frame in range(count)]
    manifest = {
        "cameras": CAMERA_INTRINSICS,
        "rolling_shutter": {name: {"readout_seconds": value} for name, value in ROLLING_SHUTTER_SECONDS.items()},
        "lidar": {
            "lidar_type": "OUSTER_OS0_32",
            "elevation_mapping": {"0": 0.1, "1": -0.1},
            "azimuth_resolution": 2.0 * math.pi / 1024,
            "min_lidar_dist": 0.8,
            "sweep_period": 0.1,
        },
    }
    return DatasetView(Path("/dataset"), manifest, view_times, view_poses, view_paths)


@pytest.mark.covers("T27")
def test_build_sensor_arrays_two_cameras_two_lidars_every_field():
    """Intrinsics, sizes, sensor indices, times and image/sweep paths line up row by row."""
    rng = np.random.default_rng(RANDOM_SEED)
    view = build_view(rng)
    time_fraction = 0.25  # not the 0.5 or 0 used elsewhere: a hard-coded fraction would fail
    cameras, lidars = build_sensor_arrays(view, ("cam_left", "cam_right"), ("lidar_front", "lidar_rear"), time_fraction)
    # Per-row expectations, built camera by camera in configuration order.
    expected = {key: [] for key in ("fx", "fy", "cx", "cy", "width", "height", "index", "times", "paths", "c2w")}
    for camera_index, name in enumerate(("cam_left", "cam_right")):
        for frame in range(FRAME_COUNTS[name]):
            for key in ("fx", "fy", "cx", "cy", "width", "height"):
                expected[key].append(CAMERA_INTRINSICS[name][key])
            expected["index"].append(camera_index)
            expected["times"].append(view.sensor_times[name][frame])
            expected["paths"].append(view.sensor_frame_paths[name][frame])
            pose = view.sensor_poses[name][frame]
            # nerfstudio axes: x column kept, y and z columns negated; translation untouched.
            rotation = pose[:3, :3] * np.array([1.0, -1.0, -1.0])[None, :]
            expected["c2w"].append(np.hstack([rotation, pose[:3, 3:4]]))
    np.testing.assert_allclose(cameras.focal_x, expected["fx"], rtol=1e-6)
    np.testing.assert_allclose(cameras.focal_y, expected["fy"], rtol=1e-6)
    np.testing.assert_allclose(cameras.principal_x, expected["cx"], rtol=1e-6)
    np.testing.assert_allclose(cameras.principal_y, expected["cy"], rtol=1e-6)
    np.testing.assert_array_equal(cameras.widths, expected["width"])
    np.testing.assert_array_equal(cameras.heights, expected["height"])
    np.testing.assert_array_equal(cameras.sensor_indices, np.array(expected["index"])[:, None])
    assert cameras.sensor_indices.shape == (sum(FRAME_COUNTS[n] for n in ("cam_left", "cam_right")), 1)
    np.testing.assert_allclose(cameras.times, expected["times"], atol=0)
    assert cameras.image_paths == expected["paths"]
    np.testing.assert_allclose(cameras.camera_to_worlds, np.stack(expected["c2w"]), atol=1e-4)
    # Image-path/pose alignment: the tag in each row's pose translation names the same frame as the path.
    for row_index, path in enumerate(cameras.image_paths):
        camera_position = 0 if "cam_left" in str(path) else 1
        frame = int(path.stem.split("_")[-1])
        assert cameras.camera_to_worlds[row_index, 0, 3] == pytest.approx(1000.0 * camera_position + frame)
    # Rolling shutter: the FIRST camera defines it; centre time uses the caller's fraction.
    assert cameras.rolling_shutter_seconds == ROLLING_SHUTTER_SECONDS["cam_left"]
    assert cameras.time_to_center_pixel_seconds == pytest.approx(time_fraction * ROLLING_SHUTTER_SECONDS["cam_left"])

    # Lidars: concatenated in order, indices are positions inside the lidar tuple, poses unflipped.
    lidar_expected_index = [0] * FRAME_COUNTS["lidar_front"] + [1] * FRAME_COUNTS["lidar_rear"]
    np.testing.assert_array_equal(lidars.sensor_indices, np.array(lidar_expected_index)[:, None])
    assert lidars.sweep_paths == view.sensor_frame_paths["lidar_front"] + view.sensor_frame_paths["lidar_rear"]
    np.testing.assert_allclose(
        lidars.times, np.concatenate([view.sensor_times["lidar_front"], view.sensor_times["lidar_rear"]]), atol=0
    )
    np.testing.assert_allclose(
        lidars.lidar_to_worlds,
        np.concatenate([view.sensor_poses["lidar_front"][:, :3], view.sensor_poses["lidar_rear"][:, :3]]),
        atol=1e-4,
    )


@pytest.mark.covers("T27")
def test_build_sensor_arrays_camera_order_follows_the_requested_tuple():
    """Swapping the camera tuple swaps the blocks and the per-camera intrinsics, indices are positions."""
    view = build_view(np.random.default_rng(RANDOM_SEED + 1))
    cameras, _ = build_sensor_arrays(view, ("cam_right", "cam_left"), (), 0.0)
    right_count = FRAME_COUNTS["cam_right"]
    assert list(cameras.sensor_indices[:, 0]) == [0] * right_count + [1] * FRAME_COUNTS["cam_left"]
    assert cameras.focal_x[0] == np.float32(CAMERA_INTRINSICS["cam_right"]["fx"])
    assert cameras.focal_x[-1] == np.float32(CAMERA_INTRINSICS["cam_left"]["fx"])
    # The first camera in the tuple (cam_right) defines the rolling shutter now.
    assert cameras.rolling_shutter_seconds == ROLLING_SHUTTER_SECONDS["cam_right"]
    assert cameras.time_to_center_pixel_seconds == 0.0


# --------------------------------------------------------------------------- load_lidar_sweep


@pytest.mark.covers("T27")
def test_load_lidar_sweep_box_is_any_axis_and_nan_intensity_drops_the_row(tmp_path):
    """Keep iff outside the box on ANY axis (|p_i| >= half-extent); any non-finite column drops the row."""
    box = (1.0, 2.0, 3.0)  # asymmetric: swapped axes give different answers
    rows = np.array([
        [1.5, 0.0, 0.0, 0.5, 0.0, 1.0],     # outside on x only -> keep (AND rule would drop)
        [0.0, 2.5, 0.0, 0.5, 0.0, 2.0],     # outside on y only -> keep
        [0.0, 0.0, -3.5, 0.5, 0.0, 3.0],    # outside on z only, negative side -> keep (abs)
        [0.9, 1.9, 2.9, 0.5, 0.0, 4.0],     # inside on every axis -> drop
        [1.5, 0.0, 0.0, np.nan, 0.0, 5.0],  # NaN intensity, finite xyz -> drop
        [1.5, 0.0, 0.0, 0.5, np.inf, 6.0],  # inf time -> drop
        [1.0, 0.0, 0.0, 0.5, 0.0, 7.0],     # exactly on the x half-extent -> keep (>=)
        [2.0, 0.0, 0.0, 0.5, 0.0, 8.0],     # keep
    ], dtype=np.float32)
    path = tmp_path / "sweep.npy"
    np.save(path, rows)
    kept = load_lidar_sweep(path, min_lidar_radius=0.0, ego_box_half_extents=box)
    assert list(kept[:, 5]) == [1.0, 2.0, 3.0, 7.0, 8.0]  # channel column doubles as a row id
    # Sphere test is >=: radius exactly 5 keeps the (3,4,0) point, 5.0001 drops it.
    sphere_rows = np.array([[3.0, 4.0, 0.0, 0.5, 0.0, 1.0]], dtype=np.float32)
    np.save(path, sphere_rows)
    assert load_lidar_sweep(path, min_lidar_radius=5.0).shape[0] == 1
    assert load_lidar_sweep(path, min_lidar_radius=5.0001).shape[0] == 0


# --------------------------------------------------------------------------- azimuth snap


def lidar_manifest_block(azimuth_resolution_radians, min_lidar_dist=0.8):
    """Minimal manifest lidar block for ``neurad_lidar_model_from_manifest``."""
    return {
        "lidar_type": "OUSTER_OS0_32", "elevation_mapping": {"0": 0.2, "1": -0.2},
        "azimuth_resolution": azimuth_resolution_radians, "min_lidar_dist": min_lidar_dist, "sweep_period": 0.1,
    }


@pytest.mark.covers("T27")
def test_azimuth_snap_rebuilds_exact_degrees_where_the_unsnapped_value_differs():
    """A resolution a hair off 2*pi/1024 snaps to exactly 360/1024; unsnapped it gives tile width 33."""
    columns_per_turn = 1024
    tile_columns = 32  # azimuth columns per tile (datamanager formula, as in the existing test)
    # Relative perturbation 100x below the snap tolerance: inside the window, so a snap is required.
    perturbation = AZIMUTH_INTEGER_RTOL / 100.0
    resolution_radians = 2.0 * math.pi / columns_per_turn * (1.0 - perturbation)
    unsnapped_degrees = float(np.rad2deg(resolution_radians))
    assert unsnapped_degrees != 360.0 / columns_per_turn  # precondition: the snap changes the value
    assert math.ceil(360.0 / (unsnapped_degrees * tile_columns)) == columns_per_turn // tile_columns + 1
    model = neurad_lidar_model_from_manifest(lidar_manifest_block(resolution_radians))
    assert model.azimuth_resolution_degrees == 360.0 / columns_per_turn
    assert math.ceil(360.0 / (model.azimuth_resolution_degrees * tile_columns)) == columns_per_turn // tile_columns

    # A non-integer column count must NOT snap: 1000.5 columns -> plain radian->degree conversion.
    odd_resolution = 2.0 * math.pi / 1000.5
    model_odd = neurad_lidar_model_from_manifest(lidar_manifest_block(odd_resolution))
    assert model_odd.azimuth_resolution_degrees == pytest.approx(360.0 / 1000.5, rel=1e-12)
    # A column count just outside the tolerance must not snap either (relative offset 100x the tolerance).
    outside = 2.0 * math.pi / columns_per_turn * (1.0 - AZIMUTH_INTEGER_RTOL * 100.0)
    model_outside = neurad_lidar_model_from_manifest(lidar_manifest_block(outside))
    assert model_outside.azimuth_resolution_degrees == pytest.approx(float(np.rad2deg(outside)), rel=1e-15)
    assert model_outside.azimuth_resolution_degrees != 360.0 / columns_per_turn


@pytest.mark.covers("T27")
def test_lidar_model_ego_filter_scalar_vs_box_and_elevation_degrees():
    """Scalar min_lidar_dist is the sphere radius; a 3-vector is the box; elevations go radians->degrees."""
    scalar_model = neurad_lidar_model_from_manifest(lidar_manifest_block(2 * math.pi / 1024, 0.8))
    assert scalar_model.min_lidar_radius == 0.8 and scalar_model.ego_box_half_extents == (0.0, 0.0, 0.0)
    box_model = neurad_lidar_model_from_manifest(lidar_manifest_block(2 * math.pi / 1024, [0.5, 1.5, 2.5]))
    assert box_model.min_lidar_radius == 0.0 and box_model.ego_box_half_extents == (0.5, 1.5, 2.5)
    assert box_model.elevation_mapping_degrees == {0: pytest.approx(math.degrees(0.2)), 1: pytest.approx(math.degrees(-0.2))}
    # The real manifest format (a list in the magnitude of a real extraction) builds the same box model.
    real_box_model = neurad_lidar_model_from_manifest(lidar_manifest_block(2 * math.pi / 1024, REAL_FORMAT_BOX))
    assert real_box_model.min_lidar_radius == 0.0
    assert real_box_model.ego_box_half_extents == tuple(REAL_FORMAT_BOX)


@pytest.mark.covers("T27")
def test_parse_ego_filter_scalar_is_radius_and_vector_is_box():
    """Scalar -> (radius, zero box); 3-vector -> (0, box); any other shape is rejected."""
    assert parse_ego_filter(0.8) == (0.8, (0.0, 0.0, 0.0))
    radius, box = parse_ego_filter(REAL_FORMAT_BOX)
    assert radius == 0.0 and box == tuple(REAL_FORMAT_BOX)
    with pytest.raises(ValueError):
        parse_ego_filter([0.5, 0.5])


@pytest.mark.covers("T27")
def test_box_filter_is_idempotent_with_extraction(tmp_path):
    """Sweeps written by extraction (already box-filtered) pass the reader's box test unchanged."""
    random_generator = np.random.default_rng(0)
    point_count = 2000
    # Points uniformly in a 4 m cube: a good share fall inside the ego box.
    xyz = random_generator.uniform(-2.0, 2.0, size=(point_count, 3))
    extracted = assemble_scan_array(
        xyz, np.full(point_count, 0.5), np.zeros(point_count), np.zeros(point_count), tuple(REAL_FORMAT_BOX))
    # Extraction must have dropped some points for this test to mean anything.
    assert 0 < len(extracted) < point_count
    path = tmp_path / "sweep.npy"
    np.save(path, extracted)
    _, box = parse_ego_filter(REAL_FORMAT_BOX)
    reloaded = load_lidar_sweep(path, min_lidar_radius=0.0, ego_box_half_extents=box)
    np.testing.assert_array_equal(reloaded, extracted)


def _neurad_ready():
    """True when torch + patched neurad-studio are importable."""
    try:
        from nerfstudio.cameras.lidars import LidarType
    except ImportError:
        return False
    return hasattr(LidarType, "OUSTER_OS0_32")


@pytest.mark.covers("T27")
@pytest.mark.skipif(not _neurad_ready(), reason="needs torch + patched neurad-studio (see module docstring)")
def test_real_adparser_pipeline_on_synthetic_dataset(tmp_path):
    """Synthetic dataset through the real ADDataParser: split counts, dtypes, times, poses, no actors."""
    import torch
    from nerfstudio.cameras.lidars import LidarType, get_lidar_azimuth_resolution, get_lidar_elevation_mapping
    from viking_splatad.splatad.viking_dataparser import VikingHillDataParserConfig

    dataset, root = _write_synthetic(tmp_path)
    config = VikingHillDataParserConfig(
        data=tmp_path, session_name="session", cameras=(SYNTHETIC_CAMERA,), lidars=(SYNTHETIC_LIDAR,))
    train = config.setup().get_dataparser_outputs("train")
    evaluation = config.setup().get_dataparser_outputs("eval")
    # Split sizes follow the manifest train fraction: ceil(N * f) train, rest eval.
    train_count = math.ceil(FRAME_COUNT * dataset.session.train_fraction)
    assert len(train.cameras) == train_count and len(evaluation.cameras) == FRAME_COUNT - train_count
    assert len(train.metadata["lidars"]) == train_count
    # Contract-level properties of the produced tensors.
    assert train.cameras.width.dtype in (torch.int32, torch.int64) and train.cameras.distortion_params is None
    assert torch.isfinite(train.cameras.camera_to_worlds).all()
    assert torch.isfinite(train.metadata["lidars"].lidar_to_worlds).all()
    assert (torch.diff(train.cameras.times.squeeze(-1)) > 0).all()
    assert all(cloud.dtype == torch.float32 for cloud in train.metadata["point_clouds"])
    ego_radius = dataset.lidar.min_lidar_dist
    assert all((cloud[:, :3].norm(dim=-1) >= ego_radius).all() for cloud in train.metadata["point_clouds"])
    assert train.metadata["trajectories"] == []
    assert float(train.cameras.metadata["rolling_shutter_time"][0]) == pytest.approx(
        dataset.rolling_shutter[SYNTHETIC_CAMERA].readout_seconds)
    # Camera pose survives the dataparser's re-centering: undo it and compare with the flipped input.
    to_world = torch.cat([train.dataparser_transform, torch.tensor([[0.0, 0.0, 0.0, 1.0]])]).inverse()
    camera_4x4 = torch.cat([train.cameras.camera_to_worlds,
                            torch.tensor([[[0.0, 0.0, 0.0, 1.0]]]).expand(train_count, 1, 4)], dim=1)
    restored = (to_world @ camera_4x4)[:, :3, :3]
    stored = dataset.streams[SYNTHETIC_CAMERA].poses_world_sensor[:, :3, :3].copy()
    stored[:, :, 1:] *= -1.0
    train_rows = np.unique(np.linspace(0, FRAME_COUNT - 1, train_count).astype(int))
    np.testing.assert_allclose(restored.numpy(), stored[train_rows], atol=1e-4)
    # The patched accessors now serve the manifest-derived model (no ValueError).
    mapping = get_lidar_elevation_mapping(LidarType.OUSTER_OS0_32)
    np.testing.assert_allclose(
        [mapping[channel] for channel in sorted(mapping)],
        [np.rad2deg(dataset.lidar.elevation_mapping[channel]) for channel in sorted(dataset.lidar.elevation_mapping)],
        atol=1e-9)
    assert get_lidar_azimuth_resolution(LidarType.OUSTER_OS0_32) == pytest.approx(
        np.rad2deg(dataset.lidar.azimuth_resolution))
