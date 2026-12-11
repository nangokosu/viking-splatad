"""Synthetic known-answer tests for painting radar seed colours from camera frames.

Painting choices decided 2026-11-14 (K nearest train frames, one-cell footprint) use the 6-frame
fixture: identity camera rotation, camera x translation of 0.5 m per frame, fx = 30, fy = 31,
cx = 16, cy = 12, 32 x 24 pixels. A static map point at camera-frame lateral offset X and depth Z
projects to column u = fx * X / Z + cx; one frame later (camera 0.5 m further along +x) X shrinks
by 0.5, so u drops by fx * 0.5 / Z pixels. At Z = ANCHOR_DEPTH_M that is 1.5 px per frame.
"""

import cv2
import numpy as np
import pytest

from tests.unit.test_writer import build_synthetic_dataset
from viking_splatad.dataset.writer import write_dataset
from viking_splatad.radar_init.seeds import NEUTRAL_GREY_RGB, paint_anchors_from_train_cameras, project_map_points
from viking_splatad.splatad.viking_conversions import open_dataset_view


# --- T37: paint_anchors_from_train_cameras on a tiny on-disk synthetic dataset -------------------

CAMERA_NAME = "cam_front"
LIDAR_NAME = "lidar_top"
FRAME_COUNT = 6  # frames per sensor; times are frame_number * 0.1 s (from build_synthetic_dataset)
ANCHOR_DEPTH_M = 10.0  # anchor depth along the camera axis
OCCLUDER_DEPTH_M = 5.0  # closer than the anchor by more than the margin
OCCLUSION_MARGIN_M = 0.5
CELL_RAD = 0.01  # azimuth and elevation cell; footprint ~0.3 px, so only the exact pixel counts
CHOSEN_FRAME = 3
FAR_BEHIND_POINT = [0.0, 0.0, -30.0, 0.5, 0.0, 0.0]  # sweep row that projects nowhere
IMAGE_SEED = 7


def _pixel_anchor_map(view, frame_index, pixel_column, pixel_row, depth_m):
    """Map-frame point that the pinhole model projects to an exact pixel in a given camera frame.

    Inverts u = fx*X/Z + cx, v = fy*Y/Z + cy with Z = depth, then applies T_map_camera.

    Args:
        view: Dataset view of the synthetic dataset.
        frame_index: Camera frame whose pose is used.
        pixel_column: Target pixel column u.
        pixel_row: Target pixel row v.
        depth_m: Depth Z along the optical axis.

    Returns:
        float64 [3] map-frame point.
    """
    intrinsics = view.manifest["cameras"][CAMERA_NAME]
    point_camera = np.array([
        (pixel_column - intrinsics["cx"]) * depth_m / intrinsics["fx"],
        (pixel_row - intrinsics["cy"]) * depth_m / intrinsics["fy"],
        depth_m,
    ])
    pose = view.sensor_poses[CAMERA_NAME][frame_index]
    return pose[:3, :3] @ point_camera + pose[:3, 3]


def _build_painting_fixture(tmp_path, occluder_map_points_by_frame=None):
    """Write a 6-frame dataset, random PNG-exact camera images and controlled lidar sweeps.

    Args:
        tmp_path: Output directory.
        occluder_map_points_by_frame: frame index -> [n,3] map points added to that lidar sweep.

    Returns:
        ``(view, images_rgb)`` with images_rgb[frame] the RGB array stored for each camera frame.
    """
    occluder_map_points_by_frame = occluder_map_points_by_frame or {}
    dataset = build_synthetic_dataset(num_frames=FRAME_COUNT)
    lidar_stream = dataset.streams[LIDAR_NAME]
    for frame_index in range(FRAME_COUNT):
        # Background: one far-behind row; occluders are converted map -> lidar sensor frame.
        rows = [np.array(FAR_BEHIND_POINT, dtype=np.float32)]
        pose = lidar_stream.poses_world_sensor[frame_index]
        for point_map in occluder_map_points_by_frame.get(frame_index, []):
            point_sensor = pose[:3, :3].T @ (np.asarray(point_map) - pose[:3, 3])
            rows.append(np.concatenate([point_sensor, [0.5, 0.0, 0.0]]).astype(np.float32))
        lidar_stream.frames[frame_index] = np.stack(rows)
    write_dataset(tmp_path, dataset)
    view = open_dataset_view(tmp_path)
    rng = np.random.default_rng(IMAGE_SEED)
    images_rgb = []
    for frame_path in view.sensor_frame_paths[CAMERA_NAME]:
        shape = cv2.imread(str(frame_path)).shape
        image_rgb = rng.integers(0, 256, size=shape, dtype=np.uint8)
        # PNG bytes under the .jpg name: lossless, and cv2.imread sniffs content, not extension.
        encoded_ok, png_bytes = cv2.imencode(".png", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
        assert encoded_ok
        frame_path.write_bytes(png_bytes.tobytes())
        images_rgb.append(image_rgb)
    return view, images_rgb


def _relative_names(view, sensor_name, frame_indices):
    """Dataset-relative posix names (the train_files format) of selected frames."""
    return {
        view.sensor_frame_paths[sensor_name][frame_index].relative_to(view.root).as_posix()
        for frame_index in frame_indices
    }


def _spans_around(times_s, half_width_s):
    """[S,2] time spans centred on the given midpoints."""
    return np.column_stack([times_s - half_width_s, times_s + half_width_s])


def _paint(view, anchors_map, midpoints_s, train_files):
    """Call the function under test (imported lazily so a missing name fails per test)."""
    from viking_splatad.radar_init.seeds import paint_anchors_from_train_cameras

    return paint_anchors_from_train_cameras(
        np.asarray(anchors_map, dtype=np.float64),
        _spans_around(np.asarray(midpoints_s, dtype=np.float64), 0.01),
        view, train_files, CAMERA_NAME, LIDAR_NAME, CELL_RAD, CELL_RAD, OCCLUSION_MARGIN_M,
    )


def _all_train_files(view, camera_frames=None):
    """Train set: all lidar sweeps plus the given camera frames (default all)."""
    camera_frames = range(FRAME_COUNT) if camera_frames is None else camera_frames
    return _relative_names(view, LIDAR_NAME, range(FRAME_COUNT)) | _relative_names(
        view, CAMERA_NAME, camera_frames
    )


@pytest.mark.covers("T37")
def test_visible_anchor_takes_projected_pixel_colour_and_frame_stamp(tmp_path):
    """Anchor at a chosen pixel gets that pixel's colour and the nearest frame's timestamp."""
    view, images_rgb = _build_painting_fixture(tmp_path)
    pixel_column, pixel_row = 20, 7
    anchor = _pixel_anchor_map(view, CHOSEN_FRAME, pixel_column, pixel_row, ANCHOR_DEPTH_M)
    midpoint = view.sensor_times[CAMERA_NAME][CHOSEN_FRAME]
    rgb, painted, stamps = _paint(view, [anchor], [midpoint], _all_train_files(view))
    np.testing.assert_array_equal(rgb[0], images_rgb[CHOSEN_FRAME][pixel_row, pixel_column])
    assert painted.tolist() == [True]
    chosen_name = view.sensor_frame_paths[CAMERA_NAME][CHOSEN_FRAME].name
    expected_stamp = int(chosen_name.rsplit(".", 1)[0].split("_")[1])  # <idx>_<timestamp_ns>
    assert stamps.tolist() == [expected_stamp]


@pytest.mark.covers("T37")
def test_anchor_behind_closer_lidar_return_stays_grey(tmp_path):
    """A lidar return at the same pixel but nearer than depth - margin blocks the colour."""
    pixel_column, pixel_row = 12, 15
    probe_view, _ = _build_painting_fixture(tmp_path / "probe")
    occluder = _pixel_anchor_map(probe_view, CHOSEN_FRAME, pixel_column, pixel_row, OCCLUDER_DEPTH_M)
    view, images_rgb = _build_painting_fixture(
        tmp_path / "occluded", {CHOSEN_FRAME: [occluder]}
    )
    visible_pixel = (20, 7)
    anchors = [
        _pixel_anchor_map(view, CHOSEN_FRAME, pixel_column, pixel_row, ANCHOR_DEPTH_M),
        _pixel_anchor_map(view, CHOSEN_FRAME, *visible_pixel, ANCHOR_DEPTH_M),
    ]
    midpoint = view.sensor_times[CAMERA_NAME][CHOSEN_FRAME]
    rgb, painted, stamps = _paint(view, anchors, [midpoint] * 2, _all_train_files(view))
    np.testing.assert_array_equal(rgb[0], NEUTRAL_GREY_RGB)
    assert painted.tolist() == [False, True]
    assert stamps[0] == -1 and stamps[1] != -1
    np.testing.assert_array_equal(rgb[1], images_rgb[CHOSEN_FRAME][visible_pixel[1], visible_pixel[0]])


@pytest.mark.covers("T37")
def test_anchor_behind_camera_or_outside_image_stays_grey(tmp_path):
    """Negative depth and a pixel beyond the image width are both unpainted."""
    view, _ = _build_painting_fixture(tmp_path)
    width = view.manifest["cameras"][CAMERA_NAME]["width"]
    anchors = [
        _pixel_anchor_map(view, CHOSEN_FRAME, 16, 12, -ANCHOR_DEPTH_M),  # behind the camera
        _pixel_anchor_map(view, CHOSEN_FRAME, width + 5, 12, ANCHOR_DEPTH_M),  # right of image
    ]
    midpoint = view.sensor_times[CAMERA_NAME][CHOSEN_FRAME]
    rgb, painted, stamps = _paint(view, anchors, [midpoint] * 2, _all_train_files(view))
    np.testing.assert_array_equal(rgb, np.tile(NEUTRAL_GREY_RGB, (2, 1)))
    assert painted.tolist() == [False, False]
    assert stamps.tolist() == [-1, -1]


@pytest.mark.covers("T37")
def test_only_train_camera_frames_are_used(tmp_path):
    """With the nearest frame held out, the next-nearest train frame supplies the colour."""
    view, images_rgb = _build_painting_fixture(tmp_path)
    times = view.sensor_times[CAMERA_NAME]
    # Midpoint 0.3 of a frame period after the held-out frame: order is held-out, +1, then -1.
    midpoint = times[CHOSEN_FRAME] + 0.3 * (times[1] - times[0])
    next_frame = CHOSEN_FRAME + 1
    pixel_column, pixel_row = 20, 7
    anchor = _pixel_anchor_map(view, next_frame, pixel_column, pixel_row, ANCHOR_DEPTH_M)
    train_files = _all_train_files(
        view, [frame for frame in range(FRAME_COUNT) if frame != CHOSEN_FRAME]
    )
    rgb, painted, stamps = _paint(view, [anchor], [midpoint], train_files)
    expected = images_rgb[next_frame][pixel_row, pixel_column]
    # The test can tell the frames apart only if they disagree at this pixel.
    assert not np.array_equal(expected, images_rgb[CHOSEN_FRAME][pixel_row, pixel_column])
    np.testing.assert_array_equal(rgb[0], expected)
    assert painted.tolist() == [True]
    next_name = view.sensor_frame_paths[CAMERA_NAME][next_frame].name
    assert stamps.tolist() == [int(next_name.rsplit(".", 1)[0].split("_")[1])]


@pytest.mark.covers("T37")
def test_output_dtypes_and_shapes(tmp_path):
    """uint8 [S,3] colours, bool [S] painted flags, int64 [S] stamps for a mixed batch."""
    view, _ = _build_painting_fixture(tmp_path)
    anchors = [
        _pixel_anchor_map(view, CHOSEN_FRAME, 20, 7, ANCHOR_DEPTH_M),
        _pixel_anchor_map(view, CHOSEN_FRAME, 16, 12, -ANCHOR_DEPTH_M),
        _pixel_anchor_map(view, CHOSEN_FRAME, 10, 5, ANCHOR_DEPTH_M),
    ]
    midpoint = view.sensor_times[CAMERA_NAME][CHOSEN_FRAME]
    rgb, painted, stamps = _paint(view, anchors, [midpoint] * len(anchors), _all_train_files(view))
    assert rgb.dtype == np.uint8 and rgb.shape == (len(anchors), 3)
    assert painted.dtype == np.bool_ and painted.shape == (len(anchors),)
    assert stamps.dtype == np.int64 and stamps.shape == (len(anchors),)


# --- K nearest frames and one-cell footprint ---------------------------------------------------

# Frame the anchors' time midpoint sits just after, so the time order is 3, 4, 2, 5, 1, 0.
NEAREST_FRAME = 3
# Column that the second-nearest frame sees at the right image edge (inside), the nearest frame outside.
EDGE_COLUMN = 31
PIXEL_ROW = 7
# Fraction of a frame period past the nearest frame (breaks the 3/4/2 time ties, as in the existing test).
MIDPOINT_OFFSET_FRACTION = 0.3
# Cell angle (rad) large enough for the footprint radius to span several pixels.
WIDE_CELL_RAD = 0.2


def _midpoint(view):
    """Anchor time midpoint: just after NEAREST_FRAME, so the order is 3, 4, 2, 5, 1, 0."""
    times = view.sensor_times[CAMERA_NAME]
    return times[NEAREST_FRAME] + MIDPOINT_OFFSET_FRACTION * (times[1] - times[0])


def _stamp_of(view, frame_index):
    """Timestamp_ns encoded in a camera frame's file name ``<idx>_<timestamp_ns>.<ext>``."""
    name = view.sensor_frame_paths[CAMERA_NAME][frame_index].name
    return int(name.rsplit(".", 1)[0].split("_")[1])


def _paint_at_shared_midpoint(view, anchors_map, cell_rad=0.01, frames_per_camera=None):
    """Call the painter with all frames in train and the shared midpoint."""
    keyword = {} if frames_per_camera is None else {"paint_frames_per_camera": frames_per_camera}
    return paint_anchors_from_train_cameras(
        np.asarray(anchors_map, dtype=np.float64),
        _spans_around(np.full(len(anchors_map), _midpoint(view)), 0.01),
        view, _all_train_files(view), CAMERA_NAME, LIDAR_NAME, cell_rad, cell_rad,
        OCCLUSION_MARGIN_M, **keyword,
    )


def _pixel_in_frame(view, anchor_map, frame_index):
    """Independent projection of a map point into a camera frame: (u, v)."""
    intrinsics = view.manifest["cameras"][CAMERA_NAME]
    camera_matrix = np.array([[intrinsics["fx"], 0, intrinsics["cx"]],
                              [0, intrinsics["fy"], intrinsics["cy"]], [0, 0, 1.0]])
    pixels, _ = project_map_points(anchor_map[None, :], view.sensor_poses[CAMERA_NAME][frame_index], camera_matrix)
    return pixels[0]


@pytest.mark.covers("T37")
def test_anchor_out_of_view_in_nearest_frame_takes_second_nearest_frame(tmp_path):
    """Anchor outside the image in frame 3 but inside in frame 4 gets frame 4's pixel and stamp."""
    view, images_rgb = _build_painting_fixture(tmp_path)
    width = view.manifest["cameras"][CAMERA_NAME]["width"]
    anchor = _pixel_anchor_map(view, NEAREST_FRAME + 1, EDGE_COLUMN, PIXEL_ROW, ANCHOR_DEPTH_M)
    # Premise from first principles: column in frame 3 is beyond the right edge.
    assert _pixel_in_frame(view, anchor, NEAREST_FRAME)[0] >= width
    rgb, painted, stamps = _paint_at_shared_midpoint(view, [anchor], frames_per_camera=2)
    np.testing.assert_array_equal(rgb[0], images_rgb[NEAREST_FRAME + 1][PIXEL_ROW, EDGE_COLUMN])
    assert painted.tolist() == [True]
    assert stamps.tolist() == [_stamp_of(view, NEAREST_FRAME + 1)]


@pytest.mark.covers("T37")
def test_anchor_visible_in_no_candidate_frame_stays_grey(tmp_path):
    """Anchor first visible in frame 5 (4th in time order) stays grey when K = 2."""
    view, _ = _build_painting_fixture(tmp_path)
    width = view.manifest["cameras"][CAMERA_NAME]["width"]
    anchor = _pixel_anchor_map(view, NEAREST_FRAME + 2, EDGE_COLUMN, PIXEL_ROW, ANCHOR_DEPTH_M)
    for frame_index in (NEAREST_FRAME, NEAREST_FRAME + 1):
        assert _pixel_in_frame(view, anchor, frame_index)[0] >= width
    rgb, painted, stamps = _paint_at_shared_midpoint(view, [anchor], frames_per_camera=2)
    np.testing.assert_array_equal(rgb[0], NEUTRAL_GREY_RGB)
    assert painted.tolist() == [False] and stamps.tolist() == [-1]


@pytest.mark.covers("T37")
def test_candidate_count_is_the_configured_k(tmp_path):
    """An anchor needing the 4th frame (order 3, 4, 2, 5) is grey for K = 3 and painted for K = 4."""
    view, images_rgb = _build_painting_fixture(tmp_path)
    anchor = _pixel_anchor_map(view, NEAREST_FRAME + 2, EDGE_COLUMN, PIXEL_ROW, ANCHOR_DEPTH_M)
    _, painted_k3, _ = _paint_at_shared_midpoint(view, [anchor], frames_per_camera=3)
    rgb_k4, painted_k4, stamps_k4 = _paint_at_shared_midpoint(view, [anchor], frames_per_camera=4)
    assert painted_k3.tolist() == [False]
    assert painted_k4.tolist() == [True]
    np.testing.assert_array_equal(rgb_k4[0], images_rgb[NEAREST_FRAME + 2][PIXEL_ROW, EDGE_COLUMN])
    assert stamps_k4.tolist() == [_stamp_of(view, NEAREST_FRAME + 2)]


@pytest.mark.covers("T37")
def test_occluded_in_nearest_frame_is_painted_by_next_frame(tmp_path):
    """A lidar occluder present only in frame 3's sweep sends the anchor to frame 4."""
    probe_view, _ = _build_painting_fixture(tmp_path / "probe")
    # Frame 4 sees column 14, frame 3 sees 14 + 1.5 = 15.5: both inside the image.
    anchor_pixel = (14, 15)
    anchor_map = _pixel_anchor_map(probe_view, NEAREST_FRAME + 1, *anchor_pixel, ANCHOR_DEPTH_M)
    pixel_in_nearest = _pixel_in_frame(probe_view, anchor_map, NEAREST_FRAME)
    occluder = _pixel_anchor_map(probe_view, NEAREST_FRAME, *pixel_in_nearest, OCCLUDER_DEPTH_M)
    view, images_rgb = _build_painting_fixture(tmp_path / "real", {NEAREST_FRAME: [occluder]})
    rgb, painted, stamps = _paint_at_shared_midpoint(view, [anchor_map], frames_per_camera=2)
    assert painted.tolist() == [True]
    assert stamps.tolist() == [_stamp_of(view, NEAREST_FRAME + 1)]
    np.testing.assert_array_equal(rgb[0], images_rgb[NEAREST_FRAME + 1][anchor_pixel[1], anchor_pixel[0]])


@pytest.mark.covers("T37")
def test_footprint_is_one_cell_wide_and_radius_is_returned(tmp_path):
    """Radius = max(fx tan(az/2), fy tan(el/2)); occluders between half and one cell no longer block."""
    probe_view, _ = _build_painting_fixture(tmp_path / "probe")
    intrinsics = probe_view.manifest["cameras"][CAMERA_NAME]
    # Half-angle radius (one cell wide) and the old full-angle radius, from the K matrix and cell angle.
    half_cell_radius = max(intrinsics["fx"], intrinsics["fy"]) * np.tan(WIDE_CELL_RAD / 2)
    full_cell_radius = max(intrinsics["fx"], intrinsics["fy"]) * np.tan(WIDE_CELL_RAD)
    assert half_cell_radius < full_cell_radius
    inside_offset = 0.5 * half_cell_radius  # inside half a cell: still occludes
    between_offset = 0.5 * (half_cell_radius + full_cell_radius)  # old footprint blocked it, the new one not
    near_anchor = _pixel_anchor_map(probe_view, NEAREST_FRAME, 10, 5, ANCHOR_DEPTH_M)
    far_anchor = _pixel_anchor_map(probe_view, NEAREST_FRAME, 10, 18, ANCHOR_DEPTH_M)
    near_occluder = _pixel_anchor_map(probe_view, NEAREST_FRAME, 10 + inside_offset, 5, OCCLUDER_DEPTH_M)
    far_occluder = _pixel_anchor_map(probe_view, NEAREST_FRAME, 10 + between_offset, 18, OCCLUDER_DEPTH_M)
    view, images_rgb = _build_painting_fixture(tmp_path / "real", {NEAREST_FRAME: [near_occluder, far_occluder]})
    result = _paint_at_shared_midpoint(view, [near_anchor, far_anchor], cell_rad=WIDE_CELL_RAD, frames_per_camera=1)
    rgb, painted, _ = result
    assert painted.tolist() == [False, True]
    np.testing.assert_array_equal(rgb[1], images_rgb[NEAREST_FRAME][18, 10])
    expected_radius = max(intrinsics["fx"] * np.tan(WIDE_CELL_RAD / 2), intrinsics["fy"] * np.tan(WIDE_CELL_RAD / 2))
    assert result.footprint_radius_pixels == pytest.approx(expected_radius)
