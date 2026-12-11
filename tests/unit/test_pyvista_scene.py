"""Tests of the PyVista viewer's scene data: synthetic known answers (no PyVista needed) and, on the real smoke run and
the real May ground truth, real-data checks.

The real-data tests use the fetched smoke run (renders/test/lidar/*.npz) and data/gt/may_short_grass/cuboids.json. Both
folders are gitignored, so on a clone without them only those tests skip, with a reason. Expected values
are computed here from first principles (scipy rotations, numpy norms), not copied from the code.
"""

import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml
from scipy.spatial.transform import Rotation

from viking_splatad.eval.detection import load_cuboids_json
from viking_splatad.eval.rendered_pointcloud import load_rendered_sweep
from tests.unit.pyvista_doubles import FakePyvista, RecordingPlotter
from viking_splatad.labels.cuboids import DEFAULT_BOUNDARY_TOLERANCE_METERS, Cuboid, compute_cuboid_geometry
from viking_splatad.viz.pyvista_scene import (
    CORNERS_PER_CUBOID,
    CUBOID_WIREFRAME_RGB,
    INSIDE_CUBOID_RGB,
    OUTSIDE_CUBOID_RGB,
    VOXEL_AMBIENT_LIGHT,
    VTK_POINTS_PER_EDGE,
    WIREFRAME_LINE_WIDTH,
    beam_elevation_degrees,
    cuboid_edge_index_pairs,
    cuboid_wireframe_arrays,
    draw_scored_cuboid_wireframes,
    draw_voxels,
    ground_facing_points,
    inside_outside_colors,
    viz_command,
)
from viking_splatad.viz.viewer_export import sweep_points_to_map

PROJECT_ROOT = Path(__file__).resolve().parents[2]
VIEWER_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "15_view_pose_pyvista.py"
SMOKE_RUN_GLOB = "may_chunks0_1_smoke-*"
MAY_CUBOIDS_PATH = PROJECT_ROOT / "data" / "gt" / "may_short_grass" / "cuboids.json"

smoke_run_dirs = sorted((PROJECT_ROOT / "runs").glob(SMOKE_RUN_GLOB))
smoke_sweep_paths = sorted((smoke_run_dirs[-1] / "renders" / "test" / "lidar").glob("*.npz")) if smoke_run_dirs else []

requires_real_data = pytest.mark.skipif(not (smoke_sweep_paths and MAY_CUBOIDS_PATH.is_file()),
                                        reason="needs the fetched smoke run (runs/) and data/gt/may_short_grass")


def load_viewer_script():
    """Import scripts/15 as a module (PyVista is imported lazily inside it)."""
    module_spec = importlib.util.spec_from_file_location("view_pose_pyvista", VIEWER_SCRIPT_PATH)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def accumulation_threshold() -> float:
    """The T67 threshold the evaluation uses (configs/eval.yaml)."""
    return float(yaml.safe_load((PROJECT_ROOT / "configs" / "eval.yaml").read_text())["eval"]["render_accumulation_threshold"])


def independent_inside_mask(points_map: np.ndarray, cuboids) -> np.ndarray:
    """Point-in-any-box test written from scratch: rotate into each box frame, compare with half sizes."""
    inside_any = np.zeros(points_map.shape[0], dtype=bool)
    for cuboid in cuboids:
        rotation = Rotation.from_quat(cuboid.quaternion_xyzw)
        # p_box = R^T (p - c): scipy's inverse rotation applied to the offsets.
        points_in_box_frame = rotation.inv().apply(points_map - np.array(cuboid.center_xyz))
        half_sizes = np.array(cuboid.dimensions_xyz) / 2.0 + DEFAULT_BOUNDARY_TOLERANCE_METERS
        inside_any |= np.all(np.abs(points_in_box_frame) <= half_sizes, axis=1)
    return inside_any


@pytest.mark.real_data
@requires_real_data
def test_every_real_cuboid_wireframe_has_its_own_edge_lengths():
    """Each real box: 12 edges whose lengths are its three full sizes, 4 edges per size."""
    cuboids = load_cuboids_json(MAY_CUBOIDS_PATH)
    assert cuboids
    corner_points, line_cells = cuboid_wireframe_arrays(cuboids)
    edge_cells = line_cells.reshape(len(cuboids), -1, VTK_POINTS_PER_EDGE + 1)
    for cuboid_index, cuboid in enumerate(cuboids):
        starts = corner_points[edge_cells[cuboid_index, :, 1]]
        ends = corner_points[edge_cells[cuboid_index, :, 2]]
        edge_lengths = np.linalg.norm(starts - ends, axis=1)
        assert edge_lengths.size == 12
        for full_size in cuboid.dimensions_xyz:
            assert np.count_nonzero(np.isclose(edge_lengths, full_size, atol=1e-9)) >= 4  # a square section repeats a size


@pytest.mark.real_data
@requires_real_data
def test_smoke_sweeps_colour_exactly_the_points_inside_the_cuboids():
    """On each real smoke sweep, the viewer's inside flags equal an independent box-frame test,
    and the per-box counts add up to at least the number of inside points."""
    viewer = load_viewer_script()
    cuboids = load_cuboids_json(MAY_CUBOIDS_PATH)
    assert smoke_sweep_paths
    for sweep_path in smoke_sweep_paths:
        sweep = load_rendered_sweep(sweep_path, accumulation_threshold())
        arrays = viewer.panel_arrays(sweep, cuboids, use_gated=False)
        np.testing.assert_array_equal(arrays["inside"], independent_inside_mask(arrays["rendered"], cuboids))
        assert arrays["rendered"].shape[0] == (sweep.ungated_points if sweep.ungated_points is not None else sweep.gated_points).shape[0]
        # Each box's count equals an independent single-box test on the same points.
        expected_counts = [int(independent_inside_mask(arrays["rendered"], [cuboid]).sum()) for cuboid in cuboids]
        assert arrays["per_cuboid_counts"].tolist() == expected_counts
        assert arrays["inside"].any()


@pytest.mark.real_data
@requires_real_data
def test_neighbourhood_crop_keeps_exactly_the_points_in_the_grown_boxes():
    """With the boxes grown by a margin m (full x and y sizes + 2m), the drawn points are exactly those
    an independent box-frame test finds inside the grown boxes, a subset of the uncropped set, and the
    inside flags still refer to the ungrown boxes."""
    from dataclasses import replace

    viewer = load_viewer_script()
    cuboids = load_cuboids_json(MAY_CUBOIDS_PATH)
    # A margin derived from the data: the median of the boxes' own horizontal full sizes.
    margin_meters = float(np.median([size for cuboid in cuboids for size in cuboid.dimensions_xyz[:2]]))
    grown = [replace(cuboid, dimensions_xyz=(cuboid.dimensions_xyz[0] + 2 * margin_meters,
                                             cuboid.dimensions_xyz[1] + 2 * margin_meters,
                                             cuboid.dimensions_xyz[2])) for cuboid in cuboids]
    for sweep_path in smoke_sweep_paths:
        sweep = load_rendered_sweep(sweep_path, accumulation_threshold())
        everything = viewer.panel_arrays(sweep, cuboids, use_gated=False)
        cropped = viewer.panel_arrays(sweep, cuboids, use_gated=False, neighbourhood_cuboids=grown)
        expected_kept = independent_inside_mask(everything["rendered"], grown)
        np.testing.assert_allclose(cropped["rendered"], everything["rendered"][expected_kept])
        assert cropped["rendered_total"] == everything["rendered"].shape[0]
        # Every point inside an ungrown box is inside its grown box, so the inside count is unchanged.
        assert cropped["inside"].sum() == everything["inside"].sum()
        # Non-vacuous: the crop actually drops points here, yet keeps some.
        assert 0 < expected_kept.sum() < expected_kept.size
        assert everything["inside"].any()


@pytest.mark.real_data
@requires_real_data
def test_voxel_maps_of_each_smoke_sweep_match_an_independent_count():
    """Per smoke test sweep (the run's own returned test points), with every scored class selected and a
    radius larger than the scan: the render voxels (correct + incorrect) are exactly the distinct grid
    voxels hit by that sweep's ungated points (floor((p - origin) / voxel), counted by numpy) that lie in
    the sweep's scoring neighbourhood, and the GT voxels (hit + miss) are the GT voxels of the scored
    classes in that neighbourhood. Both counts must be non-zero, so the check cannot pass vacuously."""
    viewer = load_viewer_script()
    eval_settings = yaml.safe_load((PROJECT_ROOT / "configs" / "eval.yaml").read_text())["eval"]
    scene = viewer.load_run_scene(smoke_run_dirs[-1], None, eval_settings, accumulation_threshold(), PROJECT_ROOT)
    scored_class_ids = list(viewer.resolve_selected_class_ids(eval_settings, None))
    assert len(scene.sweeps) == len(smoke_sweep_paths)
    huge_radius = 1e6
    for stem, sweep in scene.sweeps.items():
        maps = viewer.sweep_voxel_maps(sweep, scene, scored_class_ids, False, huge_radius)
        # The sweep's own region: union over classes of the neighbourhood this pose sees.
        region = np.zeros(scene.ground_truth_class_ids.shape, dtype=bool)
        for class_id in scored_class_ids:
            region |= viewer.restrict_mask_to_visible(scene.class_neighbourhoods[class_id], scene.grid_origin,
                                                      scene.voxel_size, [sweep.lidar_to_map], scene.max_range,
                                                      scene.vertical_half_fov)
        points_map = sweep.ungated_points @ sweep.lidar_to_map[:3, :3].T + sweep.lidar_to_map[:3, 3]
        indices = np.floor((points_map - scene.grid_origin) / scene.voxel_size).astype(int)
        in_grid = np.all((indices >= 0) & (indices < np.array(region.shape)), axis=1)
        occupied_in_region = {tuple(index) for index in indices[in_grid] if region[tuple(index)]}
        gt_in_region = int(np.count_nonzero(region & np.isin(scene.ground_truth_class_ids, scored_class_ids)))
        render_total = maps["render_correct"].shape[0] + maps["render_incorrect"].shape[0]
        assert render_total == len(occupied_in_region) > 0, stem
        assert maps["gt_hit"].shape[0] + maps["gt_miss"].shape[0] == gt_in_region > 0, stem
        assert maps["point_count"] == sweep.ungated_points.shape[0], stem


@pytest.mark.real_data
@requires_real_data
def test_pooled_maps_reproduce_the_reports_voxel_counts_per_class():
    """The pooled maps of one class are the report's cells: TP/FP/FN of semantic_occupancy.json's ungated voxel
    metrics equal hit GT voxels / incorrect render voxels / missed GT voxels of the same class. Recomputed
    here by the eval script's own pooling (scripts/13 evaluate_run), not copied from the saved report."""
    viewer = load_viewer_script()
    eval_script = viewer.load_eval_script()
    eval_settings = yaml.safe_load((PROJECT_ROOT / "configs" / "eval.yaml").read_text())["eval"]
    run_dir = smoke_run_dirs[-1]
    scene = viewer.load_run_scene(run_dir, None, eval_settings, accumulation_threshold(), PROJECT_ROOT)
    _, report = eval_script.evaluate_run(run_dir, None, eval_settings, None, PROJECT_ROOT)
    for class_name, class_id in dict(eval_settings["scored_class_ids"]).items():
        voxel = report["point_sets"]["ungated"]["classes"][class_name]["voxel"]
        maps = viewer.pooled_voxel_maps(list(scene.sweeps.values()), scene, [class_id], False, 1e6)
        assert maps["totals"]["gt_hit"] == voxel["true_positives"], class_name
        assert maps["totals"]["gt_miss"] == voxel["false_negatives"], class_name
        # With one class selected, incorrect = occupied in the neighbourhood and not this class's GT (the report's FP).
        assert maps["totals"]["render_incorrect"] == voxel["false_positives"], class_name
    assert voxel is not None and maps["sweep_count"] == len(smoke_sweep_paths)


# A cube has 8 corners, each joined to 3 neighbours: 8 * 3 / 2 edges.
EDGES_OF_A_BOX = 12


def yawed_box(center, dimensions, yaw_radians, box_id="box") -> Cuboid:
    """A yaw-only Cuboid (class 1) with FULL sizes ``dimensions``."""
    quaternion_xyzw = (0.0, 0.0, math.sin(yaw_radians / 2.0), math.cos(yaw_radians / 2.0))
    return Cuboid(box_id, 1, "tree_trunk", tuple(center), tuple(dimensions), quaternion_xyzw)


def test_a_box_has_twelve_edges_and_every_corner_has_three():
    """Edges join corners that differ in exactly one sign: 12 pairs, each corner used 3 times."""
    edge_pairs = cuboid_edge_index_pairs()
    assert edge_pairs.shape == (EDGES_OF_A_BOX, 2)
    corner_degrees = np.bincount(edge_pairs.reshape(-1), minlength=CORNERS_PER_CUBOID)
    assert np.all(corner_degrees == 3)
    assert len({tuple(pair) for pair in edge_pairs}) == EDGES_OF_A_BOX


def test_wireframe_of_a_rotated_box_follows_its_axes():
    """A 0.5 x 0.8 x 7 box yawed by 0.4 rad at (3, -2, 3.5): every edge has one of the three
    full sizes (4 edges each), and the corners are the T30 corners."""
    box = yawed_box((3.0, -2.0, 3.5), (0.5, 0.8, 7.0), 0.4)
    corner_points, line_cells = cuboid_wireframe_arrays([box])
    np.testing.assert_allclose(corner_points, compute_cuboid_geometry(box).corners)
    edge_cells = line_cells.reshape(-1, VTK_POINTS_PER_EDGE + 1)
    assert np.all(edge_cells[:, 0] == VTK_POINTS_PER_EDGE)
    edge_lengths = np.linalg.norm(corner_points[edge_cells[:, 1]] - corner_points[edge_cells[:, 2]], axis=1)
    for full_size in box.dimensions_xyz:
        assert np.count_nonzero(np.isclose(edge_lengths, full_size)) == 4


def test_two_boxes_stack_their_corners_and_shift_their_edge_indices():
    """Box k owns corner rows 8k..8k+7: the second box's edge indices all lie in 8..15."""
    boxes = [yawed_box((0, 0, 0), (1, 1, 1), 0.0, "a"), yawed_box((5, 0, 0), (1, 2, 3), 1.0, "b")]
    corner_points, line_cells = cuboid_wireframe_arrays(boxes)
    assert corner_points.shape == (2 * CORNERS_PER_CUBOID, 3)
    edge_cells = line_cells.reshape(2, EDGES_OF_A_BOX, VTK_POINTS_PER_EDGE + 1)
    assert edge_cells[0, :, 1:].max() < CORNERS_PER_CUBOID
    assert edge_cells[1, :, 1:].min() >= CORNERS_PER_CUBOID
    np.testing.assert_allclose(corner_points[CORNERS_PER_CUBOID:], compute_cuboid_geometry(boxes[1]).corners)


def test_no_boxes_give_empty_arrays():
    """Nothing to draw -> empty corner and line arrays, not an error."""
    corner_points, line_cells = cuboid_wireframe_arrays([])
    assert corner_points.shape == (0, 3) and line_cells.size == 0


def test_inside_points_get_the_inside_colour():
    """True -> inside colour, False -> outside colour, as uint8 rows."""
    colors = inside_outside_colors(np.array([True, False, True]))
    assert colors.dtype == np.uint8
    np.testing.assert_array_equal(colors, [INSIDE_CUBOID_RGB, OUTSIDE_CUBOID_RGB, INSIDE_CUBOID_RGB])


def test_viz_command_names_every_run_and_the_isolated_project():
    """The command runs scripts/15 in viz/, passes each run, the output folder, config and threshold."""
    command = viz_command([Path("/r/B"), Path("/r/R")], Path("/out"), Path("/cfg/eval.yaml"), 0.5, "render-x")
    assert command[:5] == ["uv", "run", "--project", "viz", "python"]
    assert command[5].endswith("15_view_pose_pyvista.py")
    assert [command[index + 1] for index, token in enumerate(command) if token == "--run"] == ["/r/B", "/r/R"]
    assert command[command.index("--output-dir") + 1] == "/out"
    assert float(command[command.index("--accumulation-threshold") + 1]) == 0.5
    assert command[command.index("--rerender") + 1] == "render-x"
    assert "--rerender" not in viz_command([Path("/r/B")], Path("/out"), Path("/cfg/eval.yaml"), 0.5)
    assert "--radius-meters" not in command
    with_radius = viz_command([Path("/r/B")], Path("/out"), Path("/cfg/eval.yaml"), 0.5, radius_meters=15)
    assert float(with_radius[with_radius.index("--radius-meters") + 1]) == 15.0


def test_viz_command_passes_the_class_filter_only_when_given():
    """--classes carries the comma-joined names; absent when no filter is asked for."""
    command = viz_command([Path("/r/B")], Path("/out"), Path("/cfg/eval.yaml"), 0.5, class_names=["tree_trunk", "rock"])
    assert command[command.index("--classes") + 1] == "tree_trunk,rock"
    assert "--classes" not in viz_command([Path("/r/B")], Path("/out"), Path("/cfg/eval.yaml"), 0.5)


# Full RGB scale, to compute the expected 0-1 colour from first principles.
MAX_COLOUR_LEVEL = 255.0
VOXEL_EDGE_METERS = 0.5
TEST_RGB = (51, 102, 255)
TEST_OPACITY = 0.25
WIREFRAME_RADIUS_METERS = 5.0
TRUNK_CLASS_ID = 1
OTHER_CLASS_ID = 2
# Identity quaternion (x, y, z, w) and a small box size for the synthetic cuboids.
IDENTITY_QUATERNION_XYZW = (0.0, 0.0, 0.0, 1.0)
BOX_DIMENSIONS = (0.5, 0.5, 2.0)
# Box centres: two near the origin lidar position, one 100 m away.
NEAR_CENTRES = ((1.0, 0.0, 1.0), (0.0, 2.0, 1.0))
FAR_CENTRE = (100.0, 0.0, 1.0)


def make_box(center_xyz, class_id) -> Cuboid:
    """An axis-aligned synthetic Cuboid of the given class.

    Args:
        center_xyz: Box centre.
        class_id: Class id.

    Returns:
        The cuboid.
    """
    return Cuboid("box", class_id, "name", tuple(center_xyz), BOX_DIMENSIONS, IDENTITY_QUATERNION_XYZW)


def test_draw_voxels_adds_one_mesh_with_scaled_colour_and_opacity():
    """One glyph mesh: colour = RGB / 255, the given opacity, ambient + diffuse sum to 1, one cube per centre."""
    plotter = RecordingPlotter()
    centres = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [2.0, 0.0, 1.0]])
    draw_voxels(plotter, FakePyvista, centres, VOXEL_EDGE_METERS, TEST_RGB, TEST_OPACITY)
    assert len(plotter.meshes) == 1
    mesh, mesh_kwargs = plotter.meshes[0]
    np.testing.assert_allclose(mesh_kwargs["color"], np.array(TEST_RGB) / MAX_COLOUR_LEVEL)
    assert mesh_kwargs["opacity"] == TEST_OPACITY
    assert mesh_kwargs["ambient"] == VOXEL_AMBIENT_LIGHT
    assert mesh_kwargs["ambient"] + mesh_kwargs["diffuse"] == 1.0
    np.testing.assert_array_equal(mesh.points, centres)
    assert mesh.glyph_kwargs["geom"].x_length == VOXEL_EDGE_METERS


def test_draw_voxels_draws_nothing_without_centres():
    """An empty centre array adds no mesh."""
    plotter = RecordingPlotter()
    draw_voxels(plotter, FakePyvista, np.zeros((0, 3)), VOXEL_EDGE_METERS, TEST_RGB, TEST_OPACITY)
    assert plotter.meshes == []


def test_wireframes_draw_one_mesh_of_the_selected_nearby_boxes_only():
    """Two near trunk boxes are drawn as one line mesh; the far trunk and the other class are skipped."""
    scene = SimpleNamespace(scored_cuboids=[make_box(NEAR_CENTRES[0], TRUNK_CLASS_ID),
                                            make_box(NEAR_CENTRES[1], TRUNK_CLASS_ID),
                                            make_box(FAR_CENTRE, TRUNK_CLASS_ID),
                                            make_box(NEAR_CENTRES[0], OTHER_CLASS_ID)])
    plotter = RecordingPlotter()
    draw_scored_cuboid_wireframes(plotter, FakePyvista, scene, [TRUNK_CLASS_ID], np.array([[0.0, 0.0]]),
                                  WIREFRAME_RADIUS_METERS)
    assert len(plotter.meshes) == 1
    mesh, mesh_kwargs = plotter.meshes[0]
    # Two boxes -> two sets of corners.
    assert mesh.points.shape[0] == len(NEAR_CENTRES) * CORNERS_PER_CUBOID
    np.testing.assert_allclose(mesh_kwargs["color"], np.array(CUBOID_WIREFRAME_RGB) / MAX_COLOUR_LEVEL)
    assert mesh_kwargs["line_width"] == WIREFRAME_LINE_WIDTH


def test_wireframes_draw_nothing_when_no_box_is_nearby():
    """No selected box within the radius: no mesh is added."""
    scene = SimpleNamespace(scored_cuboids=[make_box(FAR_CENTRE, TRUNK_CLASS_ID)])
    plotter = RecordingPlotter()
    draw_scored_cuboid_wireframes(plotter, FakePyvista, scene, [TRUNK_CLASS_ID], np.array([[0.0, 0.0]]),
                                  WIREFRAME_RADIUS_METERS)
    assert plotter.meshes == []


def ring_points_on_flat_ground(sensor_height: float, depression_degrees: float, azimuth_count: int) -> np.ndarray:
    """One ring's returns on flat ground below the sensor: a circle of radius h / tan(depression) at z = -h.

    Args:
        sensor_height: Height h (m) of the sensor above the ground.
        depression_degrees: Beam depression below the horizontal (degrees).
        azimuth_count: Number of evenly spaced azimuths on the ring.

    Returns:
        (azimuth_count, 3) lidar-frame points.
    """
    ring_radius = sensor_height / math.tan(math.radians(depression_degrees))
    azimuths = np.linspace(0.0, 2.0 * math.pi, azimuth_count, endpoint=False)
    return np.stack([ring_radius * np.cos(azimuths), ring_radius * np.sin(azimuths), np.full(azimuth_count, -sensor_height)], axis=1)


def test_ground_rings_come_back_at_their_own_depression_angle_and_radius():
    """Flat ground 0.8 m below the sensor, rings at 5 and 10 degrees depression: each kept point's elevation is minus
    its ring's depression and its horizontal range is h / tan(depression), both computed here from first principles."""
    sensor_height = 0.8
    rings = {5.0: ring_points_on_flat_ground(sensor_height, 5.0, 16), 10.0: ring_points_on_flat_ground(sensor_height, 10.0, 16)}
    points, elevations = ground_facing_points(np.vstack(list(rings.values())), radius_meters=1e3)
    assert points.shape[0] == 32
    np.testing.assert_allclose(elevations[:16], -5.0)
    np.testing.assert_allclose(elevations[16:], -10.0)
    np.testing.assert_allclose(np.hypot(points[:16, 0], points[:16, 1]), sensor_height / math.tan(math.radians(5.0)))
    np.testing.assert_allclose(np.hypot(points[16:, 0], points[16:, 1]), sensor_height / math.tan(math.radians(10.0)))


def test_points_at_or_above_the_horizon_and_beyond_the_radius_are_dropped():
    """A point on the horizontal plane (elevation 0), one above it, one far away and one below and near:
    only the last is kept."""
    lidar_points = np.array([[5.0, 0.0, 0.0], [5.0, 0.0, 1.0], [50.0, 0.0, -2.0], [3.0, 4.0, -1.0]])
    points, elevations = ground_facing_points(lidar_points, radius_meters=10.0)
    np.testing.assert_allclose(points, [[3.0, 4.0, -1.0]])
    np.testing.assert_allclose(elevations, [-math.degrees(math.atan2(1.0, 5.0))])


def test_an_empty_cloud_gives_empty_arrays():
    """No input points: zero kept points and zero elevations, not an error."""
    points, elevations = ground_facing_points(np.zeros((0, 3)), radius_meters=10.0)
    assert points.shape == (0, 3) and elevations.shape == (0,)


def test_beam_elevation_is_the_angle_above_the_horizontal_from_the_sensor():
    """Points on a 3-4-5 horizontal triangle at heights 0, +5 and -5 m: the horizontal range is 5, so the
    elevations are 0, +45 and -45 degrees (atan(opposite / adjacent), computed here)."""
    points = np.array([[3.0, 4.0, 0.0], [3.0, 4.0, 5.0], [3.0, 4.0, -5.0]])
    np.testing.assert_allclose(beam_elevation_degrees(points), [0.0, math.degrees(math.atan(1.0)), -math.degrees(math.atan(1.0))])


def axis_rotation_matrix(axis_index: int, angle_radians: float) -> np.ndarray:
    """Right-handed 3x3 rotation about one coordinate axis, from the textbook formula.

    Args:
        axis_index: 0 = x, 1 = y, 2 = z.
        angle_radians: Rotation angle.

    Returns:
        (3, 3) rotation matrix.
    """
    cosine, sine = np.cos(angle_radians), np.sin(angle_radians)
    # Rotation in the plane of the two other axes: [[c, -s], [s, c]] placed on those axes.
    first_axis, second_axis = [(1, 2), (2, 0), (0, 1)][axis_index]
    matrix = np.eye(3)
    matrix[first_axis, first_axis], matrix[first_axis, second_axis] = cosine, -sine
    matrix[second_axis, first_axis], matrix[second_axis, second_axis] = sine, cosine
    return matrix


@pytest.mark.covers("T70")
def test_points_follow_rotation_then_translation():
    """+90 deg about z sends (1, 0, 0) to (0, 1, 0); the translation (10, 20, 30) is added after."""
    pose = np.eye(4)
    pose[:3, :3] = axis_rotation_matrix(2, np.pi / 2)
    pose[:3, 3] = [10.0, 20.0, 30.0]
    points_map = sweep_points_to_map(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), pose)
    np.testing.assert_allclose(points_map, [[10.0, 21.0, 30.0], [10.0, 20.0, 30.0]], atol=1e-12)
