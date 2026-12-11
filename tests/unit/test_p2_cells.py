"""Known-answer tests for the per-run P2 cell inputs and the P2 cell classification (eval/p2_cells.py)."""

from pathlib import Path

import numpy as np
import pytest

from viking_splatad.eval.p2_cells import (
    IMAGE_FACTORS_MOUNT,
    IMAGE_REPO_MOUNT,
    NEIGHBOURHOOD_KEY_PREFIX,
    TRUTH_KEY_PREFIX,
    factor_export_command,
    p1_hit_cells,
    p2_cell_outcomes,
)
from viking_splatad.eval.rendered_pointcloud import RenderedSweep


def yaw_pose(yaw_radians: float, translation: np.ndarray) -> np.ndarray:
    """4x4 lidar_to_map pose: rotation about z by yaw, then translation.

    Args:
        yaw_radians: Yaw angle. translation: (3,) map position of the sensor.
    Returns:
        (4, 4) float64 pose.
    """
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(yaw_radians), -np.sin(yaw_radians)], [np.sin(yaw_radians), np.cos(yaw_radians)]]
    pose[:3, 3] = translation
    return pose


def test_p1_hit_cells_marks_exactly_the_cells_holding_a_mapped_point():
    """A yawed sweep's points land in the cells their map positions floor to; other cells stay empty."""
    voxel_size, grid_origin, grid_shape = 0.5, np.array([-5.0, -5.0, -1.0]), (20, 20, 4)
    pose = yaw_pose(np.pi / 2, np.array([1.0, 2.0, 0.0]))
    # Lidar point (1, 0, 0) yawed by 90 deg is map direction +y: map position (1, 3, 0).
    lidar_points = np.array([[1.0, 0.0, 0.0]])
    expected_map_point = np.array([1.0, 3.0, 0.0])
    expected_index = np.floor((expected_map_point - grid_origin) / voxel_size).astype(int)
    other_index = expected_index + np.array([1, 0, 0])
    sweep = RenderedSweep(stem="0_0", lidar_to_map=pose, gated_points=lidar_points, ungated_points=lidar_points,
                          real_points=lidar_points)
    hit = p1_hit_cells([sweep], np.stack([expected_index, other_index]), grid_origin, voxel_size, grid_shape)
    assert hit.tolist() == [True, False]


def test_p1_hit_cells_refuses_sweeps_without_ungated_points():
    """Binding P1 is the ungated point set; a sweep without it cannot be scored."""
    sweep = RenderedSweep(stem="0_0", lidar_to_map=np.eye(4), gated_points=np.zeros((1, 3)), ungated_points=None,
                          real_points=np.zeros((1, 3)))
    with pytest.raises(ValueError):
        p1_hit_cells([sweep], np.zeros((1, 3), dtype=int), np.zeros(3), 1.0, (2, 2, 2))


def test_factor_export_command_mounts_repo_read_only_and_only_the_factor_folder_writable(tmp_path):
    """The run's trainer folder is passed repo-relative, the repo mount is :ro, and the archive goes to the factor mount."""
    project_root = tmp_path / "repo"
    train_dir = project_root / "runs" / "run_a" / "train" / "s" / "m" / "run_a"
    train_dir.mkdir(parents=True)
    factors_dir = tmp_path / "factors"
    factors_dir.mkdir()
    command = factor_export_command(project_root, train_dir, factors_dir, "image:tag", "archive.npz")
    assert command[:2] == ["docker", "run"]
    assert f"{project_root.resolve()}:{IMAGE_REPO_MOUNT}:ro" in command
    assert f"{factors_dir.resolve()}:{IMAGE_FACTORS_MOUNT}" in command
    assert command[command.index("--train-dir") + 1] == str(Path("runs/run_a/train/s/m/run_a"))
    assert command[command.index("--output-path") + 1] == f"{IMAGE_FACTORS_MOUNT}/archive.npz"
    assert command[-1] == "--factorized" and "image:tag" in command


def test_factor_export_command_refuses_a_trainer_folder_outside_the_repo(tmp_path):
    """The container sees only the repo, so a folder elsewhere is refused before docker runs."""
    (tmp_path / "repo").mkdir()
    with pytest.raises(ValueError):
        factor_export_command(tmp_path / "repo", tmp_path / "elsewhere", tmp_path, "image:tag", "archive.npz")


# Binding cut of the synthetic archive (the even-odds value of configs/eval.yaml, chosen here so that one
# cell sits exactly on it and tests the inclusive >=).
SYNTHETIC_THRESHOLD = 0.5


def synthetic_cells():
    """Six cells, two classes ("trunk", "rock"), built so each cell tests one branch of the rule.

    Cell roles:
        0: occupied, trunk neighbourhood, trunk GT            -> trunk TP
        1: occupied (exactly at the threshold), trunk nbhd, no GT -> trunk FP
        2: not occupied, trunk nbhd, trunk GT                 -> trunk FN (not occupied)
        3: occupied, rock neighbourhood only, rock GT         -> rock TP
        4: occupied, in no neighbourhood, truth flag set      -> never scored; truth outside its nbhd ignored
        5: occupied, both neighbourhoods, rock GT only        -> on GT in the union (off GT for trunk)

    Returns:
        Archive-like dict of arrays.
    """
    return {
        "occupancy": np.array([0.9, SYNTHETIC_THRESHOLD, 0.1, 0.7, 0.8, 0.6]),
        "threshold": np.float64(SYNTHETIC_THRESHOLD),
        f"{NEIGHBOURHOOD_KEY_PREFIX}trunk": np.array([True, True, True, False, False, True]),
        f"{TRUTH_KEY_PREFIX}trunk": np.array([True, False, True, False, True, False]),
        f"{NEIGHBOURHOOD_KEY_PREFIX}rock": np.array([False, False, False, True, False, True]),
        f"{TRUTH_KEY_PREFIX}rock": np.array([False, False, False, True, False, True]),
    }


def test_single_class_outcomes_are_the_p2_true_and_false_positives():
    """For one class, occupied & scored & on_ground_truth is the TP set and occupied & scored & ~on_GT the FP set."""
    cells = synthetic_cells()
    outcomes = p2_cell_outcomes(cells, ["trunk"])
    # Expected from the definitions: occupied = occupancy >= threshold (inclusive), scored = trunk nbhd,
    # on GT = trunk truth within the trunk nbhd (cell 4's truth lies outside it).
    expected_occupied = cells["occupancy"] >= SYNTHETIC_THRESHOLD
    expected_scored = cells[f"{NEIGHBOURHOOD_KEY_PREFIX}trunk"]
    expected_on_truth = cells[f"{TRUTH_KEY_PREFIX}trunk"] & expected_scored
    np.testing.assert_array_equal(outcomes["occupied"], expected_occupied)
    np.testing.assert_array_equal(outcomes["scored"], expected_scored)
    np.testing.assert_array_equal(outcomes["on_ground_truth"], expected_on_truth)
    # The metric's counts: TP = cell 0, FP = cells 1 and 5 (cell 1 sits exactly on the cut, so it is occupied).
    true_positive = outcomes["occupied"] & outcomes["scored"] & outcomes["on_ground_truth"]
    false_positive = outcomes["occupied"] & outcomes["scored"] & ~outcomes["on_ground_truth"]
    np.testing.assert_array_equal(np.flatnonzero(true_positive), [0])
    np.testing.assert_array_equal(np.flatnonzero(false_positive), [1, 5])
    # Precision = TP / (TP + FP) = 1 / 3, from the counts above.
    assert np.count_nonzero(true_positive) / np.count_nonzero(true_positive | false_positive) == pytest.approx(1 / 3)


def test_several_classes_take_the_union_of_neighbourhoods_and_truths():
    """With two classes a cell is scored in either neighbourhood and on GT when on either class's GT."""
    outcomes = p2_cell_outcomes(synthetic_cells(), ["trunk", "rock"])
    # Scored: trunk nbhd {0, 1, 2, 5} union rock nbhd {3, 5} = {0, 1, 2, 3, 5}; cell 4 is in neither.
    np.testing.assert_array_equal(np.flatnonzero(outcomes["scored"]), [0, 1, 2, 3, 5])
    # On GT: trunk {0, 2} union rock {3, 5}; cell 5 is off trunk GT but on rock GT, so on GT in the union.
    np.testing.assert_array_equal(np.flatnonzero(outcomes["on_ground_truth"]), [0, 2, 3, 5])


def test_refuses_an_empty_class_list_and_an_unknown_class():
    """No class is a usage error; a class without archive arrays is a missing key, never an empty selection."""
    with pytest.raises(ValueError):
        p2_cell_outcomes(synthetic_cells(), [])
    with pytest.raises(KeyError):
        p2_cell_outcomes(synthetic_cells(), ["bush"])
