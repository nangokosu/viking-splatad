"""Tests of the whole-scene summary handling of scripts/20 and scripts/21."""

import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from viking_splatad.eval.p2_repeats import flatten_run_metrics
from viking_splatad.eval.scene_metrics import class_group_masks, class_metric_report

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
GROUP_CLASS_IDS = (1, 3)
OTHER_CLASS_ID = 2
P2_THRESHOLDS = [0.5, 0.8]
OCCUPANCY_THRESHOLD = 0.5
RUN_NAME = "synthetic_run"
GROUP_NAME = "obstacles"
CLASS_NAME = "tree_trunk"
# Detection curve of one report class: T79 rate at each f_min of a shared grid.
DETECTION_CURVE = {"f_min": [0.25, 0.5], "detection_rate": [1.0, 0.5]}


def load_script(file_name: str, module_name: str):
    """Import a numbered script as a module.

    Args:
        file_name: File name in scripts/.
        module_name: Name to give the module.

    Returns:
        The loaded module.
    """
    module_spec = importlib.util.spec_from_file_location(module_name, SCRIPTS_DIR / file_name)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def synthetic_archive_and_report():
    """Six cells, two classes (group + tree_trunk), a cells archive and the matching schema-3 report.

    Returns:
        (cells archive dict, report dict) where the report's P1/P2 blocks are computed from the archive.
    """
    gt_class_ids = np.array([1, 1, 3, OTHER_CLASS_ID, 0, 0])
    neighbourhood_by_class_id = {1: np.array([1, 1, 0, 1, 1, 0], dtype=bool), 3: np.array([0, 0, 1, 1, 1, 1], dtype=bool)}
    objects = {"object_box_ids": np.array([10, 11]), "object_class_ids": np.array([1, 3]),
               "object_cell_offsets": np.array([0, 4, 8]), "object_cells": np.array([0, 1, 3, 4, 2, 3, 4, 5]),
               "object_inside": np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=bool)}
    cells = {"occupancy": np.array([0.9, 0.9, 0.3, 0.9, 0.6, 0.9]), "p1_hit": np.array([1, 0, 0, 0, 0, 1], dtype=bool),
             "threshold": np.float64(OCCUPANCY_THRESHOLD), "p2_thresholds": np.array(P2_THRESHOLDS), **objects}
    classes = {}
    for entry_name, class_ids in ((GROUP_NAME, GROUP_CLASS_IDS), (CLASS_NAME, (1,))):
        neighbourhood, truth = class_group_masks(gt_class_ids, class_ids, neighbourhood_by_class_id)
        cells[f"neighbourhood_{entry_name}"], cells[f"truth_{entry_name}"] = neighbourhood, truth
        metric_report = class_metric_report(class_ids, neighbourhood, truth, cells["p1_hit"], cells["occupancy"],
                                            P2_THRESHOLDS, objects)
        classes[entry_name] = {"class_ids": list(class_ids), **json.loads(json.dumps(metric_report)),
                               "detection": {"curve": DETECTION_CURVE}}
    return cells, {"classes": classes}


def test_flatten_run_metrics_pooled_recall_known_answer():
    """First-principles pooled recall of P2@0.5: group GT cells are 0, 1 (class 1) and 2 (class 3); occupancy
    >= 0.5 holds on cells 0 and 1 only, so 2 of 3."""
    _, report = synthetic_archive_and_report()
    assert flatten_run_metrics(report)[f"{GROUP_NAME}/P2@0.5/recall/pooled"] == pytest.approx(2 / 3)


def test_verify_cells_accepts_consistent_and_rejects_tampered_value():
    """A report computed from the archive passes; changing one whole-scene value (or an occupancy) is refused."""
    script = load_script("20_summarize_gaussian_occupancy.py", "summarize_verify")
    cells, report = synthetic_archive_and_report()
    script.verify_cells_reproduce_report(report, cells, Path(RUN_NAME))
    tampered_report = copy.deepcopy(report)
    tampered_report["classes"][GROUP_NAME]["P2"]["0.5"]["pooled"]["true_positive"] += 1
    with pytest.raises(ValueError, match="P2 metrics"):
        script.verify_cells_reproduce_report(tampered_report, cells, Path(RUN_NAME))
    tampered_p1_report = copy.deepcopy(report)
    tampered_p1_report["classes"][CLASS_NAME]["P1"]["per_object"]["mean_recall"] = 0.123
    with pytest.raises(ValueError, match="P1 metrics"):
        script.verify_cells_reproduce_report(tampered_p1_report, cells, Path(RUN_NAME))
    tampered_cells = dict(cells)
    tampered_cells["occupancy"] = np.zeros_like(cells["occupancy"])
    with pytest.raises(ValueError, match="P2 metrics"):
        script.verify_cells_reproduce_report(report, tampered_cells, Path(RUN_NAME))


def test_headline_keys_exist_in_flattened_metrics():
    """Every headline key is produced by flatten_run_metrics."""
    script = load_script("20_summarize_gaussian_occupancy.py", "summarize_keys")
    _, report = synthetic_archive_and_report()
    assert all(key in flatten_run_metrics(report) for key in script.headline_keys(GROUP_NAME, "0.5"))


def test_script_21_headline_rows_are_flattened_keys():
    """Every non-optional script-21 row is a real flattened key, so the tables are never silently empty."""
    script = load_script("21_compare_sessions.py", "compare_sessions_whole_scene")
    suffixes = script.headline_metric_suffixes(["0.5", "0.8"])
    _, report = synthetic_archive_and_report()
    flat = flatten_run_metrics(report)
    required = [suffix for suffix in suffixes if suffix not in script.OPTIONAL_METRIC_SUFFIXES]
    assert all(f"{GROUP_NAME}/{suffix}" in flat for suffix in required)


def test_groups_first_then_classes_in_group_id_order():
    """Alphabetical JSON order -> obstacles, tree_trunk (1), rock (3), bush (4), then an ungrouped class."""
    script = load_script("20_summarize_gaussian_occupancy.py", "summary_script_for_order")
    classes = {
        "bush_or_small_tree": {"class_id": 4},
        "fence": {"class_id": 9},
        "obstacles": {"class_id": None, "class_ids": [1, 3, 4]},
        "rock": {"class_id": 3},
        "tree_trunk": {"class_id": 1},
    }
    assert script.report_class_order(classes) == ["obstacles", "tree_trunk", "rock", "bush_or_small_tree", "fence"]
