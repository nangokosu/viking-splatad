"""Tests for figure settings parsing and run resolution (viz/figure_runs.py)."""

import copy
from pathlib import Path

import pytest
import yaml

from viking_splatad.viz.figure_runs import load_figure_settings, resolve_arm_runs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
EVAL_YAML_PATH = PROJECT_ROOT / "configs" / "eval.yaml"
SESSION_NAME = "may_short_grass"
OTHER_SESSION_NAME = "june_tall_grass"


def _real_eval_section():
    """Return the committed ``eval`` section."""
    return yaml.safe_load(EVAL_YAML_PATH.read_text())["eval"]


def _row(run_id, session, profile):
    """Return a synthetic ledger row."""
    return {"run_id": run_id, "session": session, "profile": profile}


def _settings():
    """Return settings parsed from the real config."""
    return load_figure_settings(_real_eval_section())


def _make_runs(tmp_path, run_ids):
    """Create run folders under tmp_path and return it."""
    for run_id in run_ids:
        (tmp_path / run_id).mkdir()
    return tmp_path


def test_resolve_arm_runs_filters_session_and_sorts(tmp_path):
    """Only rows of the session and profile count, absent folders are dropped, order is by run id."""
    rows = [
        _row("run-b", SESSION_NAME, "p_stock"),
        _row("run-a", SESSION_NAME, "p_stock"),
        _row("run-c", OTHER_SESSION_NAME, "p_stock"),
        _row("run-gone", SESSION_NAME, "p_stock"),
        _row("run-x", SESSION_NAME, "p_init"),
    ]
    runs_dir = _make_runs(tmp_path, ["run-a", "run-b", "run-c", "run-x"])
    resolved = resolve_arm_runs(SESSION_NAME, {"stock": "p_stock", "radar_init": "p_init", "empty": "p_none"},
                                rows, runs_dir)
    assert resolved["stock"] == [runs_dir / "run-a", runs_dir / "run-b"]
    assert resolved["radar_init"] == [runs_dir / "run-x"]
    assert resolved["empty"] == []


@pytest.mark.real_data
def test_real_ledger_campaign_counts():
    """With the real ledger, ledger-listed runs resolve consistently (skips when runs/ is absent)."""
    ledger_path = PROJECT_ROOT / "runs" / "submitted.tsv"
    if not ledger_path.is_file():
        pytest.skip("no local runs/submitted.tsv to check")
    from viking_splatad.run.profiles import read_ledger
    ledger_rows = read_ledger(ledger_path)
    settings = _settings()
    resolved = resolve_arm_runs(OTHER_SESSION_NAME, settings.campaign_profiles[OTHER_SESSION_NAME],
                                ledger_rows, ledger_path.parent)
    assert set(resolved) == set(settings.arm_order)
    for run_folders in resolved.values():
        assert all(folder.is_dir() for folder in run_folders)


def test_median_repeat_odd_count_takes_middle_value():
    """Five repeats: the third smallest value is the median (exact for odd n)."""
    from viking_splatad.viz.figure_runs import median_repeat
    values = [0.40, 0.10, 0.30, 0.50, 0.20]
    metric_by_run = {Path(f"runs/run_{index_letter}"): value
                     for index_letter, value in zip("abcde", values)}
    expected_value = sorted(values)[(len(values) - 1) // 2]
    chosen_run = median_repeat(metric_by_run)
    assert metric_by_run[chosen_run] == expected_value


def test_median_repeat_skips_undefined_and_breaks_ties_by_name():
    """None values are dropped; equal values are ordered by folder name (lower median for even n)."""
    from viking_splatad.viz.figure_runs import median_repeat
    metric_by_run = {Path("runs/run_b"): 0.2, Path("runs/run_a"): 0.2, Path("runs/run_c"): None,
                     Path("runs/run_d"): 0.9}
    # Defined, sorted by (value, name): run_a 0.2, run_b 0.2, run_d 0.9 -> position (3 - 1) // 2 = 1.
    assert median_repeat(metric_by_run) == Path("runs/run_b")


def test_median_repeat_raises_without_defined_values():
    """An arm whose metric is undefined in every repeat cannot be represented."""
    from viking_splatad.viz.figure_runs import median_repeat
    with pytest.raises(ValueError):
        median_repeat({Path("runs/run_a"): None})


def test_real_representative_metric_is_a_flat_metric_key():
    """The configured key follows flatten_run_metrics' grammar and names the pooled recall at a P2 threshold."""
    settings = load_figure_settings(_real_eval_section())
    # Key grammar (p2_repeats.flatten_run_metrics): <class>/P2@<threshold key>/<metric>/<pooled|mean|n_defined>.
    class_name, test_name, metric_name, segment = settings.representative_metric.split("/")
    assert test_name.startswith("P2@") and metric_name == "recall" and segment == "pooled"


def test_threshold_curve_points_parsed_and_grid_contains_p2_thresholds():
    """The committed point count parses, and its [min, max] grid contains every p2 threshold exactly."""
    import numpy as np
    section = _real_eval_section()
    settings = load_figure_settings(section)
    assert settings.threshold_curve_points == section["figures"]["threshold_curve_points"]
    grid = np.linspace(settings.threshold_curve_min, settings.threshold_curve_max, settings.threshold_curve_points)
    for p2_threshold in section["p2_thresholds"]:
        assert np.isclose(grid, p2_threshold).any()


def test_curve_range_settings_parsed():
    """The grid ends parse to the committed values."""
    section = _real_eval_section()
    settings = load_figure_settings(section)
    assert settings.threshold_curve_min == section["figures"]["threshold_curve_min"]
    assert settings.threshold_curve_max == section["figures"]["threshold_curve_max"]


def _set_figures_value(key, value):
    """Return a mutation that overwrites ``figures[key]``."""
    return lambda figures: figures.__setitem__(key, value)


def _delete_stock_profile(figures):
    figures["campaign_profiles"][SESSION_NAME].pop("stock")


def _set_hit_colour(colour):
    return lambda figures: figures["colours"].__setitem__("hit", colour)


@pytest.mark.parametrize("mutate_figures, error_match", [
    pytest.param(_delete_stock_profile, "campaign_profiles", id="arm-missing-from-profile-map"),
    pytest.param(_set_hit_colour([1, 2]), "colours.hit", id="colour-two-channels"),
    pytest.param(_set_hit_colour([1, 2, 256]), "colours.hit", id="colour-above-255"),
    pytest.param(_set_hit_colour([1, 2, -1]), "colours.hit", id="colour-negative"),
    pytest.param(_set_hit_colour([1, 2, 3, 4]), "colours.hit", id="colour-four-channels"),
    pytest.param(_set_figures_value("dpi", 0), "dpi", id="dpi-zero"),
    pytest.param(_set_figures_value("threshold_curve_points", 0), "threshold_curve_points", id="points-0"),
    pytest.param(_set_figures_value("threshold_curve_points", 1), "threshold_curve_points", id="points-1"),
    pytest.param(_set_figures_value("threshold_curve_points", -3), "threshold_curve_points", id="points-negative"),
    pytest.param(_set_figures_value("threshold_curve_points", 2.5), "threshold_curve_points", id="points-float"),
    pytest.param(_set_figures_value("threshold_curve_points", True), "threshold_curve_points", id="points-bool"),
    pytest.param(_set_figures_value("threshold_curve_points", None), "threshold_curve_points", id="points-none"),
    pytest.param(lambda figures: figures.pop("threshold_curve_points"), "threshold_curve_points",
                 id="points-missing"),
    pytest.param(_set_figures_value("threshold_curve_min", 0.95), "threshold_curve", id="curve-min-above-max"),
    pytest.param(_set_figures_value("threshold_curve_max", 0.1), "threshold_curve", id="curve-max-below-min"),
])
def test_invalid_figure_settings_rejected(mutate_figures, error_match):
    """Each synthetic bad input to load_figure_settings raises ValueError naming the offending entry."""
    section = copy.deepcopy(_real_eval_section())
    mutate_figures(section["figures"])
    with pytest.raises(ValueError, match=error_match):
        load_figure_settings(section)
