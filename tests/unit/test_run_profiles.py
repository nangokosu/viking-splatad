"""Tests of the pure profile -> job-variable helpers (src/viking_splatad/run/profiles.py).

Expected values are computed here from the stated unit definitions.
"""

import datetime
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from viking_splatad.run import profiles as profile_helpers

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_submit_module():
    """The profile helpers module (the functions formerly in the Slurm submit script).

    Returns:
        The module.
    """
    return profile_helpers


def test_build_run_id_format():
    """<session>-<profile>-<UTC YYYYmmdd-HHMMSS>-<first 7 SHA chars>."""
    submit_module = load_submit_module()
    full_sha = "0123456789abcdef0123456789abcdef01234567"
    moment = datetime.datetime(2026, 10, 25, 13, 5, 9, tzinfo=datetime.timezone.utc)
    assert (submit_module.build_run_id("may_short_grass", "smoke", full_sha, moment)
            == f"may_short_grass-smoke-20261025-130509-{full_sha[:7]}")


def test_window_fractions_known_values_and_inverse():
    """f = s / D and (s + w) / D; mapping back with ADDataParser's formula recovers the window."""
    submit_module = load_submit_module()
    earliest_time, latest_time = 10.0, 210.0
    window_start_seconds, window_seconds = 50.0, 15.0
    start_fraction, end_fraction = submit_module.window_fractions(
        earliest_time, latest_time, window_start_seconds, window_seconds)
    duration = latest_time - earliest_time
    assert start_fraction == pytest.approx(window_start_seconds / duration)
    assert end_fraction == pytest.approx((window_start_seconds + window_seconds) / duration)
    # ADDataParser keeps [t0 + f_start * D, t0 + f_end * D]; that must be the requested window.
    assert earliest_time + start_fraction * duration == pytest.approx(earliest_time + window_start_seconds)
    assert earliest_time + end_fraction * duration == pytest.approx(
        earliest_time + window_start_seconds + window_seconds)


def test_window_fractions_rejects_windows_outside_the_recording():
    """A window past the end, of zero length, or starting before the recording is refused."""
    submit_module = load_submit_module()
    with pytest.raises(ValueError):
        submit_module.window_fractions(0.0, 100.0, 90.0, 20.0)
    with pytest.raises(ValueError):
        submit_module.window_fractions(0.0, 100.0, 10.0, 0.0)
    with pytest.raises(ValueError):
        submit_module.window_fractions(0.0, 100.0, -1.0, 5.0)


def test_dataset_time_span_covers_every_sensor_stream(tmp_path):
    """Span = min/max over all '<sensor>__times' arrays, ignoring pose arrays."""
    submit_module = load_submit_module()
    camera_times = np.array([1.5, 2.5, 3.5])
    lidar_times = np.array([1.0, 2.0, 4.0])
    np.savez(tmp_path / "poses.npz", cam__times=camera_times, lidar__times=lidar_times,
             cam__poses_world_sensor=np.zeros((3, 4, 4)))
    assert submit_module.dataset_time_span(tmp_path) == (
        min(camera_times.min(), lidar_times.min()), max(camera_times.max(), lidar_times.max()))


def test_whole_recording_when_profile_has_no_window():
    """Without window keys the job gets fractions 0 and 1 (no dataset files read)."""
    submit_module = load_submit_module()
    assert submit_module.profile_window_fractions({"max_num_iterations": 1}, "unused") == (0.0, 1.0)


def test_half_specified_window_is_a_clear_error():
    """Only one of the two window keys is a config error, reported by name."""
    submit_module = load_submit_module()
    with pytest.raises(ValueError, match="window_start_seconds"):
        submit_module.profile_window_fractions({"window_seconds": 15}, "unused")


def build_example_job_environment(submit_module, profile_settings):
    """Job environment for a profile without a time window (no dataset read).

    Args:
        submit_module: The profile helpers module.
        profile_settings: Profile mapping under test.

    Returns:
        The exported variable mapping.
    """
    return submit_module.build_job_environment(profile_settings, "s", "run", "a" * 40, Path("/code"), Path("/data"),
                                               Path("/runs"))


def test_job_environment_exports_the_profile_seed():
    """The profile's seed reaches the job verbatim as TRAIN_SEED (the run script's --machine.seed)."""
    submit_module = load_submit_module()
    # may_scene_a has no window, so no dataset is read; the seed path does not depend on it.
    core_profile = dict(submit_module.load_profiles_config()["profiles"]["may_scene_a"])
    job_environment = build_example_job_environment(submit_module, core_profile)
    assert job_environment["TRAIN_SEED"] == str(core_profile["seed"])


@pytest.mark.parametrize("bad_seed", [None, "42", 4.2, True])
def test_job_environment_requires_an_integer_seed(bad_seed):
    """Missing, string, float or bool seeds are refused rather than defaulted."""
    submit_module = load_submit_module()
    profile_settings = {"max_num_iterations": 1, "steps_per_save": 1, "render_pose_source": "test",
                        "render_downscale_factor": 1}
    if bad_seed is not None:
        profile_settings["seed"] = bad_seed
    with pytest.raises(ValueError, match="seed"):
        build_example_job_environment(submit_module, profile_settings)


def test_run_script_passes_seed_and_renders_lidar_for_the_same_poses():
    """Static check of splatad_run.sh: seed to ns-train, lidar render on the camera render's splits."""
    run_script_text = (PROJECT_ROOT / "scripts" / "run" / "splatad_run.sh").read_text()
    assert '--machine.seed "$TRAIN_SEED"' in run_script_text
    lidar_step_text = run_script_text[run_script_text.index('python "$CODE_DIR/scripts/08_render_lidar_pointcloud.py"'):]
    assert '--pose-source "$RENDER_POSE_SOURCE"' in lidar_step_text.split("\n\n")[0]
    assert '--dataset-dir "$DATA_ROOT/$SESSION"' in lidar_step_text.split("\n\n")[0]


def test_every_radar_profile_has_the_split_settings_of_its_anchor_profile(tmp_path):
    """The train-only rule: a radar profile reads its anchor's artifact, so both must split identically."""
    profiles = profile_helpers.load_profiles_config()["profiles"]
    radar_profiles = {name: settings for name, settings in profiles.items() if settings.get("radar_variant")}
    assert radar_profiles
    for profile_name, settings in radar_profiles.items():
        anchor_name = settings.get("radar_anchor_profile", profile_name)
        session_name = "may_short_grass" if profile_name.startswith("may_") else "june_tall_grass"
        dataset = tmp_path / session_name
        dataset.mkdir(exist_ok=True)
        session_train_fraction = yaml.safe_load(
            (PROJECT_ROOT / "configs" / "sessions" / f"{session_name}.yaml").read_text())["split"]["train_fraction"]
        (dataset / "manifest.json").write_text(json.dumps(
            {"session": {"name": session_name, "train_fraction": session_train_fraction}}))
        _, profile_split = profile_helpers.profile_radar_split_settings(PROJECT_ROOT, dataset, session_name, profile_name)
        _, anchor_split = profile_helpers.profile_radar_split_settings(PROJECT_ROOT, dataset, session_name, anchor_name)
        assert profile_split == anchor_split, profile_name
