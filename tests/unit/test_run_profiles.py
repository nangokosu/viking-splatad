"""Tests of the pure profile -> job-variable helpers (src/viking_splatad/run/profiles.py).

Expected values are computed here from the stated unit definitions.
"""

import datetime
import json
import re
from pathlib import Path

import numpy as np
import pytest
import yaml

from tests.unit.test_run_split import run_script, write_renders, write_synthetic_dataset
from viking_splatad.dataset.run_split import build_run_split_with_cores, split_digest
from viking_splatad.eval.training_curves import count_eval_points, eval_interval_for_minimum_points
from viking_splatad.run import profiles as profile_helpers
from viking_splatad.splatad.viking_conversions import open_dataset_view

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run" / "splatad_run.sh"
FID_FLAG = "--pipeline.calc-fid-steps"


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


def test_every_profile_reaches_minimum_eval_points():
    """Each shipped profile declares an int minimum >= 50 and its derived interval really gives it."""
    submit_module = load_submit_module()
    for profile_name, profile_settings in submit_module.load_profiles_config()["profiles"].items():
        minimum_points = profile_settings["minimum_eval_points"]
        assert isinstance(minimum_points, int) and minimum_points >= 50, profile_name
        eval_interval = eval_interval_for_minimum_points(profile_settings["max_num_iterations"], minimum_points)
        assert count_eval_points(profile_settings["max_num_iterations"], eval_interval) >= minimum_points


def test_job_environment_exports_eval_cadence():
    """N = 30001, P = 50 -> k = 30000 // 50 = 600, exported next to the minimum."""
    submit_module = load_submit_module()
    profile_settings = {"max_num_iterations": 30001, "minimum_eval_points": 50, "steps_per_save": 1,
                        "seed": 1, "render_pose_source": "test", "render_downscale_factor": 1}
    minimum_points, eval_interval = submit_module.profile_eval_cadence(profile_settings)
    assert (minimum_points, eval_interval) == (50, 30000 // 50)
    job_environment = submit_module.build_job_environment(
        profile_settings, "s", "run", "a" * 40, Path("/code"), Path("/data"), Path("/runs"),
        minimum_eval_points=minimum_points, steps_per_eval_all_images=eval_interval)
    assert job_environment["STEPS_PER_EVAL_ALL_IMAGES"] == "600"
    assert job_environment["MINIMUM_EVAL_POINTS"] == "50"
    # Without the kwargs the variables are left out (the run script then refuses to start).
    bare_environment = build_example_job_environment(submit_module, profile_settings)
    assert "STEPS_PER_EVAL_ALL_IMAGES" not in bare_environment


@pytest.mark.parametrize("bad_profile_fields", [
    {},                                                       # minimum missing
    {"minimum_eval_points": True},                            # bool refused
    {"minimum_eval_points": "50"},                            # string refused
    {"minimum_eval_points": 50, "max_num_iterations": 40},    # N - 1 < P: T63 refuses
])
def test_profile_eval_cadence_refuses_missing_or_short(bad_profile_fields):
    """Missing, non-int or unreachable minimums raise ValueError instead of defaulting."""
    submit_module = load_submit_module()
    profile_settings = {"max_num_iterations": 30001, **bad_profile_fields}
    with pytest.raises(ValueError):
        submit_module.profile_eval_cadence(profile_settings)


def write_session(config_directory: Path, session_name: str, flag) -> None:
    """Write a minimal session config holding only splatad.add_missing_points."""
    config_directory.mkdir(parents=True, exist_ok=True)
    (config_directory / f"{session_name}.yaml").write_text(yaml.safe_dump({"splatad": {"add_missing_points": flag}}))


def write_manifest(intermediate_root: Path, dataset_name: str, session_name: str) -> Path:
    """Write a dataset directory whose manifest names ``session_name``; returns the directory."""
    dataset_dir = intermediate_root / dataset_name
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "manifest.json").write_text(json.dumps({"session": {"name": session_name}}))
    return dataset_dir


def test_flag_comes_from_the_session_named_in_the_manifest(tmp_path):
    """A dataset named differently from its session reads that session's flag."""
    submit_module = load_submit_module()
    write_session(tmp_path / "sessions", "may_short_grass", True)
    write_session(tmp_path / "sessions", "smoke_dataset", False)  # same name as the dataset: must be ignored
    write_manifest(tmp_path / "intermediate", "smoke_dataset", "may_short_grass")
    assert submit_module.session_add_missing_points("smoke_dataset", tmp_path / "intermediate", tmp_path / "sessions") is True


def test_flag_without_a_local_dataset_uses_the_dataset_name_as_session(tmp_path):
    """No manifest: the dataset name is the session name."""
    submit_module = load_submit_module()
    write_session(tmp_path / "sessions", "june_tall_grass", False)
    assert submit_module.session_add_missing_points("june_tall_grass", tmp_path / "intermediate", tmp_path / "sessions") is False


@pytest.mark.parametrize("bad_flag", [None, "true", 1])
def test_flag_must_be_a_yaml_boolean(tmp_path, bad_flag):
    """Missing, string or integer values are refused rather than coerced."""
    submit_module = load_submit_module()
    write_session(tmp_path / "sessions", "s", bad_flag)
    with pytest.raises(ValueError, match="add_missing_points"):
        submit_module.session_add_missing_points("s", tmp_path / "intermediate", tmp_path / "sessions")


def test_committed_sessions_enable_missing_points_consistently():
    """May and June (hence May, B and R runs) use the same value, and it is on (Phase B)."""
    submit_module = load_submit_module()
    flags = {
        session_name: submit_module.session_add_missing_points(
            session_name, PROJECT_ROOT / "no-such-dir", PROJECT_ROOT / "configs" / "sessions")
        for session_name in ("may_short_grass", "june_tall_grass")
    }
    assert flags == {"may_short_grass": True, "june_tall_grass": True}


def test_stage_refuses_a_dataset_without_sidecar_only_when_the_flag_is_set(tmp_path):
    """The flag needs lidar_no_return/; without the flag its absence is fine."""
    submit_module = load_submit_module()
    dataset_dir = write_manifest(tmp_path, "d", "s")
    submit_module.require_no_return_sidecar(dataset_dir, add_missing_points=False)
    with pytest.raises(FileNotFoundError, match="lidar_no_return"):
        submit_module.require_no_return_sidecar(dataset_dir, add_missing_points=True)
    (dataset_dir / "lidar_no_return").mkdir()
    submit_module.require_no_return_sidecar(dataset_dir, add_missing_points=True)


@pytest.mark.parametrize("flag", [True, False])
def test_job_environment_exports_the_flag_as_a_tyro_boolean(flag):
    """ADD_MISSING_POINTS is True/False, the spelling ns-train's {True,False} option accepts."""
    submit_module = load_submit_module()
    profile_settings = {"seed": 1, "max_num_iterations": 1, "steps_per_save": 1,
                        "render_pose_source": "test", "render_downscale_factor": 1}
    job_environment = submit_module.build_job_environment(
        profile_settings, "s", "run", "a" * 40, Path("/code"), Path("/data"), Path("/runs"),
        add_missing_points=flag)
    assert job_environment["ADD_MISSING_POINTS"] == str(flag)


def ns_train_command(run_script_text: str) -> str:
    """Return the ns-train invocation, joined across its backslash continuations.

    :param run_script_text: full text of splatad_run.sh.
    :return: the command from `ns-train splatad` up to its first line without a trailing backslash.
    """
    command_lines = []
    # Step 1: start at the ns-train line and collect lines while they continue with a backslash.
    for line in run_script_text[run_script_text.index("\nns-train splatad") + 1 :].splitlines():
        command_lines.append(line.rstrip("\\").strip())
        if not line.rstrip().endswith("\\"):
            break
    return " ".join(command_lines)


def parse_fid_steps(command: str) -> list[int]:
    """Parse the integer values passed to the FID flag (tyro takes a space-separated tuple).

    :param command: the joined ns-train command.
    :return: the FID steps, in order.
    """
    match = re.search(re.escape(FID_FLAG) + r"((?:\s+\d+)+)", command)
    assert match, f"{FID_FLAG} missing from ns-train"
    return [int(value) for value in match.group(1).split()]


def test_no_fid_step_is_reached_by_any_profile():
    """No FID step is a training step, so none is an eval step either, for every profile.

    The trainer runs steps 0..N-1 (range(max_num_iterations)), and the all-images eval runs at the
    multiples of k = (N - 1) // minimum_eval_points (T63) in 1..N-1. An FID step >= N is never reached.
    """
    fid_steps = parse_fid_steps(ns_train_command(RUN_SCRIPT_PATH.read_text()))
    profiles = yaml.safe_load((PROJECT_ROOT / "configs" / "profiles.yaml").read_text())["profiles"]
    for profile_name, profile in profiles.items():
        iteration_count = profile["max_num_iterations"]
        eval_interval = (iteration_count - 1) // profile["minimum_eval_points"]
        # Step 1: every eval step of this profile, from first principles.
        eval_steps = set(range(eval_interval, iteration_count, eval_interval))
        # Step 2: no FID step is a training step, hence none is an eval step.
        for fid_step in fid_steps:
            assert fid_step >= iteration_count, (profile_name, fid_step)
            assert fid_step not in eval_steps, (profile_name, fid_step)


# Train fraction from the manifest and profile split overrides (dataset_train_fraction,
# profile_split_fractions). Values of the synthetic session written by write_split_session are
# distinct from every profile value below, so each test can tell which source a result came from.
MANIFEST_TRAIN_FRACTION = 0.9
SESSION_BLOCK_COUNT = 2
SESSION_CORE_FRACTION = 0.1


def write_manifest_fraction(intermediate_root, dataset_name: str, train_fraction) -> None:
    """Write a dataset directory whose manifest holds only session.train_fraction."""
    dataset_dir = intermediate_root / dataset_name
    dataset_dir.mkdir(parents=True)
    (dataset_dir / "manifest.json").write_text(json.dumps({"session": {"train_fraction": train_fraction}}))


def test_train_fraction_comes_from_the_dataset_manifest(tmp_path):
    """The manifest's value is returned as a float, unchanged."""
    write_manifest_fraction(tmp_path, "smoke", 0.9)
    assert load_submit_module().dataset_train_fraction("smoke", tmp_path) == 0.9


@pytest.mark.parametrize("bad_fraction", [0, 1.5, -0.1, "0.9", True, None])
def test_train_fraction_outside_zero_one_or_not_a_number_is_refused(tmp_path, bad_fraction):
    """(0, 1] is the only meaningful range; strings, bools and null are refused rather than coerced."""
    write_manifest_fraction(tmp_path, "smoke", bad_fraction)
    with pytest.raises(ValueError, match="train_fraction"):
        load_submit_module().dataset_train_fraction("smoke", tmp_path)


def test_train_fraction_without_a_local_dataset_is_an_error(tmp_path):
    """submit must not guess the fraction when the dataset is not on this machine."""
    with pytest.raises(FileNotFoundError):
        load_submit_module().dataset_train_fraction("absent", tmp_path)


def write_split_session(tmp_path: Path) -> tuple:
    """A local dataset manifest plus its session config, as run_variant.py reads them.

    Args:
        tmp_path: pytest temporary directory.

    Returns:
        (intermediate root, session config directory); the dataset and session are both named "s".
    """
    intermediate_root, config_directory = tmp_path / "intermediate", tmp_path / "sessions"
    (intermediate_root / "s").mkdir(parents=True)
    (intermediate_root / "s" / "manifest.json").write_text(
        json.dumps({"session": {"name": "s", "train_fraction": MANIFEST_TRAIN_FRACTION}}))
    config_directory.mkdir()
    (config_directory / "s.yaml").write_text(yaml.safe_dump(
        {"split": {"test_block_count": SESSION_BLOCK_COUNT, "test_block_core_fraction": SESSION_CORE_FRACTION}}))
    return intermediate_root, config_directory


def test_profile_without_split_keys_uses_the_dataset_values(tmp_path):
    """No profile keys -> the manifest's fraction, no override, the session's core fraction."""
    intermediate_root, config_directory = write_split_session(tmp_path)
    assert load_submit_module().profile_split_fractions({}, "s", intermediate_root, config_directory) == (
        MANIFEST_TRAIN_FRACTION, None, SESSION_CORE_FRACTION)


def test_profile_split_keys_override_the_dataset_values(tmp_path):
    """Profile keys win; the profile's train fraction is also returned as the override."""
    intermediate_root, config_directory = write_split_session(tmp_path)
    profile_settings = {"train_fraction": 0.8, "test_block_core_fraction": 0.2}
    assert load_submit_module().profile_split_fractions(profile_settings, "s", intermediate_root,
                                                        config_directory) == (0.8, 0.8, 0.2)


def test_each_profile_split_key_overrides_on_its_own(tmp_path):
    """Setting only one key leaves the other at the dataset's value."""
    submit_module = load_submit_module()
    intermediate_root, config_directory = write_split_session(tmp_path)
    assert submit_module.profile_split_fractions({"test_block_core_fraction": 0.2}, "s", intermediate_root,
                                                 config_directory) == (MANIFEST_TRAIN_FRACTION, None, 0.2)
    assert submit_module.profile_split_fractions({"train_fraction": 0.8}, "s", intermediate_root,
                                                 config_directory) == (0.8, 0.8, SESSION_CORE_FRACTION)


@pytest.mark.parametrize("key", ["train_fraction", "test_block_core_fraction"])
@pytest.mark.parametrize("bad_value", [0, -0.2, 1.5, "0.8", True])
def test_bad_profile_split_values_are_refused(tmp_path, key, bad_value):
    """Only a real number in (0, 1] is accepted; strings and bools are not coerced."""
    intermediate_root, config_directory = write_split_session(tmp_path)
    with pytest.raises(ValueError, match=key):
        load_submit_module().profile_split_fractions({key: bad_value}, "s", intermediate_root, config_directory)


def test_profile_train_fraction_that_overlaps_the_blocks_is_refused(tmp_path):
    """K = 2 blocks stay apart only for f > 1/(K+1) = 1/3 (T60): exactly 1/3 is refused, above it passes."""
    submit_module = load_submit_module()
    intermediate_root, config_directory = write_split_session(tmp_path)
    overlap_limit = 1 / (SESSION_BLOCK_COUNT + 1)
    with pytest.raises(ValueError, match="1/\\(K\\+1\\)"):
        submit_module.profile_split_fractions({"train_fraction": overlap_limit}, "s", intermediate_root,
                                              config_directory)
    above_limit = (overlap_limit + 1) / 2
    assert submit_module.profile_split_fractions({"train_fraction": above_limit}, "s", intermediate_root,
                                                 config_directory)[0] == above_limit


def test_script_documents_a_run_whose_profile_overrode_the_train_fraction(tmp_path):
    """Manifest 0.9, profile 0.8: job_info, config.yml and the override agree -> exit 0, source "override"."""
    profile_train_fraction, block_count, core_fraction = 0.8, 2, 0.5
    dataset_dir = tmp_path / "data" / "synthetic"
    write_synthetic_dataset(dataset_dir, {("cam", "camera"): np.arange(31, dtype=np.float64),
                                          ("lidar", "lidar"): np.arange(30, dtype=np.float64) + 0.5},
                            MANIFEST_TRAIN_FRACTION)
    run_dir = tmp_path / "runs" / "run-o"
    run_dir.mkdir(parents=True)
    # job_info.txt as splatad_run.sh writes it for a profile override.
    (run_dir / "job_info.txt").write_text(
        "RUN_ID: run-o\nSESSION: synthetic\nGIT_SHA: abc\nTRAIN_SEED: 7\nRENDER_POSE_SOURCE: test\n"
        "DATASET_START_FRACTION: 0.0\nDATASET_END_FRACTION: 1.0\nADD_MISSING_POINTS: True\n"
        f"TRAIN_SPLIT_FRACTION: {profile_train_fraction!r}\nTEST_BLOCK_COUNT: {block_count}\n"
        f"TEST_BLOCK_CORE_FRACTION: {core_fraction!r}\n"
        f"TRAIN_SPLIT_FRACTION_OVERRIDE: {profile_train_fraction!r}\nlidar_render_elapsed_s: 9\n")
    # config.yml as nerfstudio saves it: both CLI values, before the dataparser runs.
    config_dir = run_dir / "train" / "synthetic" / "splatad" / "run-o"
    config_dir.mkdir(parents=True)
    (config_dir / "config.yml").write_text(
        f"  train_split_fraction: {profile_train_fraction}\n"
        f"  train_split_fraction_override: {profile_train_fraction}\n  max_eval_frames: null\n"
        f"  test_block_count: {block_count}\n  test_block_core_fraction: {core_fraction}\n")
    expected_frames, _, _, _ = build_run_split_with_cores(
        open_dataset_view(dataset_dir), 0.0, 1.0, profile_train_fraction, test_block_count=block_count,
        test_block_core_fraction=core_fraction)
    write_renders(run_dir, [frame for frame in expected_frames if frame.split == "test"])
    assert run_script(run_dir, dataset_dir) == 0
    record = json.loads((run_dir / "split.json").read_text())
    assert record["membership_sha256"] == split_digest(expected_frames)
    assert record["selection"]["train_fraction"] == profile_train_fraction
    assert record["selection"]["train_fraction_source"].startswith("override")
