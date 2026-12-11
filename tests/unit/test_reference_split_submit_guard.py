"""Tests of the run-time reference split guard (viking_splatad.run.profiles).

The gates' dataset check (scripts/16) rebuilds the split with the session YAML values; the job uses the
profile's values where a profile overrides them. The guard compares the job's effective settings with the
session's committed record: a mismatch is refused unless a reason is given (firm, not locked).

Not a registered transform (no T-number). Expected values come from the session YAMLs and the committed
records, never from the code under test. Nothing touches git or the GPU.
"""

import json
from pathlib import Path
from typing import Dict

import pytest

from tests.unit.test_run_profiles import load_submit_module
from viking_splatad.config import load_session_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SESSION_CONFIG_DIRECTORY = PROJECT_ROOT / "configs" / "sessions"
COMMITTED_RECORD_PATHS = sorted((PROJECT_ROOT / "configs" / "reference_splits").glob("*.json"))
# Profile keys that change the split a job uses (window, train fraction, render fraction).
SPLIT_OVERRIDE_PROFILE_KEYS = ("window_start_seconds", "window_seconds", "train_fraction", "test_render_fraction")
# The example session of the guard tests: it has a committed record.
EXAMPLE_SESSION = "may_short_grass"
# Suffix of the camera-loss June profiles.
CAMERA_PROFILE_SUFFIX = "_cam"


def session_reference_settings(session: str) -> Dict[str, object]:
    """The settings a reference run of ``session`` uses: the session YAML's split, whole recording.

    Args:
        session: Session name (``configs/sessions/<session>.yaml``).

    Returns:
        Every key of ``RUN_REFERENCE_SPLIT_KEYS``.
    """
    split_section = load_session_config(SESSION_CONFIG_DIRECTORY / f"{session}.yaml")["split"]
    # Whole recording: a reference profile sets no window, so the dataset fractions span [0, 1].
    return {"dataset_start_fraction": 0.0, "dataset_end_fraction": 1.0,
            "train_fraction": split_section["train_fraction"], "test_split_method": split_section["method"],
            "test_render_fraction": split_section["test_render_fraction"]}


def write_record(reference_directory: Path, session: str, settings: Dict[str, object]) -> Path:
    """Write a minimal record (only ``settings`` is read by the guard).

    Args:
        reference_directory: Directory to write into (created).
        session: Session name (file stem).
        settings: The record's settings.

    Returns:
        The record path.
    """
    reference_directory.mkdir(parents=True, exist_ok=True)
    record_path = reference_directory / f"{session}.json"
    record_path.write_text(json.dumps({"settings": settings}))
    return record_path


def reference_profile_of_record(record: dict) -> str:
    """The profile of a record's source run, parsed from its run id.

    Args:
        record: A committed reference record.

    Returns:
        The profile: run ids are ``<session>-<profile>-<YYYYmmdd>-<HHMMSS>-<sha7>`` (build_run_id).
    """
    session = record["settings"]["session"]
    run_id = record["source"]["run_id"]
    # Drop "<session>-", then the three trailing dash fields (date, time, sha).
    return run_id[len(session) + 1:].rsplit("-", 3)[0]


def test_setting_differences_empty_when_every_key_agrees():
    """Identical settings -> no differences."""
    submit_module = load_submit_module()
    settings = session_reference_settings(EXAMPLE_SESSION)
    assert submit_module.reference_split_setting_differences(settings, dict(settings)) == []


@pytest.mark.parametrize("changed_key", ["dataset_start_fraction", "dataset_end_fraction", "train_fraction",
                                         "test_split_method", "test_render_fraction"])
def test_setting_differences_name_exactly_the_changed_key(changed_key):
    """Changing one key -> exactly one line, naming that key."""
    submit_module = load_submit_module()
    record_settings = session_reference_settings(EXAMPLE_SESSION)
    run_settings = {**record_settings, changed_key: "changed"}
    differences = submit_module.reference_split_setting_differences(record_settings, run_settings)
    assert len(differences) == 1 and differences[0].startswith(changed_key)


def test_guard_is_silent_for_a_session_without_a_record(tmp_path):
    """No record file -> nothing to compare, whatever the run settings."""
    submit_module = load_submit_module()
    run_settings = {**session_reference_settings(EXAMPLE_SESSION), "train_fraction": 0.5}
    submit_module.check_run_split_against_reference(EXAMPLE_SESSION, run_settings, None, tmp_path)


@pytest.mark.parametrize("reason", [None, "", "   "])
def test_guard_refuses_a_mismatch_without_a_real_reason(tmp_path, reason):
    """Mismatch and no (or a blank) reason -> GateFailure naming the key and the record."""
    submit_module = load_submit_module()
    record_settings = session_reference_settings(EXAMPLE_SESSION)
    record_path = write_record(tmp_path, EXAMPLE_SESSION, record_settings)
    run_settings = {**record_settings, "train_fraction": 0.8}
    with pytest.raises(submit_module.GateFailure) as failure_info:
        submit_module.check_run_split_against_reference(EXAMPLE_SESSION, run_settings, reason, tmp_path)
    assert "train_fraction" in str(failure_info.value) and str(record_path) in str(failure_info.value)


def test_guard_lets_a_mismatch_through_with_a_reason_and_warns(tmp_path, capsys):
    """Mismatch with a reason -> no exception; the warning names the reason and says not comparable."""
    submit_module = load_submit_module()
    record_settings = session_reference_settings(EXAMPLE_SESSION)
    write_record(tmp_path, EXAMPLE_SESSION, record_settings)
    run_settings = {**record_settings, "test_render_fraction": 0.5}
    submit_module.check_run_split_against_reference(EXAMPLE_SESSION, run_settings, "ablation of renders", tmp_path)
    printed_text = capsys.readouterr().out
    assert "ablation of renders" in printed_text and "NOT comparable" in printed_text


@pytest.mark.parametrize("record_path", COMMITTED_RECORD_PATHS, ids=lambda path: path.stem)
def test_committed_reference_profile_and_session_yaml_match_the_record(record_path):
    """Firm settings: each record's source profile overrides no split key, and its session YAML gives the record's values."""
    submit_module = load_submit_module()
    record = json.loads(record_path.read_text())
    profile = reference_profile_of_record(record)
    profiles = submit_module.load_profiles_config()["profiles"]
    # June's record names the lidar-only core profile, which configs/profiles.yaml no longer carries;
    # its camera-loss successor (same split keys) stands in.
    profile_settings = profiles[profile if profile in profiles else f"{profile}{CAMERA_PROFILE_SUFFIX}"]
    # The reference profile uses the session's own split (no override), so a collaborator's variant of it does too.
    assert [key for key in SPLIT_OVERRIDE_PROFILE_KEYS if key in profile_settings] == []
    # With no override the job's settings are the session YAML's; they must be the record's.
    expected_settings = session_reference_settings(record["settings"]["session"])
    assert submit_module.reference_split_setting_differences(record["settings"], expected_settings) == []


def test_may_and_june_both_have_committed_records():
    """The two Scene A sessions are both guarded."""
    assert {path.stem for path in COMMITTED_RECORD_PATHS} >= {"may_short_grass", "june_tall_grass"}
