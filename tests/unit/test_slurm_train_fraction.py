"""The real train fraction reaches config.yml, and only finished runs get a split record.

nerfstudio saves config.yml before the dataparser runs, so without --train-split-fraction it records
the class default (0.5) while the dataparser splits with the manifest's session.train_fraction.
run_variant.py reads that fraction from the dataset and splatad_run.sh passes it to viking-data.
scripts/09_extract_run_split.py runs only as the job's last step, after every render.
"""

from pathlib import Path
import json

import pytest

from tests.unit.test_run_profiles import PROJECT_ROOT, load_submit_module

RUN_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run" / "splatad_run.sh"
SPLIT_SCRIPT_CALL = 'python "$CODE_DIR/scripts/09_extract_run_split.py"'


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


def test_job_environment_exports_the_fraction_with_every_digit():
    """repr() keeps the float exact, so config.yml, job_info.txt and the manifest hold the same value."""
    submit_module = load_submit_module()
    profile_settings = {"seed": 1, "max_num_iterations": 1, "steps_per_save": 1,
                        "render_pose_source": "test", "render_downscale_factor": 1}
    # 1/3 has no short decimal form, so any rounding on the way would change the value.
    exact_fraction = 1 / 3
    job_environment = submit_module.build_job_environment(
        profile_settings, "s", "run", "a" * 40, Path("/code"), Path("/data"), Path("/runs"),
        train_split_fraction=exact_fraction)
    assert float(job_environment["TRAIN_SPLIT_FRACTION"]) == exact_fraction


def test_run_script_requires_records_and_passes_the_fraction():
    """Static check: required, written to job_info.txt, given to viking-data as --train-split-fraction."""
    run_script_text = RUN_SCRIPT_PATH.read_text()
    required_block = run_script_text[run_script_text.index("for required_variable in"):run_script_text.index("; do")]
    assert "TRAIN_SPLIT_FRACTION" in required_block
    job_info_block = run_script_text[run_script_text.index("for exported_variable in"):]
    assert "TRAIN_SPLIT_FRACTION" in job_info_block[:job_info_block.index("; do")]
    train_command = run_script_text[run_script_text.index("ns-train splatad"):run_script_text.index("TRAIN_END_SECONDS=")]
    assert '--train-split-fraction "$TRAIN_SPLIT_FRACTION"' in train_command


def test_run_script_writes_the_split_record_only_after_every_render():
    """Static check: script 09 runs once, after the lidar render and its elapsed time, before end_utc."""
    run_script_text = RUN_SCRIPT_PATH.read_text()
    assert run_script_text.count(SPLIT_SCRIPT_CALL) == 1
    split_position = run_script_text.index(SPLIT_SCRIPT_CALL)
    assert run_script_text.index("08_render_lidar_pointcloud.py") < split_position
    assert run_script_text.index('echo "lidar_render_elapsed_s:') < split_position
    assert split_position < run_script_text.index('echo "end_utc:')
