"""Train one SplatAD variant (one profile on one session) on this CUDA machine.

Usage:
    python scripts/run_variant.py --session may_short_grass --profile may_scene_a_radar_init_loss \
        [--data-root data/intermediate] [--runs-root runs] [--max-num-iterations N] [--dry-run]

Run it inside the reference image (docker/Dockerfile.splatad, tag viking-splatad:cu118) or any
environment where ``ns-train`` works. It checks the local gates (SplatAD input contract, reference
split, radar anchor split), builds the job variables from configs/profiles.yaml and the session
config, then runs scripts/run/splatad_run.sh with them. ``--dry-run`` prints the variables as
KEY=VALUE lines and stops. ``--max-num-iterations`` replaces the profile's iteration count (a smoke
switch; the evaluation cadence is re-derived from it).

Everything is written to <runs-root>/<run_id>/ (job_info.txt, train/, renders/, overfitting/, ...).
"""

import argparse
import datetime
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Sequence

from viking_splatad.run.profiles import (
    INTERMEDIATE_DATA_ROOT,
    LEDGER_FILE_NAME,
    PROJECT_ROOT,
    REFERENCE_SPLIT_DIRECTORY,
    GateFailure,
    append_ledger_row,
    build_job_environment,
    build_run_id,
    check_run_split_against_reference,
    load_dataset_session_config,
    load_profiles_config,
    profile_eval_cadence,
    profile_radar_variant_options,
    profile_split_fractions,
    profile_test_render_fraction,
    profile_window_fractions,
    require_no_return_sidecar,
    require_radar_anchor_split_matches,
    session_add_missing_points,
    session_test_block_count,
    session_test_split_method,
)

RUN_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run" / "splatad_run.sh"
DEFAULT_RUNS_ROOT = PROJECT_ROOT / "runs"


def current_git_sha() -> str:
    """Full SHA of the checked-out commit (recorded in the run's job_info.txt and run id)."""
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True,
                          check=True).stdout.strip()


def run_script(script_name: str, arguments: Sequence[str], failure_message: str) -> None:
    """Run one of the repository's scripts with this Python; raise GateFailure when it exits nonzero.

    Args:
        script_name: File name under scripts/.
        arguments: Its command-line arguments.
        failure_message: The GateFailure text.
    """
    command = [sys.executable, str(PROJECT_ROOT / "scripts" / script_name), *arguments]
    if subprocess.run(command, cwd=PROJECT_ROOT, check=False).returncode != 0:
        raise GateFailure(failure_message)


def run_gates(session: str, profile: str, dataset_dir: Path, radar_inputs_dir: Optional[str]) -> None:
    """Run the local gates: SplatAD input contract, then the reference split of the session.

    Args:
        session: Dataset name (``dataset_dir.name``).
        profile: Profile name.
        dataset_dir: ``<data root>/<session>``.
        radar_inputs_dir: The radar artifact directory relative to the dataset (``radar_inputs/<anchor
            profile>``) for a radar profile, else None.

    Raises:
        GateFailure: On the first failing gate.
    """
    # Step 1: the contract; a radar profile also needs its painted anchor artifact to pass, checked
    # against the split of its anchor profile (scripts/06_validate_contract.py).
    contract_arguments = ["--dataset", str(dataset_dir)]
    if radar_inputs_dir is not None:
        contract_arguments += ["--radar-inputs-dir", str(dataset_dir / radar_inputs_dir), "--session", session,
                               "--profile", Path(radar_inputs_dir).name, "--require-seed-colours"]
    run_script("06_validate_contract.py", contract_arguments, f"contract validation failed for {dataset_dir}")
    # Step 2: a session with a committed reference record must reproduce it exactly; one without has nothing to check.
    if (REFERENCE_SPLIT_DIRECTORY / f"{session}.json").is_file():
        run_script("16_check_reference_split.py", ["--session", session, "--dataset-dir", str(dataset_dir)],
                   f"the split of {dataset_dir} differs from the reference split record "
                   f"configs/reference_splits/{session}.json (scripts/16_check_reference_split.py)")
    print("gates: PASS")


def main(argument_list: Optional[Sequence[str]] = None) -> int:
    """Check the gates, build the job variables, then print them (--dry-run) or run the job.

    Args:
        argument_list: Command-line arguments (default: sys.argv[1:]).

    Returns:
        0 for --dry-run (a real run replaces this process with the run script).

    Raises:
        GateFailure: If a gate fails or the run's split differs from the session's reference record.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--session", required=True, help="dataset name under --data-root (configs/sessions/<session>.yaml)")
    parser.add_argument("--profile", required=True, help="profile name in configs/profiles.yaml")
    parser.add_argument("--data-root", type=Path, default=INTERMEDIATE_DATA_ROOT,
                        help="directory holding <session>/ (default: data/intermediate)")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT,
                        help="directory receiving <run_id>/ (default: runs)")
    parser.add_argument("--max-num-iterations", type=int, default=None,
                        help="replace the profile's iteration count (smoke runs)")
    parser.add_argument("--dry-run", action="store_true", help="print the job variables and stop")
    arguments = parser.parse_args(argument_list)
    session, profile = arguments.session, arguments.profile
    data_root, runs_root = arguments.data_root.resolve(), arguments.runs_root.resolve()
    dataset_dir = data_root / session

    # Step 1: the profile (with the iteration override applied before the eval cadence is derived).
    config = load_profiles_config()
    if profile not in config["profiles"]:
        parser.error(f"unknown profile {profile!r}; known: {sorted(config['profiles'])}")
    profile_settings = dict(config["profiles"][profile])
    if arguments.max_num_iterations is not None:
        profile_settings["max_num_iterations"] = arguments.max_num_iterations
    config["profiles"][profile] = profile_settings

    # Step 2: radar profile: its split must equal its anchor profile's, and the artifact it reads must exist.
    _, session_config = load_dataset_session_config(session, data_root)
    radar_options = profile_radar_variant_options(config, session_config, profile)
    radar_inputs_dir = radar_options["inputs_dir"] if profile_settings.get("radar_variant") else None
    if radar_inputs_dir is not None:
        require_radar_anchor_split_matches(PROJECT_ROOT, dataset_dir, session, profile)
        if not (dataset_dir / radar_inputs_dir).is_dir():
            raise GateFailure(f"profile {profile!r} reads {dataset_dir / radar_inputs_dir}, which does not "
                              "exist; build it with scripts/07_build_radar_seeds.py")
    add_missing_points = session_add_missing_points(session, data_root)
    require_no_return_sidecar(dataset_dir, add_missing_points)

    # Step 3: every split and cadence value the job will use; the split must be the session's reference split.
    minimum_eval_points, steps_per_eval_all_images = profile_eval_cadence(profile_settings)
    train_fraction, train_fraction_override, core_fraction = profile_split_fractions(
        profile_settings, session, data_root)
    test_split_method = session_test_split_method(session, data_root)
    render_fraction = profile_test_render_fraction(profile_settings, session, data_root)
    dataset_start_fraction, dataset_end_fraction = profile_window_fractions(profile_settings, session, data_root)
    check_run_split_against_reference(session, {
        "dataset_start_fraction": dataset_start_fraction, "dataset_end_fraction": dataset_end_fraction,
        "train_fraction": train_fraction, "test_split_method": test_split_method,
        "test_render_fraction": render_fraction}, None)

    # Step 4: the data gates, then the job variables.
    run_gates(session, profile, dataset_dir, radar_inputs_dir)
    git_sha = current_git_sha()
    now_utc = datetime.datetime.now(datetime.timezone.utc)
    run_id = build_run_id(session, profile, git_sha, now_utc)
    job_environment = build_job_environment(
        profile_settings, session, run_id, git_sha, PROJECT_ROOT, data_root, runs_root,
        add_missing_points=add_missing_points, train_split_fraction=train_fraction,
        train_split_fraction_override=train_fraction_override,
        test_block_count=session_test_block_count(session, data_root), test_block_core_fraction=core_fraction,
        test_split_method=test_split_method, test_render_fraction=render_fraction,
        minimum_eval_points=minimum_eval_points, steps_per_eval_all_images=steps_per_eval_all_images,
        radar_lidar_options=radar_options)
    if arguments.dry_run:
        print("\n".join(f"{key}={value}" for key, value in job_environment.items()))
        return 0

    # Step 5: record the run, then replace this process with the run script (its exit code is the run's).
    append_ledger_row(runs_root / LEDGER_FILE_NAME, run_id, git_sha, session, profile, now_utc)
    print(f"starting run {run_id}; outputs {runs_root / run_id}", flush=True)
    os.execvpe("bash", ["bash", str(RUN_SCRIPT_PATH)], {**os.environ, **job_environment})


if __name__ == "__main__":
    sys.exit(main())
