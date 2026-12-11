"""Tests of the radar-variant method selection in the Slurm batch scripts.

`scripts/run/splatad_run.sh` picks, per TRAIN_METHOD, the model flags, the dataparser flags and
the NERFSTUDIO_METHOD_CONFIGS registration. The selection block (from `RADAR_MODEL_ARGS=()` up to the
`ns-train` line) is executed here in a bash subprocess with a controlled environment, so the
expected values come from the interface contract and not from grepping the script text.
"""

import shlex
import subprocess
from pathlib import Path
from typing import Dict, List, Optional

import pytest

from tests.unit.test_render_lidar_script import RUN_ID, RUN_ITERATIONS, run_splatad_script

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN_RUN_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "run" / "splatad_run.sh"

# Interface contract: method name -> (spec module, spec attribute). The registration string is the
# comma join of these three, in this order.
RADAR_METHOD_SPECS = {
    "splatad-radar-init": ("viking_splatad.splatad.radar_init_method", "RADAR_INIT_METHOD_SPEC"),
    "splatad-radar-init-lidar": (
        "viking_splatad.splatad.radar_init_lidar_method",
        "RADAR_INIT_LIDAR_METHOD_SPEC",
    ),
}
# Contract: which methods use the seeds and which use the opacity loss.
SEED_METHODS = ("splatad-radar-init", "splatad-radar-init-lidar")
LOSS_METHODS = ("splatad-radar-init-lidar",)
ALL_METHODS = ("splatad",) + tuple(RADAR_METHOD_SPECS)

SEED_FLAG_NAMES = {"--pipeline.model.radar-seed-opacity"}
LOSS_FLAG_NAMES = {
    "--pipeline.model.radar-lidar-loss-weight",
    "--pipeline.model.radar-lidar-gate-quantile",
    "--pipeline.model.radar-lidar-gate-chunk-size",
    "--pipeline.model.radar-lidar-auto-weight",
    "--pipeline.model.radar-lidar-diagnostics-path",
}

DATA_ROOT = "/data/root"
RUNS_ROOT = "/runs/root"
SESSION = "example_session"
RUN_DIR = f"{RUNS_ROOT}/example_run"
RELATIVE_INPUTS_DIR = "radar_inputs/example_profile"
SEED_OPACITY = "0.37"

# Field separator for the harness output (never appears in flag values).
OUTPUT_SEPARATOR = "\x1f"


def expected_registration_string() -> str:
    """Return the comma-joined NERFSTUDIO_METHOD_CONFIGS value the contract prescribes."""
    return ",".join(
        f"{method_name}={module_name}:{spec_attribute}"
        for method_name, (module_name, spec_attribute) in RADAR_METHOD_SPECS.items()
    )


def extract_selection_block() -> str:
    """Return splatad_run.sh text from `RADAR_MODEL_ARGS=()` up to (excluding) `ns-train`.

    Returns:
        The bash source of the method-selection logic.
    """
    script_lines = RUN_RUN_SCRIPT_PATH.read_text().splitlines()
    start_index = script_lines.index("RADAR_MODEL_ARGS=()")
    stop_index = next(
        line_index
        for line_index, line_text in enumerate(script_lines)
        if line_index > start_index and line_text.startswith("ns-train")
    )
    return "\n".join(script_lines[start_index:stop_index])


def run_selection(environment: Dict[str, str]) -> subprocess.CompletedProcess:
    """Run the selection block in bash with `environment` and print the resulting state.

    Args:
        environment: variables for the bash process (TRAIN_METHOD, RADAR_*, ...).

    Returns:
        The completed process; stdout holds MODEL/PARSER/CONFIGS records on success.
    """
    harness = "\n".join(
        [
            "set -euo pipefail",
            # The block appends to JOB_INFO; send it nowhere.
            "JOB_INFO=/dev/null",
            "TRAIN_LIDAR_ONLY=False",
            extract_selection_block(),
            f'for item in ${{RADAR_MODEL_ARGS[@]+"${{RADAR_MODEL_ARGS[@]}}"}}; do '
            f'printf "MODEL{OUTPUT_SEPARATOR}%s\\n" "$item"; done',
            f'for item in ${{RADAR_DATAPARSER_ARGS[@]+"${{RADAR_DATAPARSER_ARGS[@]}}"}}; do '
            f'printf "PARSER{OUTPUT_SEPARATOR}%s\\n" "$item"; done',
            f'printf "CONFIGS{OUTPUT_SEPARATOR}%s\\n" "${{NERFSTUDIO_METHOD_CONFIGS-__unset__}}"',
        ]
    )
    base_environment = {
        "PATH": "/usr/bin:/bin",
        "DATA_ROOT": DATA_ROOT,
        "RUNS_ROOT": RUNS_ROOT,
        "SESSION": SESSION,
        "RUN_DIR": RUN_DIR,
        # Read by the `export VIKING_DETERMINISTIC=1 PYTHONHASHSEED=...` line inside the block.
        "TRAIN_SEED": "7",
        "RADAR_LIDAR_LOSS_WEIGHT": "0.5",
        "RADAR_LIDAR_GATE_QUANTILE": "0.9",
        "RADAR_LIDAR_GATE_CHUNK_SIZE": "128",
    }
    base_environment.update(environment)
    return subprocess.run(
        ["bash", "-c", harness], env=base_environment, capture_output=True, text=True, check=False
    )


def parse_records(completed: subprocess.CompletedProcess) -> Dict[str, List[str]]:
    """Group the harness stdout by record kind (MODEL, PARSER, CONFIGS)."""
    assert completed.returncode == 0, completed.stderr
    grouped: Dict[str, List[str]] = {"MODEL": [], "PARSER": [], "CONFIGS": []}
    for output_line in completed.stdout.splitlines():
        record_kind, _, record_value = output_line.partition(OUTPUT_SEPARATOR)
        grouped[record_kind].append(record_value)
    return grouped


def method_environment(method_name: str, inputs_dir: Optional[str] = RELATIVE_INPUTS_DIR) -> Dict[str, str]:
    """Return the job environment for `method_name`, with seed variables only for seed methods."""
    environment = {"TRAIN_METHOD": method_name}
    if method_name != "splatad" and inputs_dir is not None:
        environment["RADAR_INPUTS_DIR"] = inputs_dir
    if method_name in SEED_METHODS:
        environment["RADAR_SEED_OPACITY"] = SEED_OPACITY
    return environment


def flag_names(argument_list: List[str]) -> set:
    """Return the `--flag` tokens of an argument list."""
    return {argument for argument in argument_list if argument.startswith("--")}


@pytest.mark.parametrize("method_name", ALL_METHODS)
def test_model_flags_follow_the_seed_and_loss_contract(method_name):
    """RADAR_MODEL_ARGS holds the seed flag for seed methods and the five loss flags for loss methods."""
    records = parse_records(run_selection(method_environment(method_name)))
    present_flags = flag_names(records["MODEL"])
    expected_flags = set()
    if method_name in SEED_METHODS:
        expected_flags |= SEED_FLAG_NAMES
    if method_name in LOSS_METHODS:
        expected_flags |= LOSS_FLAG_NAMES
    assert present_flags == expected_flags
    if method_name in SEED_METHODS:
        # The seed opacity value follows its flag.
        flag_position = records["MODEL"].index("--pipeline.model.radar-seed-opacity")
        assert records["MODEL"][flag_position + 1] == SEED_OPACITY


@pytest.mark.parametrize("method_name", ALL_METHODS)
def test_dataparser_flags_and_registration_follow_the_contract(method_name):
    """Radar methods pass --radar-inputs-dir and register all three specs; stock does neither."""
    records = parse_records(run_selection(method_environment(method_name)))
    if method_name == "splatad":
        assert records["PARSER"] == []
        assert records["CONFIGS"] == [""]
    else:
        assert records["PARSER"] == [
            "--radar-inputs-dir",
            f"{DATA_ROOT}/{SESSION}/{RELATIVE_INPUTS_DIR}",
        ]
        assert records["CONFIGS"] == [expected_registration_string()]


@pytest.mark.parametrize("method_name", SEED_METHODS)
def test_absolute_inputs_dir_is_passed_unchanged(method_name):
    """An absolute RADAR_INPUTS_DIR is not re-rooted under the session directory."""
    absolute_inputs_dir = "/elsewhere/radar_inputs/absolute_profile"
    records = parse_records(run_selection(method_environment(method_name, absolute_inputs_dir)))
    assert records["PARSER"] == ["--radar-inputs-dir", absolute_inputs_dir]


def test_unknown_method_exits_non_zero():
    """A TRAIN_METHOD outside the four known methods stops the job."""
    completed = run_selection({"TRAIN_METHOD": "splatad-radar-unknown"})
    assert completed.returncode != 0


@pytest.mark.parametrize("method_name", SEED_METHODS)
def test_seed_method_without_seed_opacity_follows_stock_initial_opacity(method_name):
    """Without RADAR_SEED_OPACITY a seed method runs and passes no seed-opacity flag.

    The model then uses stock SplatAD's own init_opacities for the seeds (user's decision
    2026-11-14); RADAR_SEED_OPACITY is only an optional override (its presence is covered by
    test_model_flags_follow_the_seed_and_loss_contract).
    """
    environment = method_environment(method_name)
    del environment["RADAR_SEED_OPACITY"]
    completed = run_selection(environment)
    assert completed.returncode == 0
    assert not flag_names(parse_records(completed)["MODEL"]) & SEED_FLAG_NAMES


@pytest.mark.parametrize("method_name", SEED_METHODS)
def test_seed_method_without_inputs_dir_exits_non_zero(method_name):
    """Seed methods require RADAR_INPUTS_DIR."""
    assert run_selection(method_environment(method_name, inputs_dir=None)).returncode != 0


def test_radar_job_uses_registered_method_directory_and_parser_local_seed_option(tmp_path):
    """Mocked jobs train and pass the same radar checkpoint to every output step."""
    training_method = "splatad-radar-init-lidar"
    train_dir = tmp_path / "runs" / RUN_ID / "train" / "may_short_grass" / training_method / RUN_ID
    checkpoint_dir = train_dir / "nerfstudio_models"
    checkpoint_dir.mkdir(parents=True)
    (train_dir / "config.yml").write_text("synthetic radar config")
    (checkpoint_dir / f"step-{RUN_ITERATIONS - 1:09d}.ckpt").write_text("")
    extra_environment = {
        "TRAIN_METHOD": training_method,
        "RADAR_INPUTS_DIR": "radar_inputs",
        "RADAR_LIDAR_LOSS_WEIGHT": "1",
        "RADAR_LIDAR_GATE_QUANTILE": "0.5",
        "RADAR_LIDAR_GATE_CHUNK_SIZE": "1",
    }
    completed, calls, job_info = run_splatad_script(tmp_path, extra_environment, "", True)
    assert completed.returncode == 0, completed.stderr
    assert "end_utc:" in job_info
    tokenized_calls = [shlex.split(call) for call in calls]
    train_calls = [arguments for arguments in tokenized_calls if arguments[0] == "ns-train"]
    assert len(train_calls) == 1
    train_arguments = train_calls[0]
    assert train_arguments[1] == training_method
    assert train_arguments.index("--radar-inputs-dir") > train_arguments.index("viking-data")
    seed_option_index = train_arguments.index("--radar-inputs-dir")
    assert train_arguments[seed_option_index + 1] == str(tmp_path / "data/may_short_grass/radar_inputs")
    assert "--pipeline.datamanager.dataparser.radar-inputs-dir" not in train_arguments
    # Both the render-config writer and lidar renderer must load this method's checkpoint config.
    for script_name, option_name in (
        ("12_prepare_rerender.py", "--train-config"),
        ("08_render_lidar_pointcloud.py", "--load-config"),
    ):
        arguments = next(arguments for arguments in tokenized_calls if any(script_name in token for token in arguments))
        assert arguments[arguments.index(option_name) + 1] == str(train_dir / "config.yml")
