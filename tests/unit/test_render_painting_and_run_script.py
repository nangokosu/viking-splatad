"""Renders never paint points, and the run script's control flow under stand-in tools.

Painting (SplatAD's FullImageLidarDatamanager.paint_points, run in its constructor) caches every
training image and sweep in RAM; ns-render builds the data manager twice, so a run once held the
training set twice and was OOM-killed. Renders turn it off: scripts/08 in its config callback,
ns-render through a config copy (scripts/12 write-run-config).

Covered here: the config edits, and scripts/run/splatad_run.sh run under bash with stand-ins for
ns-train, ns-render, nvidia-smi and python.
"""

import importlib.util
import os
import shlex
import stat
import subprocess
import types
from pathlib import Path
from typing import Dict

import yaml

from tests.unit.test_render_lidar_script import RecordingStreamline, load_render_lidar_module
from tests.unit.test_slurm_train_fraction import RUN_SCRIPT_PATH

PREPARE_RERENDER_SCRIPT_PATH = Path(__file__).resolve().parents[2] / "scripts" / "12_prepare_rerender.py"
RUN_ID = "may_short_grass-may_scene_a-20261026-120000-abcdef1"
TRAIN_SHA = "abcdef1" + "0" * 33
# 5 iterations: the final checkpoint is step 4 (max_num_iterations - 1).
RUN_ITERATIONS = 5


def run_exports(data_root: Path, runs_root: Path, code_root: Path) -> Dict[str, str]:
    """The variables scripts/run_variant.py exports (every one splatad_run.sh requires)."""
    return {"RUN_ID": RUN_ID, "SESSION": "may_short_grass", "DATA_ROOT": str(data_root), "RUNS_ROOT": str(runs_root),
            "GIT_SHA": TRAIN_SHA, "CODE_DIR": str(code_root),
            "MAX_NUM_ITERATIONS": str(RUN_ITERATIONS), "STEPS_PER_SAVE": "1", "TRAIN_SEED": "42",
            "RENDER_POSE_SOURCE": "test", "RENDER_DOWNSCALE_FACTOR": "1", "DATASET_START_FRACTION": "0.0",
            "DATASET_END_FRACTION": "1.0", "ADD_MISSING_POINTS": "True", "TRAIN_SPLIT_FRACTION": "0.9",
            "TEST_BLOCK_COUNT": "2", "TEST_BLOCK_CORE_FRACTION": "0.1", "MINIMUM_EVAL_POINTS": "2",
            "STEPS_PER_EVAL_ALL_IMAGES": "2"}


# ---- point painting off for renders ---------------------------------------------------------------

def load_prepare_rerender_module():
    """Import scripts/12_prepare_rerender.py as a module (its name starts with a digit)."""
    module_spec = importlib.util.spec_from_file_location("prepare_rerender", PREPARE_RERENDER_SCRIPT_PATH)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def _trainer_config_with_painting() -> types.SimpleNamespace:
    """Object shaped like a SplatAD config.yml: painting on, plus fields that must survive."""
    dataparser = types.SimpleNamespace(test_block_count=2, test_block_core_fraction=0.1)
    datamanager = types.SimpleNamespace(paint_points=True, paint_points_topk=2, dataparser=dataparser)
    return types.SimpleNamespace(output_dir=Path("/w/stage/runs/r/train"), timestamp="r",
                                 pipeline=types.SimpleNamespace(datamanager=datamanager))


def test_disable_point_painting_turns_it_off_and_leaves_other_managers_alone():
    """paint_points True -> False; a data manager without the field does not gain one."""
    prepare_module = load_prepare_rerender_module()
    painted_config = prepare_module.disable_point_painting(_trainer_config_with_painting())
    assert painted_config.pipeline.datamanager.paint_points is False
    assert painted_config.pipeline.datamanager.paint_points_topk == 2
    plain_config = types.SimpleNamespace(pipeline=types.SimpleNamespace(datamanager=types.SimpleNamespace()))
    assert not hasattr(prepare_module.disable_point_painting(plain_config).pipeline.datamanager, "paint_points")


def test_write_run_config_turns_painting_off_and_keeps_everything_else(tmp_path):
    """The copy differs from the run's config.yml only in paint_points; the original is never edited."""
    prepare_module = load_prepare_rerender_module()
    train_config_path = tmp_path / "config.yml"
    train_config_path.write_text(yaml.dump(_trainer_config_with_painting()))
    original_text = train_config_path.read_text()
    output_path = tmp_path / "render_config" / "config.yml"
    assert prepare_module.main(["write-run-config", "--train-config", str(train_config_path),
                                "--output", str(output_path)]) == 0
    render_config = yaml.load(output_path.read_text(), Loader=yaml.Loader)
    expected_config = yaml.load(original_text, Loader=yaml.Loader)
    expected_config.pipeline.datamanager.paint_points = False
    assert yaml.dump(render_config) == yaml.dump(expected_config)
    assert train_config_path.read_text() == original_text


def test_lidar_render_config_turns_painting_off():
    """scripts/08's eval_setup callback turns painting off (and still drops the eval cap)."""
    config = _trainer_config_with_painting()
    config.pipeline.datamanager.dataparser.max_eval_frames = 7
    edited_config = load_render_lidar_module().prepare_render_config(config, RecordingStreamline())
    assert edited_config.pipeline.datamanager.paint_points is False
    assert edited_config.pipeline.datamanager.dataparser.max_eval_frames is None


# ---- splatad_run.sh run under bash with stand-in tools -----------------------------------------

# Stand-ins: each logs its name and arguments to $CALL_LOG. The python stand-in answers the GPU
# check, and writes the config copy for scripts/12 write-run-config, as the real tools would.
LOGGING_STAND_IN = '#!/bin/bash\necho "$(basename "$0") $*" >> "$CALL_LOG"\n'
PYTHON_STAND_IN = LOGGING_STAND_IN + """\
if [ "$1" = "-c" ]; then echo "gpu_check: stand-in"; exit 0; fi
if [ "${2:-}" = "write-run-config" ]; then
  mkdir -p "$(dirname "$6")"; echo "stand-in config" > "$6"
fi
exit 0
"""


def _write_executable(path: Path, text: str) -> None:
    """Write a script and make it executable."""
    path.write_text(text)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)


def run_splatad_script(tmp_path: Path, extra_environment: Dict[str, str], job_info_text: str,
                       checkpoint_exists: bool) -> tuple:
    """Run splatad_run.sh with stand-in tools in a temporary runs root.

    Args:
        tmp_path: pytest temporary directory.
        extra_environment: Variables on top of run_exports() (e.g. the train fraction override).
        job_info_text: The run's job_info.txt before the job ("" = none).
        checkpoint_exists: Whether the final checkpoint step-(N-1) is on disk.

    Returns:
        (completed process, list of logged tool calls, job_info.txt text after the job).
    """
    # Step 1: data root, run dir, the run's config.yml (and checkpoint).
    runs_root = tmp_path / "runs"
    environment = dict(run_exports(tmp_path / "data", runs_root, tmp_path / "code"), **extra_environment)
    run_dir = runs_root / RUN_ID
    train_dir = run_dir / "train" / "may_short_grass" / "splatad" / RUN_ID
    (train_dir / "nerfstudio_models").mkdir(parents=True)
    (train_dir / "config.yml").write_text("stand-in")
    if checkpoint_exists:
        (train_dir / "nerfstudio_models" / f"step-{RUN_ITERATIONS - 1:09d}.ckpt").write_text("")
    if job_info_text:
        (run_dir / "job_info.txt").write_text(job_info_text)
    # Step 2: stand-in tools on PATH.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool_name in ("ns-train", "ns-render", "nvidia-smi"):
        _write_executable(bin_dir / tool_name, LOGGING_STAND_IN)
    _write_executable(bin_dir / "python", PYTHON_STAND_IN)
    # Step 3: run it, with only PATH and HOME inherited; the stand-ins lead PATH, since the job_info.txt
    # header calls nvidia-smi.
    call_log = tmp_path / "calls.log"
    process_environment = dict(environment, PATH=f"{bin_dir}:{os.environ['PATH']}", HOME=str(tmp_path),
                               CALL_LOG=str(call_log))
    completed = subprocess.run(["bash", str(RUN_SCRIPT_PATH)], env=process_environment, capture_output=True, text=True)
    calls = call_log.read_text().splitlines() if call_log.exists() else []
    job_info_path = run_dir / "job_info.txt"
    return completed, calls, job_info_path.read_text() if job_info_path.exists() else ""


def test_run_script_normal_run_trains_with_the_override_and_renders_without_painting(tmp_path):
    """job_info.txt is written fresh, ns-train gets --train-split-fraction-override, ns-render the copy."""
    completed, calls, job_info_text = run_splatad_script(
        tmp_path, {"TRAIN_SPLIT_FRACTION": "0.8", "TRAIN_SPLIT_FRACTION_OVERRIDE": "0.8"}, "stale: old\n", True)
    assert completed.returncode == 0, completed.stderr
    train_calls = [shlex.split(call) for call in calls if call.startswith("ns-train ")]
    assert len(train_calls) == 1
    train_arguments = train_calls[0]
    override_value = train_arguments[train_arguments.index("--train-split-fraction-override") + 1]
    assert override_value == "0.8"
    assert train_arguments.index("viking-data") < train_arguments.index("--train-split-fraction-override")
    assert "stale: old" not in job_info_text
    assert "TRAIN_SPLIT_FRACTION_OVERRIDE: 0.8" in job_info_text
    render_call = next(shlex.split(call) for call in calls if call.startswith("ns-render "))
    assert render_call[render_call.index("--load-config") + 1].endswith("/render_config/config.yml")
    # scripts/08 still loads the run's own config.yml, so dataparser_transforms.json lands where scripts/10 reads it.
    lidar_call = next(shlex.split(call) for call in calls if "08_render_lidar_pointcloud.py" in call)
    assert lidar_call[lidar_call.index("--load-config") + 1].endswith(f"/splatad/{RUN_ID}/config.yml")


def test_run_script_normal_run_without_override_passes_no_override_flag(tmp_path):
    """No TRAIN_SPLIT_FRACTION_OVERRIDE: the flag is absent, and job_info.txt has no override line."""
    completed, calls, job_info_text = run_splatad_script(tmp_path, {}, "", True)
    assert completed.returncode == 0, completed.stderr
    train_call = next(call for call in calls if call.startswith("ns-train "))
    assert "--train-split-fraction-override" not in train_call
    assert "TRAIN_SPLIT_FRACTION_OVERRIDE" not in job_info_text
