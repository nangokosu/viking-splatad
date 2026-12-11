"""Tests of the framework-free parts of scripts/08_render_lidar_pointcloud.py (no nerfstudio needed).

Also: renders never paint points (SplatAD's paint_points caches every training image and sweep in RAM,
and ns-render builds the data manager twice, so a run was once OOM-killed; scripts/08 turns it off in its
config callback, ns-render through a config copy from scripts/12 write-run-config), and
scripts/run/splatad_run.sh run under bash with stand-ins for ns-train, ns-render, nvidia-smi and python.
"""

import importlib.util
import os
import shlex
import stat
import subprocess
import types
from pathlib import Path
from typing import Dict

import numpy as np
import pytest
import yaml

from tests.unit.test_run_profiles import RUN_SCRIPT_PATH
from viking_splatad.splatad.viking_conversions import load_lidar_sweep

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RENDER_LIDAR_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "08_render_lidar_pointcloud.py"


def load_render_lidar_module():
    """Import scripts/08_render_lidar_pointcloud.py (scripts/ is not a package).

    Returns:
        The loaded module.
    """
    module_spec = importlib.util.spec_from_file_location("render_lidar_pointcloud", RENDER_LIDAR_SCRIPT_PATH)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module


def test_pose_source_splits_like_ns_render():
    """'train+test' gives both splits in order; a single split gives one."""
    render_module = load_render_lidar_module()
    assert render_module.parse_pose_source("train+test") == ["train", "test"]
    assert render_module.parse_pose_source("test") == ["test"]


@pytest.mark.parametrize("bad_pose_source", ["val", "train+train", "train+val", ""])
def test_unsupported_or_repeated_splits_raise(bad_pose_source):
    """Only train and test exist in eval_setup(test_mode='test'); repeats would overwrite outputs."""
    render_module = load_render_lidar_module()
    with pytest.raises(ValueError):
        render_module.parse_pose_source(bad_pose_source)


def test_single_lidar_name_from_manifest():
    """The one sensor of kind 'lidar' is returned; cameras are ignored."""
    render_module = load_render_lidar_module()
    manifest = {"sensors": [{"name": "ids_camera", "kind": "camera"}, {"name": "ouster", "kind": "lidar"}]}
    assert render_module.single_lidar_sensor_name(manifest) == "ouster"


def test_two_lidars_in_manifest_raise():
    """Two lidar streams would make the single-stream time match ambiguous."""
    render_module = load_render_lidar_module()
    manifest = {"sensors": [{"name": "lidar_a", "kind": "lidar"}, {"name": "lidar_b", "kind": "lidar"}]}
    with pytest.raises(ValueError, match="exactly one lidar"):
        render_module.single_lidar_sensor_name(manifest)


def test_mean_metrics_average_each_key_over_its_own_scans():
    """Chamfer present in 1 of 2 scans: its mean is that one value; depth averages both (1+3)/2 = 2."""
    render_module = load_render_lidar_module()
    per_scan_metrics = {"a": {"depth_median_l2": 1.0, "chamfer_distance": 0.5},
                        "b": {"depth_median_l2": 3.0}}
    assert render_module.mean_metrics(per_scan_metrics) == {"chamfer_distance": 0.5, "depth_median_l2": 2.0}


def test_input_sweep_keeps_channel_column_as_last(tmp_path):
    """A 6-column sweep loads with all INPUT_SWEEP_COLUMNS, channel ids unchanged, so gt_points is [N, 6].

    Synthetic sweep: 4 points at ranges 1..4 m along x, channels 0..3. With the ego filters
    disabled (radius 0, zero box) every finite row survives, so the loaded array must equal the input.
    """
    render_module = load_render_lidar_module()
    point_count = 4
    column_count = len(render_module.INPUT_SWEEP_COLUMNS)
    channel_column_index = render_module.INPUT_SWEEP_COLUMNS.index("channel")
    sweep = np.zeros((point_count, column_count), dtype=np.float32)
    # Ranges 1..point_count m on +x; channel id = row number.
    sweep[:, 0] = np.arange(1, point_count + 1, dtype=np.float32)
    sweep[:, channel_column_index] = np.arange(point_count, dtype=np.float32)
    sweep_path = tmp_path / "000000_0.npy"
    np.save(sweep_path, sweep)
    loaded_sweep = load_lidar_sweep(sweep_path, min_lidar_radius=0.0)
    # The whole row, channel included, is kept untouched.
    np.testing.assert_array_equal(loaded_sweep, sweep)


class RecordingDataparserOutputs:
    """Stand-in for nerfstudio's DataparserOutputs: writes the same JSON keys as
    ``save_dataparser_transform`` (base_dataparser.py) from a known w2m and scale."""

    def __init__(self, dataparser_transform, dataparser_scale, time_offset):
        """Store the values the writer serialises.

        Args:
            dataparser_transform: (3, 4) w2m.
            dataparser_scale: Dataparser scale.
            time_offset: Dataparser time offset (s).
        """
        self.dataparser_transform = dataparser_transform
        self.dataparser_scale = dataparser_scale
        self.time_offset = time_offset

    def save_dataparser_transform(self, path):
        """Write ``{"transform", "scale", "time-offset"}`` to ``path``, as nerfstudio does.

        Args:
            path: Destination JSON path.
        """
        import json  # pylint: disable=import-outside-toplevel

        with open(path, "w", encoding="utf-8") as transforms_file:
            json.dump({"transform": self.dataparser_transform.tolist(), "scale": float(self.dataparser_scale),
                       "time-offset": self.time_offset}, transforms_file)


def test_dataparser_transforms_land_in_the_train_dir_script_10_reads(tmp_path):
    """08 writes dataparser_transforms.json next to config.yml, under the name 10 opens (job 222867 failed
    because ns-train never writes it for SplatAD), and the known w2m and scale survive the round trip."""
    import json  # pylint: disable=import-outside-toplevel

    render_module = load_render_lidar_module()
    export_spec = importlib.util.spec_from_file_location(
        "export_gaussians", PROJECT_ROOT / "scripts" / "10_export_gaussians.py")
    export_module = importlib.util.module_from_spec(export_spec)
    export_spec.loader.exec_module(export_module)
    # The two scripts must agree on the file name.
    assert render_module.DATAPARSER_TRANSFORMS_FILE_NAME == export_module.DATAPARSER_TRANSFORMS_FILE_NAME
    # A 90° yaw w2m with a shift, built from first principles: R = [[0,-1,0],[1,0,0],[0,0,1]], t = (2,-3,0.5).
    yaw_radians = np.pi / 2
    known_transform = np.array([[np.cos(yaw_radians), -np.sin(yaw_radians), 0.0, 2.0],
                                [np.sin(yaw_radians), np.cos(yaw_radians), 0.0, -3.0],
                                [0.0, 0.0, 1.0, 0.5]])
    train_dir = tmp_path / "train" / "session" / "splatad" / "run"
    train_dir.mkdir(parents=True)
    written_path = render_module.save_dataparser_transforms(
        RecordingDataparserOutputs(known_transform, 0.25, 12.5), train_dir)
    # 10 is called with --train-dir "$(dirname "$TRAIN_CONFIG")", i.e. config.yml's parent.
    assert written_path == train_dir / export_module.DATAPARSER_TRANSFORMS_FILE_NAME
    with open(written_path, encoding="utf-8") as transforms_file:
        saved_transforms = json.load(transforms_file)
    np.testing.assert_allclose(np.asarray(saved_transforms["transform"]), known_transform)
    assert saved_transforms["scale"] == 0.25


class RecordingStreamline:
    """Stand-in for nerfstudio's ``streamline_ad_config``: turns add_missing_points off, as render.py:1263 does."""

    def __init__(self):
        """Start with no recorded call."""
        self.call_count = 0

    def __call__(self, config):
        """Apply the nerfstudio edit that drops no-return rays, and count the call.

        Args:
            config: The config to edit in place.

        Returns:
            The same config.
        """
        self.call_count += 1
        if getattr(config.pipeline.datamanager.dataparser, "add_missing_points", None):
            config.pipeline.datamanager.dataparser.add_missing_points = False
        return config


def make_render_config(**dataparser_fields):
    """A config with only the attributes prepare_render_config touches.

    Args:
        **dataparser_fields: Dataparser attributes (e.g. add_missing_points, max_eval_frames).

    Returns:
        A nested SimpleNamespace shaped like config.pipeline.datamanager.dataparser.
    """
    from types import SimpleNamespace

    dataparser = SimpleNamespace(**dataparser_fields)
    return SimpleNamespace(pipeline=SimpleNamespace(datamanager=SimpleNamespace(dataparser=dataparser)))


@pytest.mark.parametrize("trained_add_missing_points", [True, False])
def test_render_config_keeps_the_trained_add_missing_points(trained_add_missing_points):
    """streamline_ad_config turns no-returns off; the render keeps whatever training used, and drops the eval cap."""
    render_module = load_render_lidar_module()
    streamline = RecordingStreamline()
    config = make_render_config(add_missing_points=trained_add_missing_points, max_eval_frames=7)
    edited_config = render_module.prepare_render_config(config, streamline)
    dataparser = edited_config.pipeline.datamanager.dataparser
    assert streamline.call_count == 1
    assert dataparser.add_missing_points is trained_add_missing_points
    assert dataparser.max_eval_frames is None


def test_render_config_without_the_flag_stays_without_it():
    """A dataparser with no add_missing_points field does not gain one."""
    render_module = load_render_lidar_module()
    config = make_render_config(max_eval_frames=7)
    edited_config = render_module.prepare_render_config(config, RecordingStreamline())
    assert not hasattr(edited_config.pipeline.datamanager.dataparser, "add_missing_points")


def test_ray_return_masks_separate_returns_no_returns_and_empty_cells():
    """Depths 0 (empty), 5 (return), threshold (return, inclusive), 2*threshold (no-return).

    Expected masks from the definitions: raster_did_return = 0 < depth <= threshold, and
    pred_points_did_return = that mask at the kept rays, in flattened raster order.
    """
    render_module = load_render_lidar_module()
    distance_threshold = 1e3
    near_return_depth = distance_threshold / 200.0
    no_return_depth = 2.0 * distance_threshold
    # Raster [C=1, H=2, W=3].
    raster_depth = np.array([[[0.0, near_return_depth, distance_threshold],
                              [no_return_depth, near_return_depth, 0.0]]])
    expected_raster_did_return = np.array([[[False, True, True], [False, True, False]]])
    # Keep every non-empty ray except the second near return (index 4), as a ray-drop gate might.
    kept_ray_mask = np.array([False, True, True, True, False, False])
    raster_did_return, pred_points_did_return = render_module.ray_return_masks(
        raster_depth, distance_threshold, kept_ray_mask
    )
    np.testing.assert_array_equal(raster_did_return, expected_raster_did_return)
    np.testing.assert_array_equal(pred_points_did_return,
                                  expected_raster_did_return.reshape(-1)[kept_ray_mask])
    np.testing.assert_array_equal(pred_points_did_return, [True, True, False])


PREPARE_RERENDER_SCRIPT_PATH = PROJECT_ROOT / "scripts" / "12_prepare_rerender.py"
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
