"""Pure profile -> job-variable functions of a SplatAD run (moved from the former Slurm submit script).

A run is one profile (configs/profiles.yaml) on one session (configs/sessions/<session>.yaml, its dataset
under data/intermediate/<session>). These functions resolve the split, evaluation cadence and radar
variant of that pair and build the environment variables that scripts/run/splatad_run.sh reads.
"""

import datetime
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

# Project root = three levels above this file (src/viking_splatad/run/profiles.py).
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILES_CONFIG_PATH = PROJECT_ROOT / "configs" / "profiles.yaml"
# Local datasets (one directory per dataset name) and the session configs they were extracted with.
INTERMEDIATE_DATA_ROOT = PROJECT_ROOT / "data" / "intermediate"
SESSION_CONFIG_DIRECTORY = PROJECT_ROOT / "configs" / "sessions"
# Committed reference train/test/guard split records, one per session that has a reference run.
REFERENCE_SPLIT_DIRECTORY = PROJECT_ROOT / "configs" / "reference_splits"
# Record settings a run must match (the job-side subset of REFERENCE_SETTINGS_KEYS in
# viking_splatad.dataset.reference_split; session and chunk_files are checked by scripts/16).
RUN_REFERENCE_SPLIT_KEYS = ("dataset_start_fraction", "dataset_end_fraction", "train_fraction",
                            "test_split_method", "test_render_fraction")
# Directory of the per-sweep no-return files inside a dataset (dataset/writer.py NO_RETURN_DIRECTORY).
NO_RETURN_DIRECTORY_NAME = "lidar_no_return"
# Length of the abbreviated git SHA embedded in run ids (git's conventional short-SHA length).
SHORT_SHA_LENGTH = 7
# UTC timestamp format embedded in run ids (sortable, filesystem-safe).
RUN_TIMESTAMP_FORMAT = "%Y%m%d-%H%M%S"
# A run id is one path component (build_run_id: session-profile-timestamp-sha).
RUN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
# Ledger file of started runs, in the runs root (runs/ is git-ignored): the analysis scripts (19, 20, 26) read each
# run's profile from it.
LEDGER_FILE_NAME = "submitted.tsv"
LEDGER_COLUMNS = ("run_id", "job_id", "git_sha", "session", "profile", "submitted_utc")
# job_id of a run started directly by scripts/run_variant.py: there is no scheduler job.
LOCAL_RUN_JOB_ID = "local"
# split.method values (dataset/run_split.py TEST_SPLIT_METHODS): T60 contiguous middle blocks, or T71
# instants shared by every sensor.
MIDDLE_BLOCKS_SPLIT_METHOD = "middle_blocks"
SHARED_INTERLEAVED_SPLIT_METHOD = "shared_interleaved"
TEST_SPLIT_METHODS = (MIDDLE_BLOCKS_SPLIT_METHOD, SHARED_INTERLEAVED_SPLIT_METHOD)
# T72 render fraction meaning "render every held-out frame" (run_split.py WHOLE_TEST_RENDER_FRACTION).
WHOLE_TEST_RENDER_FRACTION = 1.0

# Run-profile ``radar_variant`` values and the training method each selects.


# Run-profile ``radar_variant`` values and the training method each selects.
RADAR_VARIANT_INIT = "init"
RADAR_VARIANT_INIT_LOSS = "init_loss"
RADAR_VARIANT_METHODS = {RADAR_VARIANT_INIT: "splatad-radar-init",
                         RADAR_VARIANT_INIT_LOSS: "splatad-radar-init-lidar"}
# Methods that append radar seed Gaussians (read RADAR_SEED_OPACITY) and methods with the opacity loss
# (write RADAR_DIAGNOSTICS_PATH).
SEED_METHODS = frozenset({"splatad-radar-init", "splatad-radar-init-lidar"})
LOSS_METHODS = frozenset({"splatad-radar-init-lidar"})
# Session ``splatad:`` keys that moved to the run profile; a session still setting them is stale.
STALE_SESSION_RADAR_KEYS = ("method", "radar_inputs_dir")
# Defaults of the gate settings when a session omits them (matching the dataparser/model defaults).
DEFAULT_RADAR_GATE_QUANTILE = 0.95
DEFAULT_RADAR_GATE_CHUNK_SIZE = 4096
# Directory (inside a dataset) holding one radar anchor artifact per anchor profile.
RADAR_INPUTS_DIRECTORY_NAME = "radar_inputs"


class GateFailure(RuntimeError):
    """Raised when a pre-submission gate (tests, contract, clean tree) fails."""


def load_profiles_config(config_path: Path = DEFAULT_PROFILES_CONFIG_PATH) -> Dict[str, Any]:
    """Load configs/profiles.yaml.

    Args:
        config_path: Path of the profiles YAML.

    Returns:
        The parsed mapping.

    Raises:
        ValueError: If the top level is not a mapping or has no ``profiles`` key.
    """
    config = yaml.safe_load(Path(config_path).read_text())
    if not isinstance(config, dict) or "profiles" not in config:
        raise ValueError(f"{config_path}: top level must be a mapping with a 'profiles' key")
    return config


def build_run_id(session: str, profile: str, git_sha: str, now_utc: datetime.datetime) -> str:
    """Build the run id ``<session>-<profile>-<YYYYmmdd-HHMMSS>-<sha7>``.

    Args:
        session: Session (dataset) name.
        profile: Profile name from the config.
        git_sha: Full commit SHA of the code being run.
        now_utc: Submission time (UTC).

    Returns:
        The run id string.
    """
    return f"{session}-{profile}-{now_utc.strftime(RUN_TIMESTAMP_FORMAT)}-{git_sha[:SHORT_SHA_LENGTH]}"


def dataset_time_span(session_dir: Path) -> Tuple[float, float]:
    """Earliest and latest timestamp over every sensor stream of an intermediate dataset.

    These are the bounds ADDataParser._filter_based_on_time measures its fractions against
    (``min``/``max`` of all camera and lidar times).

    Args:
        session_dir: ``data/intermediate/<session>`` (holds ``poses.npz``).

    Returns:
        (earliest, latest) in seconds.

    Raises:
        ValueError: If ``poses.npz`` has no ``*__times`` arrays.
    """
    with np.load(session_dir / "poses.npz") as poses:
        time_arrays = [poses[key_name] for key_name in poses.files if key_name.endswith("__times")]
    if not time_arrays:
        raise ValueError(f"{session_dir}/poses.npz has no '<sensor>__times' arrays")
    return (float(min(times.min() for times in time_arrays)),
            float(max(times.max() for times in time_arrays)))


def window_fractions(earliest_time: float, latest_time: float, window_start_seconds: float,
                     window_seconds: float) -> Tuple[float, float]:
    """Convert a time window into the dataparser's dataset start/end fractions.

    ADDataParser keeps data with times in [t0 + f_start*D, t0 + f_end*D], where t0 is the
    earliest and D = latest - earliest the full span. Solving for the window
    [t0 + s, t0 + s + w] gives f_start = s / D and f_end = (s + w) / D.

    Args:
        earliest_time: Earliest sensor time [s].
        latest_time: Latest sensor time [s].
        window_start_seconds: Window start s, measured from the earliest time.
        window_seconds: Window length w.

    Returns:
        (start_fraction, end_fraction), both in [0, 1], start < end.

    Raises:
        ValueError: If the window is empty or not inside the recording.
    """
    duration = latest_time - earliest_time
    if duration <= 0 or window_seconds <= 0 or window_start_seconds < 0:
        raise ValueError("window and recording must have positive length and a non-negative start")
    if window_start_seconds + window_seconds > duration:
        raise ValueError(f"window [{window_start_seconds}, {window_start_seconds + window_seconds}] s "
                         f"exceeds the {duration:.2f} s recording")
    return window_start_seconds / duration, (window_start_seconds + window_seconds) / duration


def profile_window_fractions(profile_settings: Dict[str, Any], session: str,
                             intermediate_root: Path = INTERMEDIATE_DATA_ROOT) -> Tuple[float, float]:
    """Dataset fractions for a profile: its time window if set, else the whole recording.

    Args:
        profile_settings: ``profiles.<name>`` mapping (optional ``window_start_seconds`` and
            ``window_seconds``, both or neither).
        session: Dataset name under ``intermediate_root`` (its timestamps define the span).
        intermediate_root: Directory holding the local datasets.

    Returns:
        (start_fraction, end_fraction).
    """
    window_keys_present = ["window_start_seconds" in profile_settings, "window_seconds" in profile_settings]
    if not any(window_keys_present):
        return 0.0, 1.0
    # Half a window is a config mistake; say so instead of failing later with a KeyError.
    if not all(window_keys_present):
        raise ValueError("profile sets only one of window_start_seconds / window_seconds; set both or neither")
    earliest_time, latest_time = dataset_time_span(Path(intermediate_root) / session)
    return window_fractions(earliest_time, latest_time, float(profile_settings["window_start_seconds"]),
                            float(profile_settings["window_seconds"]))


def load_dataset_session_config(session: str, intermediate_root: Path = INTERMEDIATE_DATA_ROOT,
                                session_config_directory: Path = SESSION_CONFIG_DIRECTORY) -> Tuple[str, Dict[str, Any]]:
    """The session config a dataset was extracted with, and that session's name.

    The session name comes from the dataset's ``manifest.json`` (a dataset directory may be named
    differently, e.g. ``may_chunks0_1_smoke`` was extracted with ``may_short_grass``). Without a
    local manifest the dataset name itself is taken as the session name.

    Args:
        session: Dataset name under ``intermediate_root``.
        intermediate_root: Directory holding the local datasets.
        session_config_directory: Directory holding ``<session name>.yaml``.

    Returns:
        (session name, parsed session config).

    Raises:
        FileNotFoundError: If the session config does not exist.
    """
    manifest_path = Path(intermediate_root) / session / "manifest.json"
    session_name = json.loads(manifest_path.read_text())["session"]["name"] if manifest_path.is_file() else session
    session_config = yaml.safe_load((Path(session_config_directory) / f"{session_name}.yaml").read_text())
    return session_name, session_config


def is_unit_interval_fraction(value: Any) -> bool:
    """Whether ``value`` is a real YAML/JSON number in (0, 1].

    Args:
        value: The parsed config or manifest value.

    Returns:
        True iff ``value`` is an int or float (bool refused: it is an int subclass, so ``true``
        would otherwise pass as 1) with 0 < value <= 1.
    """
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value <= 1


def session_test_block_count(session: str, intermediate_root: Path = INTERMEDIATE_DATA_ROOT,
                             session_config_directory: Path = SESSION_CONFIG_DIRECTORY) -> int:
    """``split.test_block_count`` of the session config a dataset was extracted with.

    Passed to viking-data as ``--test-block-count``: the test set is that many contiguous time
    blocks shared by every sensor (T60), and config.yml records the value for ns-render, scripts/08
    and scripts/09.

    Args:
        session: Dataset name under ``intermediate_root``.
        intermediate_root: Directory holding the local datasets.
        session_config_directory: Directory holding ``<session name>.yaml``.

    Returns:
        The block count K >= 1.

    Raises:
        FileNotFoundError: If the session config does not exist.
        ValueError: If the value is missing or not a positive YAML integer.
    """
    session_name, session_config = load_dataset_session_config(session, intermediate_root, session_config_directory)
    block_count = session_config.get("split", {}).get("test_block_count")
    # bool is an int subclass; refuse it (and floats/strings) instead of coercing.
    if isinstance(block_count, bool) or not isinstance(block_count, int) or block_count < 1:
        raise ValueError(f"configs/sessions/{session_name}.yaml: split.test_block_count must be a positive "
                         f"integer, got {block_count!r}")
    return block_count


def session_test_block_core_fraction(session: str, intermediate_root: Path = INTERMEDIATE_DATA_ROOT,
                                     session_config_directory: Path = SESSION_CONFIG_DIRECTORY) -> float:
    """``split.test_block_core_fraction`` of the session config a dataset was extracted with.

    Passed to viking-data as ``--test-block-core-fraction``: only the central fraction c of each
    T60 test block is the test split (T62), so only those frames are rendered and fetched; the
    rest of each block is guard (neither trained on nor rendered). config.yml records c for
    ns-render, scripts/08 and scripts/09.

    Args:
        session: Dataset name under ``intermediate_root``.
        intermediate_root: Directory holding the local datasets.
        session_config_directory: Directory holding ``<session name>.yaml``.

    Returns:
        c in (0, 1].

    Raises:
        FileNotFoundError: If the session config does not exist.
        ValueError: If the value is missing, not a YAML number, or outside (0, 1].
    """
    session_name, session_config = load_dataset_session_config(session, intermediate_root, session_config_directory)
    core_fraction = session_config.get("split", {}).get("test_block_core_fraction")
    # Only a real number is accepted (no bools or strings coerced).
    if not is_unit_interval_fraction(core_fraction):
        raise ValueError(f"configs/sessions/{session_name}.yaml: split.test_block_core_fraction must be a number "
                         f"in (0, 1], got {core_fraction!r}")
    return float(core_fraction)


def session_test_split_method(session: str, intermediate_root: Path = INTERMEDIATE_DATA_ROOT,
                              session_config_directory: Path = SESSION_CONFIG_DIRECTORY) -> Optional[str]:
    """``split.method`` of the session config a dataset was extracted with.

    Passed to viking-data as ``--test-split-method``: ``shared_interleaved`` holds out every
    ~1/(1-f)-th lidar sweep and the camera frames nearest it (T71); ``middle_blocks`` is the T60
    contiguous blocks. config.yml records it for ns-render, scripts/08 and scripts/09.

    Args:
        session: Dataset name under ``intermediate_root``.
        intermediate_root: Directory holding the local datasets.
        session_config_directory: Directory holding ``<session name>.yaml``.

    Returns:
        The method, or None when the session config has no ``split.method`` (the dataparser then
        picks middle_blocks from the block count, as before the key existed).

    Raises:
        FileNotFoundError: If the session config does not exist.
        ValueError: If the value is not one of ``TEST_SPLIT_METHODS``.
    """
    session_name, session_config = load_dataset_session_config(session, intermediate_root, session_config_directory)
    split_method = session_config.get("split", {}).get("method")
    if split_method is not None and split_method not in TEST_SPLIT_METHODS:
        raise ValueError(f"configs/sessions/{session_name}.yaml: split.method must be one of {TEST_SPLIT_METHODS}, "
                         f"got {split_method!r}")
    return split_method


def profile_test_render_fraction(profile_settings: Dict[str, Any], session: str,
                                 intermediate_root: Path = INTERMEDIATE_DATA_ROOT,
                                 session_config_directory: Path = SESSION_CONFIG_DIRECTORY) -> float:
    """The run's T72 render fraction: the profile's ``test_render_fraction``, else the session's.

    Passed to viking-data as ``--test-render-fraction``: an evenly spaced fraction r of the held-out
    instants is the test split (rendered and fetched); the other held-out frames are guard.

    Args:
        profile_settings: The chosen ``profiles.<name>`` mapping.
        session: Dataset name under ``intermediate_root``.
        intermediate_root: Directory holding the local datasets.
        session_config_directory: Directory holding ``<session name>.yaml``.

    Returns:
        r in (0, 1]; 1.0 when neither sets it (every held-out frame is rendered).

    Raises:
        FileNotFoundError: If the session config does not exist.
        ValueError: If a value is not a number in (0, 1], or r < 1 for a session whose split
            method is not shared_interleaved (it would have no held-out instants to subset).
    """
    # Step 1: the profile's value wins; else the session config's; else render every held-out frame.
    session_name, session_config = load_dataset_session_config(session, intermediate_root, session_config_directory)
    render_fraction = profile_settings.get("test_render_fraction")
    value_source = "profile test_render_fraction"
    if render_fraction is None:
        render_fraction = session_config.get("split", {}).get("test_render_fraction", WHOLE_TEST_RENDER_FRACTION)
        value_source = f"configs/sessions/{session_name}.yaml: split.test_render_fraction"
    # Step 2: only a real number in (0, 1] (no bools or strings coerced).
    if not is_unit_interval_fraction(render_fraction):
        raise ValueError(f"{value_source} must be a number in (0, 1], got {render_fraction!r}")
    # Step 3: a subset needs the shared interleaved split; refuse it before a GPU is queued.
    split_method = session_test_split_method(session, intermediate_root, session_config_directory)
    if render_fraction != WHOLE_TEST_RENDER_FRACTION and split_method != SHARED_INTERLEAVED_SPLIT_METHOD:
        raise ValueError(f"{value_source} {render_fraction} < 1 needs split.method {SHARED_INTERLEAVED_SPLIT_METHOD}")
    return float(render_fraction)


def session_add_missing_points(session: str, intermediate_root: Path = INTERMEDIATE_DATA_ROOT,
                               session_config_directory: Path = SESSION_CONFIG_DIRECTORY) -> bool:
    """``splatad.add_missing_points`` of the session config a dataset was extracted with.

    The session name comes from the dataset's ``manifest.json`` (a dataset directory may be named
    differently, e.g. ``may_chunks0_1_smoke`` was extracted with ``may_short_grass``). Without a
    local manifest the dataset name itself is taken as the session name.

    Args:
        session: Dataset name under ``intermediate_root``.
        intermediate_root: Directory holding the local datasets.
        session_config_directory: Directory holding ``<session name>.yaml``.

    Returns:
        The flag (True = SplatAD gets the recorded no-returns as 2000 m rays).

    Raises:
        FileNotFoundError: If the session config does not exist.
        ValueError: If the flag is missing or not a YAML boolean.
    """
    # Step 1: the session config the dataset was extracted with.
    session_name, session_config = load_dataset_session_config(session, intermediate_root, session_config_directory)
    # Step 2: the flag from that config; only a real boolean is accepted (no "yes"/1).
    flag = session_config.get("splatad", {}).get("add_missing_points")
    if not isinstance(flag, bool):
        raise ValueError(f"configs/sessions/{session_name}.yaml: splatad.add_missing_points must be true/false, got {flag!r}")
    return flag


def read_session_gate_settings(session_name: str, radar_config: Dict[str, Any]) -> Tuple[float, int, Optional[float]]:
    """Validate the session's radar gate quantile, gate chunk size and seed opacity.

    Args:
        session_name: Session name, for error messages.
        radar_config: The session YAML's ``splatad:`` mapping.

    Returns:
        (gate_quantile, gate_chunk_size, seed_opacity); seed_opacity is None unless the session sets
        ``radar_seed_opacity`` (then the seeds follow stock's ``init_opacities``).

    Raises:
        ValueError: If a value has the wrong type or range.
    """
    gate_quantile = radar_config.get("radar_lidar_gate_quantile", DEFAULT_RADAR_GATE_QUANTILE)
    chunk_size = radar_config.get("radar_lidar_gate_chunk_size", DEFAULT_RADAR_GATE_CHUNK_SIZE)
    seed_opacity = radar_config.get("radar_seed_opacity")
    if isinstance(gate_quantile, bool) or not isinstance(gate_quantile, (int, float)) or not 0 < gate_quantile < 1:
        raise ValueError(f"configs/sessions/{session_name}.yaml: radar_lidar_gate_quantile must be in (0, 1)")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(f"configs/sessions/{session_name}.yaml: radar_lidar_gate_chunk_size must be positive")
    if seed_opacity is not None and (isinstance(seed_opacity, bool)
                                     or not isinstance(seed_opacity, (int, float)) or not 0 < seed_opacity < 1):
        raise ValueError(f"configs/sessions/{session_name}.yaml: radar_seed_opacity must be in (0, 1)")
    return float(gate_quantile), chunk_size, None if seed_opacity is None else float(seed_opacity)


def refuse_stale_session_radar_keys(session_name: str, radar_config: Dict[str, Any]) -> None:
    """Refuse session ``splatad:`` keys that moved to the run profile.

    Args:
        session_name: Session name, for the error message.
        radar_config: The session YAML's ``splatad:`` mapping.

    Raises:
        ValueError: If a key of ``STALE_SESSION_RADAR_KEYS`` is present.
    """
    for stale_key in STALE_SESSION_RADAR_KEYS:
        if stale_key in radar_config:
            raise ValueError(f"configs/sessions/{session_name}.yaml: splatad.{stale_key} is stale; "
                             "set radar_variant on the run profile in configs/profiles.yaml instead")


def profile_radar_variant_options(config: Dict[str, Any], session_config: Dict[str, Any],
                                  profile_name: str) -> Dict[str, Any]:
    """Resolve a run profile's radar variant into training-method options.

    Args:
        config: Parsed profiles config (``profiles`` mapping).
        session_config: Parsed session YAML (its ``splatad:`` section gives gate and seed settings).
        profile_name: Profile to resolve.

    Returns:
        Mapping ``method, inputs_dir, seed_opacity, loss_weight, auto_weight, gate_quantile,
        gate_chunk_size``. A stock profile gives method ``splatad`` and no inputs directory;
        ``init`` gives ``splatad-radar-init``; ``init_loss`` gives ``splatad-radar-init-lidar`` with
        auto-weighting (the weight is calibrated at step 0, so ``loss_weight`` is 0).
        ``inputs_dir`` is ``radar_inputs/<anchor profile>``, relative to the session directory.

    Raises:
        ValueError: On an unknown variant, an unsafe
            anchor-profile name, a stale session key (``splatad.method``, ``splatad.radar_inputs_dir``)
            or an invalid session setting.
    """
    # Step 1: session settings shared by every variant; a stale session key is refused here, so no
    # caller depends on a separate side-effect call for it.
    profile_settings = config["profiles"][profile_name]
    radar_config = session_config.get("splatad", {})
    session_name = str(session_config.get("session", {}).get("name", "session"))
    refuse_stale_session_radar_keys(session_name, radar_config)
    gate_quantile, gate_chunk_size, seed_opacity = read_session_gate_settings(session_name, radar_config)
    options = {"method": "splatad", "inputs_dir": None, "seed_opacity": seed_opacity, "loss_weight": 0.0,
               "auto_weight": False, "gate_quantile": gate_quantile, "gate_chunk_size": gate_chunk_size}
    variant = profile_settings.get("radar_variant")
    if variant is None:
        return options
    # Step 2: validate the variant.
    if variant not in RADAR_VARIANT_METHODS:
        raise ValueError(f"profile {profile_name}: radar_variant must be one of "
                         f"{sorted(RADAR_VARIANT_METHODS)}, got {variant!r}")
    anchor_profile = profile_settings.get("radar_anchor_profile", profile_name)
    if not isinstance(anchor_profile, str) or RUN_ID_PATTERN.fullmatch(anchor_profile) is None:
        raise ValueError("radar_anchor_profile must be a safe profile identifier")
    # Step 3: the method and artifact directory; the opacity loss auto-weights from step 0.
    # A profile's own radar_seed_opacity overrides the session's (both optional; None = stock's value).
    profile_seed_opacity = profile_settings.get("radar_seed_opacity")
    if profile_seed_opacity is not None:
        if (isinstance(profile_seed_opacity, bool) or not isinstance(profile_seed_opacity, (int, float))
                or not 0 < profile_seed_opacity < 1):
            raise ValueError(f"profile {profile_name}: radar_seed_opacity must be in (0, 1)")
        options["seed_opacity"] = float(profile_seed_opacity)
    options.update(method=RADAR_VARIANT_METHODS[variant],
                   inputs_dir=f"{RADAR_INPUTS_DIRECTORY_NAME}/{anchor_profile}",
                   auto_weight=variant == RADAR_VARIANT_INIT_LOSS)
    return options


def profile_radar_split_settings(code_root: Path, dataset: Path, session: str,
                                 profile: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Session config and the exact split settings a profile's training job will use.

    Radar artifacts are built and verified against these settings, so every profile sharing them
    shares one artifact.

    Args:
        code_root: Repository (or committed snapshot) root holding ``configs/``.
        dataset: Intermediate dataset directory ``<root>/<session>``.
        session: Dataset name; must equal ``dataset.name``, because the manifest and session config
            are looked up as ``dataset.parent / session`` while the time span is read from ``dataset``.
        profile: Profile name under ``profiles``.

    Returns:
        (session_config, split_settings) with keys ``start_fraction, end_fraction, train_fraction,
        test_block_count, test_block_core_fraction, test_split_method, test_render_fraction``.

    Raises:
        KeyError: If ``profile`` is not under ``profiles``.
        ValueError: If ``dataset.name`` differs from ``session``, the profile sets only one of ``window_start_seconds`` / ``window_seconds``, or a
            split value is invalid.
    """
    # Step 0: the lookups below use dataset.parent / session, so the two names must agree.
    if Path(dataset).resolve().name != session:
        raise ValueError(f"dataset directory name {Path(dataset).resolve().name!r} must equal the session "
                         f"{session!r}: the manifest and session config are looked up as <dataset parent>/{session}")
    # Step 1: the profile and session config from the given code root.
    profiles_config = load_profiles_config(code_root / "configs" / "profiles.yaml")
    profile_settings = profiles_config["profiles"][profile]
    session_directory = code_root / "configs" / "sessions"
    intermediate_root = dataset.parent
    _, session_config = load_dataset_session_config(session, intermediate_root, session_directory)
    train_fraction, _, core_fraction = profile_split_fractions(
        profile_settings, session, intermediate_root, session_directory)
    # Step 2: the time window; both keys or neither (a half window is a config mistake).
    window_keys_present = ["window_start_seconds" in profile_settings, "window_seconds" in profile_settings]
    start_fraction, end_fraction = 0.0, 1.0
    if all(window_keys_present):
        start_fraction, end_fraction = window_fractions(
            *dataset_time_span(dataset), float(profile_settings["window_start_seconds"]),
            float(profile_settings["window_seconds"]))
    elif any(window_keys_present):
        raise ValueError(f"profile {profile} sets only one of window_start_seconds / window_seconds; "
                         "set both or neither")
    # Step 3: the remaining split settings.
    return session_config, {
        "start_fraction": start_fraction, "end_fraction": end_fraction, "train_fraction": train_fraction,
        "test_block_count": session_test_block_count(session, intermediate_root, session_directory),
        "test_block_core_fraction": core_fraction,
        "test_split_method": session_test_split_method(session, intermediate_root, session_directory),
        "test_render_fraction": profile_test_render_fraction(
            profile_settings, session, intermediate_root, session_directory)}


def require_radar_anchor_split_matches(code_root: Path, dataset: Path, session: str, profile: str) -> None:
    """Refuse a radar profile whose split settings differ from its anchor profile's.

    The artifact a profile reads was built and verified against its anchor profile's split. A
    profile with its own window or fractions reading that artifact would train on a different
    train set, so radar from its held-out frames would reach the seeds (a train-only violation).

    Args:
        code_root: Repository (or committed snapshot) root holding ``configs/``.
        dataset: Intermediate dataset directory ``<root>/<session>``.
        session: Dataset name; must equal ``dataset.name``.
        profile: Profile name under ``profiles``.

    Raises:
        GateFailure: Naming the differing split keys, when the profile and its anchor disagree.
    """
    # Step 1: the anchor is the profile's radar_anchor_profile, or the profile itself.
    profiles_config = load_profiles_config(code_root / "configs" / "profiles.yaml")
    anchor_profile = profiles_config["profiles"][profile].get("radar_anchor_profile", profile)
    if anchor_profile == profile:
        return
    # Step 2: both profiles' effective split settings.
    _, profile_split = profile_radar_split_settings(code_root, dataset, session, profile)
    _, anchor_split = profile_radar_split_settings(code_root, dataset, session, anchor_profile)
    # Step 3: every key must agree; name the ones that do not.
    differing_keys = sorted(key for key in profile_split if profile_split[key] != anchor_split.get(key))
    if differing_keys:
        raise GateFailure(
            f"profile {profile!r} reads the radar artifact of anchor profile {anchor_profile!r} but its split "
            f"differs in {differing_keys} ({ {key: profile_split[key] for key in differing_keys} } vs "
            f"{ {key: anchor_split[key] for key in differing_keys} }); held-out radar would reach the seeds")


def dataset_train_fraction(session: str, intermediate_root: Path = INTERMEDIATE_DATA_ROOT) -> float:
    """``session.train_fraction`` of the local dataset's manifest, the fraction the dataparser uses.

    Passed to ns-train as ``--train-split-fraction`` so ``config.yml`` records the real value:
    nerfstudio saves config.yml before the dataparser runs, so without the flag it holds the class
    default (0.5) even though the dataparser then splits with the manifest's value.

    Args:
        session: Dataset name under ``intermediate_root``.
        intermediate_root: Directory holding the local datasets.

    Returns:
        The fraction in (0, 1].

    Raises:
        FileNotFoundError: If the dataset's ``manifest.json`` is missing.
        ValueError: If the fraction is not a number in (0, 1].
    """
    manifest_path = Path(intermediate_root) / session / "manifest.json"
    train_fraction = json.loads(manifest_path.read_text())["session"]["train_fraction"]
    # Only a real number is accepted (no bools or strings coerced).
    if not is_unit_interval_fraction(train_fraction):
        raise ValueError(f"{manifest_path}: session.train_fraction must be a number in (0, 1], got {train_fraction!r}")
    return float(train_fraction)


def profile_split_fractions(profile_settings: Dict[str, Any], session: str,
                            intermediate_root: Path = INTERMEDIATE_DATA_ROOT,
                            session_config_directory: Path = SESSION_CONFIG_DIRECTORY
                            ) -> Tuple[float, Optional[float], float]:
    """The run's train fraction and block core fraction: the profile's own, else the dataset's.

    A profile may set ``train_fraction`` and/or ``test_block_core_fraction`` to split one run
    differently from its session (e.g. the 15 s smoke window, where the session's 0.9 / 0.1 leave
    a single test frame per sensor). A profile train fraction differs from the manifest, so it
    must reach the dataparser as ``--train-split-fraction-override`` (T27): without it the
    dataparser resolves the manifest's value, and scripts/09 finds config.yml and the split
    disagreeing.

    Args:
        profile_settings: The chosen ``profiles.<name>`` mapping.
        session: Dataset name under ``intermediate_root``.
        intermediate_root: Directory holding the local datasets.
        session_config_directory: Directory holding ``<session name>.yaml``.

    Returns:
        (train fraction, train fraction override or None, core fraction). The override is the
        profile's train fraction, None when the profile has none (the manifest's value applies).

    Raises:
        ValueError: If a profile value is not a number in (0, 1], or if the train fraction leaves
            the test blocks overlapping (f <= 1/(K+1), T60).
    """
    # Step 1: each profile value, when present, must be a real number in (0, 1] (no bools/strings).
    for fraction_key in ("train_fraction", "test_block_core_fraction"):
        profile_value = profile_settings.get(fraction_key)
        if profile_value is not None and not is_unit_interval_fraction(profile_value):
            raise ValueError(f"profile {fraction_key} must be a number in (0, 1], got {profile_value!r}")
    # Step 2: the train fraction: the profile's (then it is also the override), else the manifest's.
    profile_train_fraction = profile_settings.get("train_fraction")
    train_fraction_override = None if profile_train_fraction is None else float(profile_train_fraction)
    if train_fraction_override is None:
        train_fraction = dataset_train_fraction(session, intermediate_root)
    else:
        train_fraction = train_fraction_override
        # K blocks of (1 - f)/K each, centred at k/(K+1), stay apart only if f > 1/(K+1) (T60);
        # refuse here, before a GPU is queued, rather than in the dataparser. The shared interleaved
        # split (T71) has no blocks, so any f in (0, 1] is valid for it.
        uses_blocks = session_test_split_method(
            session, intermediate_root, session_config_directory) != SHARED_INTERLEAVED_SPLIT_METHOD
        test_block_count = (session_test_block_count(session, intermediate_root, session_config_directory)
                            if uses_blocks else None)
        if uses_blocks and not train_fraction > 1 / (test_block_count + 1):
            raise ValueError(f"profile train_fraction {train_fraction} must exceed 1/(K+1) = "
                             f"{1 / (test_block_count + 1)} for K = {test_block_count} test blocks")
    # Step 3: the core fraction: the profile's, else the session config's.
    core_fraction = profile_settings.get("test_block_core_fraction")
    if core_fraction is None:
        core_fraction = session_test_block_core_fraction(session, intermediate_root, session_config_directory)
    return train_fraction, train_fraction_override, float(core_fraction)


def require_no_return_sidecar(dataset_dir: Path, add_missing_points: bool) -> None:
    """Refuse a dataset that lacks the no-return sidecar when the run needs it.

    Without this check the job would queue for a GPU and then fail in the dataparser.

    Args:
        dataset_dir: Local dataset directory.
        add_missing_points: The session's flag.

    Raises:
        FileNotFoundError: If the flag is set and ``lidar_no_return/`` is missing.
    """
    if add_missing_points and not (Path(dataset_dir) / NO_RETURN_DIRECTORY_NAME).is_dir():
        raise FileNotFoundError(
            f"{dataset_dir} has no {NO_RETURN_DIRECTORY_NAME}/ but add_missing_points is true: "
            "re-extract it with scripts/03_extract.py --force"
        )


def profile_eval_cadence(profile_settings: Dict[str, Any]) -> Tuple[int, int]:
    """Minimum eval count of a profile and the eval interval that guarantees it (T63).

    Args:
        profile_settings: The chosen ``profiles.<name>`` mapping.

    Returns:
        ``(minimum_eval_points, steps_per_eval_all_images)``, where the interval is
        k = (max_num_iterations - 1) // minimum_eval_points.

    Raises:
        ValueError: If ``minimum_eval_points`` is missing or not an int (bool refused), or if
            T63 refuses because the run is too short for that many evals.
    """
    # Step 1: the minimum must be explicit, as the seed is; bool is an int subclass, so refuse it.
    minimum_eval_points = profile_settings.get("minimum_eval_points")
    if isinstance(minimum_eval_points, bool) or not isinstance(minimum_eval_points, int):
        raise ValueError(f"profile needs an integer 'minimum_eval_points' (got {minimum_eval_points!r})")
    # Step 2: T63 derives the interval (and raises ValueError when N - 1 < P).
    # Imported lazily so the other subcommands stay usable without the viking_splatad package.
    from viking_splatad.eval.training_curves import eval_interval_for_minimum_points
    steps_per_eval_all_images = eval_interval_for_minimum_points(
        int(profile_settings["max_num_iterations"]), minimum_eval_points)
    return minimum_eval_points, steps_per_eval_all_images


def build_job_environment(profile_settings: Dict[str, Any], session: str, run_id: str,
                          git_sha: str, code_root: Path, data_root: Path,
                          runs_root: Path,
                          add_missing_points: Optional[bool] = None,
                          train_split_fraction: Optional[float] = None,
                          train_split_fraction_override: Optional[float] = None,
                          test_block_count: Optional[int] = None,
                          test_block_core_fraction: Optional[float] = None,
                          test_split_method: Optional[str] = None,
                          test_render_fraction: Optional[float] = None,
                          minimum_eval_points: Optional[int] = None,
                          steps_per_eval_all_images: Optional[int] = None,
                          radar_lidar_options: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Build the variables exported to scripts/run/splatad_run.sh (insertion order is kept).

    Args:
        profile_settings: The chosen ``profiles.<name>`` mapping.
        session: Session name.
        run_id: Run id.
        git_sha: Full commit SHA.
        code_root: Repository root (the job runs this checkout's scripts and ``src/``).
        data_root: Directory holding ``<session>/`` (the extracted dataset).
        runs_root: Directory holding one ``<run_id>/`` per run.
        add_missing_points: The session's flag (``session_add_missing_points``), exported as
            ADD_MISSING_POINTS. ``run_variant`` always passes it; None leaves it out, and then
            splatad_run.sh refuses to start.
        train_split_fraction: The dataset's train fraction (``dataset_train_fraction``), exported
            as TRAIN_SPLIT_FRACTION. Same rule as ``add_missing_points``: None leaves it out.
        train_split_fraction_override: The profile's own train fraction (``profile_split_fractions``),
            exported as TRAIN_SPLIT_FRACTION_OVERRIDE (viking-data --train-split-fraction-override).
            Optional: None leaves it out, and the dataparser uses the manifest's fraction.
        test_block_count: The session's test block count (``session_test_block_count``), exported
            as TEST_BLOCK_COUNT. Same rule as ``add_missing_points``: None leaves it out.
        test_block_core_fraction: The session's core fraction (``session_test_block_core_fraction``),
            exported as TEST_BLOCK_CORE_FRACTION. Same rule as ``add_missing_points``: None leaves it out.
        test_split_method: The session's split method (``session_test_split_method``), exported as
            TEST_SPLIT_METHOD. None leaves it out (the dataparser then decides from the block count).
        test_render_fraction: The run's render fraction (``profile_test_render_fraction``), exported
            as TEST_RENDER_FRACTION. None leaves it out (the dataparser default, 1.0, applies).
        minimum_eval_points: The profile's minimum eval count (``profile_eval_cadence``), exported as
            MINIMUM_EVAL_POINTS. Same rule as ``add_missing_points``: None leaves it out.
        steps_per_eval_all_images: The derived eval interval (``profile_eval_cadence``), exported as
            STEPS_PER_EVAL_ALL_IMAGES. Same rule: None leaves it out.
        radar_lidar_options: Optional validated resolver output (``session_radar_lidar_options``,
            ``profile_radar_variant_options``). When given, exports
            TRAIN_METHOD, RADAR_LIDAR_LOSS_WEIGHT, RADAR_LIDAR_GATE_QUANTILE, RADAR_LIDAR_GATE_CHUNK_SIZE
            and RADAR_LIDAR_AUTO_WEIGHT; plus RADAR_SEED_OPACITY for a SEED_METHODS method,
            RADAR_DIAGNOSTICS_PATH for a LOSS_METHODS method, and RADAR_INPUTS_DIR when ``inputs_dir``
            is set. None leaves them all out (splatad_run.sh then defaults to stock ``splatad``).
        Also exports TRAIN_LIDAR_ONLY when the profile sets ``train_lidar_only``.

    Returns:
        Mapping variable name -> string value.

    Raises:
        ValueError: If the profile has no integer ``seed`` (every run must record its seed), or its
            ``train_lidar_only`` is not a boolean.
    """
    # A run without an explicit seed would silently take nerfstudio's default; require it instead.
    train_seed = profile_settings.get("seed")
    if isinstance(train_seed, bool) or not isinstance(train_seed, int):
        raise ValueError(f"profile needs an integer 'seed' (got {train_seed!r})")
    start_fraction, end_fraction = profile_window_fractions(profile_settings, session)
    job_environment = {
        "RUN_ID": run_id,
        "SESSION": session,
        "DATA_ROOT": str(data_root),
        "RUNS_ROOT": str(runs_root),
        "GIT_SHA": git_sha,
        "CODE_DIR": str(code_root),
        "MAX_NUM_ITERATIONS": str(profile_settings["max_num_iterations"]),
        "STEPS_PER_SAVE": str(profile_settings["steps_per_save"]),
        # ns-train --machine.seed: seeds python/numpy/torch RNGs (not bit-exact, see the run script).
        "TRAIN_SEED": str(train_seed),
        "RENDER_POSE_SOURCE": str(profile_settings["render_pose_source"]),
        "RENDER_DOWNSCALE_FACTOR": str(profile_settings["render_downscale_factor"]),
        # repr keeps every digit of the float, so the job sees exactly the computed window.
        "DATASET_START_FRACTION": repr(start_fraction),
        "DATASET_END_FRACTION": repr(end_fraction),
    }
    # tyro (ns-train) parses booleans as True/False, which is what str(bool) gives.
    if add_missing_points is not None:
        job_environment["ADD_MISSING_POINTS"] = str(bool(add_missing_points))
    # repr keeps every digit, so config.yml, job_info.txt and the manifest hold the same float.
    if train_split_fraction is not None:
        job_environment["TRAIN_SPLIT_FRACTION"] = repr(float(train_split_fraction))
    if train_split_fraction_override is not None:
        job_environment["TRAIN_SPLIT_FRACTION_OVERRIDE"] = repr(float(train_split_fraction_override))
    if test_block_count is not None:
        job_environment["TEST_BLOCK_COUNT"] = str(int(test_block_count))
    # repr keeps every digit, so config.yml and job_info.txt hold the same float.
    if test_block_core_fraction is not None:
        job_environment["TEST_BLOCK_CORE_FRACTION"] = repr(float(test_block_core_fraction))
    if test_split_method is not None:
        job_environment["TEST_SPLIT_METHOD"] = str(test_split_method)
    # repr keeps every digit, so config.yml and job_info.txt hold the same float.
    if test_render_fraction is not None:
        job_environment["TEST_RENDER_FRACTION"] = repr(float(test_render_fraction))
    if minimum_eval_points is not None:
        job_environment["MINIMUM_EVAL_POINTS"] = str(int(minimum_eval_points))
    if steps_per_eval_all_images is not None:
        job_environment["STEPS_PER_EVAL_ALL_IMAGES"] = str(int(steps_per_eval_all_images))
    # Radar options: the shared method/gate settings always, then only what the method's family reads.
    if radar_lidar_options is not None:
        radar_method = str(radar_lidar_options["method"])
        job_environment["TRAIN_METHOD"] = radar_method
        job_environment["RADAR_LIDAR_LOSS_WEIGHT"] = repr(float(radar_lidar_options["loss_weight"]))
        job_environment["RADAR_LIDAR_GATE_QUANTILE"] = repr(float(radar_lidar_options["gate_quantile"]))
        gate_chunk_size = radar_lidar_options["gate_chunk_size"]
        job_environment["RADAR_LIDAR_GATE_CHUNK_SIZE"] = str(int(gate_chunk_size))
        job_environment["RADAR_LIDAR_AUTO_WEIGHT"] = str(radar_lidar_options.get("auto_weight", False))
        if radar_method in SEED_METHODS and radar_lidar_options["seed_opacity"] is not None:
            job_environment["RADAR_SEED_OPACITY"] = repr(float(radar_lidar_options["seed_opacity"]))
        if radar_method in LOSS_METHODS:
            job_environment["RADAR_DIAGNOSTICS_PATH"] = f"{runs_root}/{run_id}/radar_diagnostics.jsonl"
        if radar_lidar_options["inputs_dir"] is not None:
            job_environment["RADAR_INPUTS_DIR"] = str(radar_lidar_options["inputs_dir"])
    if "train_lidar_only" in profile_settings:
        if not isinstance(profile_settings["train_lidar_only"], bool):
            raise ValueError("profile train_lidar_only must be a boolean")
        job_environment["TRAIN_LIDAR_ONLY"] = str(profile_settings["train_lidar_only"])
    return job_environment


def reference_split_setting_differences(record_settings: Dict[str, Any],
                                        run_settings: Dict[str, Any]) -> List[str]:
    """Split-determining settings of a run that differ from a reference record's.

    The gate's dataset check (scripts/16) rebuilds the split with the SESSION YAML values, but the
    job uses the PROFILE's values where a profile overrides them (window, train fraction, render
    fraction). This compares what the job will actually use. Exact equality is intended: the split is
    a deterministic function of these exact numbers, so any change moves frames.

    Args:
        record_settings: The record's ``settings`` mapping.
        run_settings: The run's effective value of every key in ``RUN_REFERENCE_SPLIT_KEYS``.

    Returns:
        One line per differing key (run value, record value); empty when all agree.
    """
    return [f"{settings_key}: run {run_settings[settings_key]!r}, record {record_settings[settings_key]!r}"
            for settings_key in RUN_REFERENCE_SPLIT_KEYS
            if run_settings[settings_key] != record_settings[settings_key]]


def check_run_split_against_reference(session: str, run_settings: Dict[str, Any],
                                      allow_split_change_reason: Optional[str],
                                      reference_directory: Optional[Path] = None) -> None:
    """Refuse a run whose split settings differ from its session's reference record, unless told why.

    Firm but not locked: a mismatch fails by default, and a stated reason lets that one run through
    with a warning that it is not comparable with the reference runs. A permanent change goes through
    regenerating the record instead (CLAUDE.md, Project rules 12).

    Args:
        session: Dataset name (the record is ``<reference_directory>/<session>.json``).
        run_settings: The run's effective value of every key in ``RUN_REFERENCE_SPLIT_KEYS``.
        allow_split_change_reason: Why this run may differ; None or blank refuses a mismatch.
        reference_directory: Directory of the records (default: ``REFERENCE_SPLIT_DIRECTORY``, read at
            call time).

    Raises:
        GateFailure: On a mismatch without a reason.
    """
    # Step 1: sessions without a record (e.g. smoke datasets) have nothing to compare.
    record_path = Path(reference_directory or REFERENCE_SPLIT_DIRECTORY) / f"{session}.json"
    if not record_path.is_file():
        return
    record = json.loads(record_path.read_text())
    differences = reference_split_setting_differences(record["settings"], run_settings)
    if not differences:
        return
    difference_text = "\n  ".join(differences)
    # Step 2: an explicit, non-blank reason lets this one run differ; say loudly what that means.
    if allow_split_change_reason and allow_split_change_reason.strip():
        print(f"WARNING: split differs from {record_path.name} (reason: {allow_split_change_reason.strip()}):\n  "
              f"{difference_text}\n  this run is NOT comparable with the reference runs of {session}")
        return
    # Step 3: otherwise refuse (the caller has not yet created the run dir or started training).
    raise GateFailure(f"the run's split settings differ from the reference record {record_path}:\n  {difference_text}\n"
                      f"use the session's own split (drop the profile overrides), or pass "
                      f"--allow-split-change \"<reason>\" for a deliberate one-off change")


def read_ledger(ledger_path: Path) -> List[Dict[str, str]]:
    """Rows of the local run ledger (runs/submitted.tsv).

    Args:
        ledger_path: Ledger file.

    Returns:
        One dict per row keyed by LEDGER_COLUMNS ([] when the file does not exist).
    """
    if not ledger_path.is_file():
        return []
    data_lines = [line for line in ledger_path.read_text().splitlines()[1:] if line.strip()]
    return [dict(zip(LEDGER_COLUMNS, line.split("\t"))) for line in data_lines]


def append_ledger_row(ledger_path: Path, run_id: str, git_sha: str, session: str, profile: str,
                      now_utc: datetime.datetime) -> None:
    """Append one started run to the ledger (header written once).

    Args:
        ledger_path: Ledger file (created with its parent directory when missing).
        run_id: Run id (``build_run_id``).
        git_sha: Full commit SHA of the code being run.
        session: Session (dataset) name.
        profile: Profile name.
        now_utc: Start time (UTC).
    """
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not ledger_path.exists()
    with ledger_path.open("a") as ledger_file:
        if write_header:
            ledger_file.write("\t".join(LEDGER_COLUMNS) + "\n")
        ledger_file.write("\t".join([run_id, LOCAL_RUN_JOB_ID, git_sha, session, profile,
                                     now_utc.strftime(RUN_TIMESTAMP_FORMAT)]) + "\n")
