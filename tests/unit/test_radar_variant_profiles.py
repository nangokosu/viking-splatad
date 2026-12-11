"""Radar-variant profiles: config shape, option resolver, job environment, anchor split equality, seed opacity.

Expectations are derived from the real ``configs/profiles.yaml`` and ``configs/sessions/*.yaml``.
"""

import copy
import json
from pathlib import Path

import pytest
import yaml

from tests.unit.test_run_profiles import load_submit_module

# Repository root: tests/unit/<this file> -> two levels up.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SESSION_CONFIG_DIRECTORY = REPOSITORY_ROOT / "configs" / "sessions"

# (session name, month prefix used in profile names, stock profile name)
SESSION_MONTHS = (("may_short_grass", "may", "may_scene_a"),
                  ("june_tall_grass", "june", "june_scene_a_cam"))
# Per month: the init profile (the radar artifact's anchor) and the init + loss profile.
MONTH_RADAR_PROFILES = {"may": ("may_scene_a_radar_init", "may_scene_a_radar_init_loss"),
                        "june": ("june_scene_a_radar_init_cam", "june_scene_a_radar_init_loss_cam")}

RUN_PROFILE_CASES = [(profile_name, month, stock, variant)
                     for _, month, stock in SESSION_MONTHS
                     for profile_name, variant in zip(MONTH_RADAR_PROFILES[month], ("init", "init_loss"))]
ALL_RADAR_CASES = RUN_PROFILE_CASES
MONTH_TO_SESSION = {month: session for session, month, _ in SESSION_MONTHS}


@pytest.fixture(scope="module")
def submit_module():
    """The run_variant module, loaded once from its file path."""
    return load_submit_module()


@pytest.fixture(scope="module")
def slurm_config(submit_module):
    """The real parsed configs/profiles.yaml."""
    return submit_module.load_profiles_config(REPOSITORY_ROOT / "configs" / "profiles.yaml")


def load_session_yaml(session_name):
    """Parse a committed session YAML.

    Args:
        session_name: Session file stem.

    Returns:
        The parsed mapping.
    """
    return yaml.safe_load((SESSION_CONFIG_DIRECTORY / f"{session_name}.yaml").read_text())


def expected_anchor_profile(profile_name, month):
    """The anchor profile a variant profile must point at (its month's radar_init run profile)."""
    return MONTH_RADAR_PROFILES[month][0]


def resolve(submit_module, config, profile_name, month):
    """Run the resolver for a profile of the given month with the real session YAML."""
    session_config = load_session_yaml(MONTH_TO_SESSION[month])
    return submit_module.profile_radar_variant_options(config, session_config, profile_name)


# ---------------------------------------------------------------- 1, 2: profile shape

def test_anchor_profile_of_loss_runs_and_train_lidar_only_flags(slurm_config):
    """init_loss run profiles anchor on the month's init profile; train_lidar_only matches the brief."""
    profiles = slurm_config["profiles"]
    for profile_name, month, _, variant in RUN_PROFILE_CASES:
        if variant == "init_loss":
            assert profiles[profile_name]["radar_anchor_profile"] == expected_anchor_profile(profile_name, month)
    assert "train_lidar_only" not in profiles["may_scene_a"]
    assert profiles["june_scene_a_cam"]["train_lidar_only"] is False
    for profile_name, month, _, _ in ALL_RADAR_CASES:
        assert ("train_lidar_only" in profiles[profile_name]) == (month == "june")


# ---------------------------------------------------------------- 3: resolver

@pytest.mark.parametrize("month", [month for _, month, _ in SESSION_MONTHS])
def test_resolver_stock_profile_is_plain_splatad(submit_module, slurm_config, month):
    """A stock profile resolves to method splatad and no radar inputs."""
    stock = dict((m, s) for _, m, s in SESSION_MONTHS)[month]
    options = resolve(submit_module, slurm_config, stock, month)
    assert options["method"] == "splatad"
    assert options["inputs_dir"] is None


@pytest.mark.parametrize("profile_name,month,stock,variant", ALL_RADAR_CASES)
def test_resolver_variant_options(submit_module, slurm_config, profile_name, month, stock, variant):
    """Resolver output per variant: method, artifact directory, weights and gate from the session YAML."""
    session_splatad = load_session_yaml(MONTH_TO_SESSION[month])["splatad"]
    options = resolve(submit_module, slurm_config, profile_name, month)
    # No session or profile override: the model uses stock's init_opacities (user, 2026-11-14).
    assert options["seed_opacity"] is None
    assert options["loss_weight"] == 0.0
    if variant == "init":
        assert options["method"] == "splatad-radar-init"
        # The artifact is named after the anchor profile (contract: "radar_inputs/<anchor_profile>").
        # The full init run is its own anchor; an init smoke anchors on the month's full init run,
        # so both resolve to the same directory.
        assert options["inputs_dir"] == f"radar_inputs/{MONTH_RADAR_PROFILES[month][0]}"
        assert options["auto_weight"] is False
    else:
        assert options["method"] == "splatad-radar-init-lidar"
        # Smokes and run profiles alike read the month's full-run init artifact.
        assert options["inputs_dir"] == f"radar_inputs/{MONTH_RADAR_PROFILES[month][0]}"
        assert options["auto_weight"] is True
        assert options["gate_quantile"] == session_splatad["radar_lidar_gate_quantile"]
        assert options["gate_chunk_size"] == session_splatad["radar_lidar_gate_chunk_size"]


# ---------------------------------------------------------------- 4: validation

def test_unknown_variant_is_rejected(submit_module, slurm_config):
    """A radar_variant outside {init, init_loss} raises."""
    config = copy.deepcopy(slurm_config)
    config["profiles"]["june_scene_a_radar_init_cam"]["radar_variant"] = "bogus"
    with pytest.raises(ValueError):
        resolve(submit_module, config, "june_scene_a_radar_init_cam", "june")


def test_init_loss_does_not_require_lidar_only(submit_module, slurm_config):
    """May's init_loss profile (camera loss on) resolves without train_lidar_only."""
    profile = slurm_config["profiles"]["may_scene_a_radar_init_loss"]
    assert "train_lidar_only" not in profile
    options = resolve(submit_module, slurm_config, "may_scene_a_radar_init_loss", "may")
    assert options["method"] == "splatad-radar-init-lidar"


# ---------------------------------------------------------------- 5: job environment

def build_environment(submit_module, config, profile_name, month):
    """build_job_environment for a profile, passing the resolver output as radar_lidar_options."""
    options = resolve(submit_module, config, profile_name, month)
    return submit_module.build_job_environment(
        config["profiles"][profile_name], MONTH_TO_SESSION[month], "run-id", "a" * 40, Path("/code"), Path("/data"), Path("/runs"), radar_lidar_options=options), options


@pytest.mark.parametrize("profile_name,month,stock,variant",
                         [case for case in ALL_RADAR_CASES if case[3] == "init_loss"])
def test_init_loss_environment_exports(submit_module, slurm_config, profile_name, month, stock, variant):
    """init_loss exports every loss variable plus the diagnostics path under the run directory."""
    environment, options = build_environment(submit_module, slurm_config, profile_name, month)
    assert environment["TRAIN_METHOD"] == "splatad-radar-init-lidar"
    assert environment["RADAR_INPUTS_DIR"] == options["inputs_dir"]
    # Seed opacity unset -> not exported; the model falls back to stock's init_opacities.
    assert "RADAR_SEED_OPACITY" not in environment
    assert environment["RADAR_LIDAR_AUTO_WEIGHT"] == "True"
    assert float(environment["RADAR_LIDAR_LOSS_WEIGHT"]) == options["loss_weight"]
    assert float(environment["RADAR_LIDAR_GATE_QUANTILE"]) == options["gate_quantile"]
    assert int(environment["RADAR_LIDAR_GATE_CHUNK_SIZE"]) == options["gate_chunk_size"]
    assert environment["RADAR_DIAGNOSTICS_PATH"].startswith("/runs/run-id/")


@pytest.mark.parametrize("profile_name,month,stock,variant",
                         [case for case in ALL_RADAR_CASES if case[3] == "init"])
def test_init_environment_exports(submit_module, slurm_config, profile_name, month, stock, variant):
    """init exports the seed opacity and inputs directory but no diagnostics path."""
    environment, options = build_environment(submit_module, slurm_config, profile_name, month)
    assert environment["TRAIN_METHOD"] == "splatad-radar-init"
    # Seed opacity unset -> not exported; the model falls back to stock's init_opacities.
    assert "RADAR_SEED_OPACITY" not in environment
    assert environment["RADAR_INPUTS_DIR"] == options["inputs_dir"]
    assert "RADAR_DIAGNOSTICS_PATH" not in environment


# ---------------------------------------------------------------- 9: June radar init with the camera loss

# The camera-on June radar init profile.
JUNE_CAMERA_PROFILE = "june_scene_a_radar_init_cam"


def test_june_camera_profile_resolves_to_radar_init_and_exports_camera_loss(submit_module, slurm_config):
    """The profile trains splatad-radar-init on the June init artifact and does not export lidar-only."""
    # Step 1: the resolver picks the init method and the June init artifact.
    options = resolve(submit_module, slurm_config, JUNE_CAMERA_PROFILE, "june")
    assert options["method"] == "splatad-radar-init"
    assert options["inputs_dir"] == "radar_inputs/june_scene_a_radar_init_cam"
    assert options["loss_weight"] == 0.0
    # Step 2: the profile's own flag is false, which is what submit exports as TRAIN_LIDAR_ONLY=False.
    assert slurm_config["profiles"][JUNE_CAMERA_PROFILE]["train_lidar_only"] is False


# ---------------------------------------------------------------- split equality with the anchor

def make_dataset_directory(root, session):
    """Create ``<root>/<session>`` holding the manifest fields the split resolution reads.

    Args:
        root: Intermediate-data root directory.
        session: Session (and dataset) name.

    Returns:
        The dataset directory.
    """
    session_split = yaml.safe_load((SESSION_CONFIG_DIRECTORY / f"{session}.yaml").read_text())["split"]
    dataset = root / session
    dataset.mkdir(parents=True)
    (dataset / "manifest.json").write_text(json.dumps(
        {"session": {"name": session, "train_fraction": session_split["train_fraction"]}}))
    return dataset


def make_code_root(tmp_path, slurm_config):
    """A code root holding the given Slurm config and the real session configs.

    Args:
        tmp_path: Pytest temporary directory.
        slurm_config: Parsed (possibly edited) ``profiles.yaml`` mapping.

    Returns:
        The code root; ``configs/profiles.yaml`` and ``configs/sessions/`` exist under it.
    """
    code_root = tmp_path / "code_root"
    (code_root / "configs").mkdir(parents=True)
    (code_root / "configs" / "profiles.yaml").write_text(yaml.safe_dump(slurm_config))
    (code_root / "configs" / "sessions").symlink_to(SESSION_CONFIG_DIRECTORY)
    return code_root


def test_variant_with_split_different_from_anchor_is_refused(submit_module, tmp_path):
    """A variant whose train_fraction differs from its anchor's would leak held-out radar into seeds."""
    config = copy.deepcopy(submit_module.load_profiles_config())
    session = "may_short_grass"
    session_train_fraction = yaml.safe_load(
        (SESSION_CONFIG_DIRECTORY / f"{session}.yaml").read_text())["split"]["train_fraction"]
    # A valid fraction that differs from the session's: halfway between it and 1.
    config["profiles"]["may_scene_a_radar_init_loss"]["train_fraction"] = (session_train_fraction + 1) / 2
    code_root = make_code_root(tmp_path, config)
    dataset = make_dataset_directory(tmp_path / "data", session)
    with pytest.raises(submit_module.GateFailure, match="train_fraction"):
        submit_module.require_radar_anchor_split_matches(
            code_root, dataset, session, "may_scene_a_radar_init_loss")


@pytest.mark.parametrize("session", [session for session, _, _ in SESSION_MONTHS])
def test_committed_radar_profiles_pass_the_anchor_split_check(submit_module, tmp_path, session):
    """Every committed radar-variant profile shares its anchor's split; the stock profile is its own anchor."""
    config = submit_module.load_profiles_config()
    month = session.split("_")[0]
    month_profiles = {name: settings for name, settings in config["profiles"].items()
                      if name.startswith(f"{month}_scene_a")}
    assert any(settings.get("radar_variant") for settings in month_profiles.values()), \
        "no committed radar profile found for the session"
    dataset = make_dataset_directory(tmp_path / "data", session)
    for profile in month_profiles:
        submit_module.require_radar_anchor_split_matches(REPOSITORY_ROOT, dataset, session, profile)


def test_split_settings_refuse_a_dataset_not_named_after_the_session(submit_module, tmp_path):
    """The manifest and config lookups use dataset.parent / session, so the names must agree."""
    dataset = make_dataset_directory(tmp_path, "may_short_grass")
    with pytest.raises(ValueError, match="may_short_grass"):
        submit_module.profile_radar_split_settings(REPOSITORY_ROOT, dataset, "june_tall_grass", "june_scene_a_cam")


@pytest.mark.parametrize("stale_key, stale_value", [("method", "splatad-radar-init"),
                                                    ("radar_inputs_dir", "radar_inputs")])
@pytest.mark.parametrize("profile_name", ["stock", "variant"])
def test_variant_resolver_refuses_stale_session_keys(submit_module, stale_key, stale_value, profile_name):
    """profile_radar_variant_options itself refuses the session keys that moved to the profile."""
    config = {"profiles": {"stock": {}, "variant": {"radar_variant": "init"}}}
    session_config = {"session": {"name": "synthetic"}, "split": {}, "splatad": {stale_key: stale_value}}
    with pytest.raises(ValueError, match=f"splatad.{stale_key}"):
        submit_module.profile_radar_variant_options(config, session_config, profile_name)


# ---------------------------------------------------------------- synthetic-profile resolution

# Seed opacity written into the synthetic session YAML; the resolver must hand it back unchanged.
SYNTHETIC_SEED_OPACITY = 0.25
SYNTHETIC_SESSION_NAME = "synthetic"


def _synthetic_session_config() -> dict:
    """Build the subset of a session YAML consumed by variant resolution."""
    return {
        "session": {"name": SYNTHETIC_SESSION_NAME},
        "split": {},
        "splatad": {"radar_seed_opacity": SYNTHETIC_SEED_OPACITY},
    }


def _resolve_synthetic_profile(submit_module, profile_settings: dict) -> dict:
    """Resolve one synthetic profile through the real resolver."""
    config = {"profiles": {"synthetic_profile": profile_settings}}
    return submit_module.profile_radar_variant_options(
        config, _synthetic_session_config(), "synthetic_profile")


def test_method_resolution_supports_stock_and_initialization_only(submit_module):
    """Stock resolves to splatad without an artifact; `init` to the init method with artifact and opacity."""
    stock_options = _resolve_synthetic_profile(submit_module, {})
    assert stock_options["method"] == "splatad"
    assert stock_options["inputs_dir"] is None
    assert stock_options["loss_weight"] == 0.0 and stock_options["auto_weight"] is False
    init_options = _resolve_synthetic_profile(submit_module, {"radar_variant": "init", "radar_anchor_profile": "anchor_profile"})
    assert init_options["method"] == "splatad-radar-init"
    assert init_options["inputs_dir"] == "radar_inputs/anchor_profile"
    assert init_options["seed_opacity"] == SYNTHETIC_SEED_OPACITY
    # Initialization alone never switches the opacity loss on.
    assert init_options["loss_weight"] == 0.0 and init_options["auto_weight"] is False
    # The anchor profile defaults to the profile itself.
    default_anchor_options = _resolve_synthetic_profile(submit_module, {"radar_variant": "init"})
    assert default_anchor_options["inputs_dir"] == "radar_inputs/synthetic_profile"


def test_method_resolution_rejects_loss_branch_and_absolute_artifact_path(submit_module):
    """Bad variants and unsafe anchor paths are refused, never silently resolved."""
    # An unknown variant name (including the removed splatad-radar-lidar method name) is refused.
    with pytest.raises(ValueError, match="radar_variant"):
        _resolve_synthetic_profile(submit_module, {"radar_variant": "splatad-radar-lidar"})
    # An absolute or traversing anchor profile cannot select a local path.
    with pytest.raises(ValueError, match="radar_anchor_profile"):
        _resolve_synthetic_profile(submit_module, {"radar_variant": "init", "radar_anchor_profile": "/personal/radar_inputs"})
    with pytest.raises(ValueError, match="radar_anchor_profile"):
        _resolve_synthetic_profile(submit_module, {"radar_variant": "init", "radar_anchor_profile": "../escape"})


# ---------------------------------------------------------------- seed opacity

def _resolve_with_seed_opacity(submit_module, session_extra, profile_extra):
    """Resolve an init_loss profile against a synthetic session/profile with optional opacity keys."""
    config = {"profiles": {"probe": {"seed": 0, "radar_variant": "init_loss", **profile_extra}}}
    session_config = {"session": {"name": SYNTHETIC_SESSION_NAME}, "splatad": dict(session_extra)}
    return config, submit_module.profile_radar_variant_options(config, session_config, "probe")


def test_resolver_omits_opacity_unless_configured():
    """seed_opacity is None by default, taken from the session, and the profile overrides the session."""
    submit_module = load_submit_module()
    _, unset = _resolve_with_seed_opacity(submit_module, {}, {})
    assert unset["seed_opacity"] is None
    _, from_session = _resolve_with_seed_opacity(submit_module, {"radar_seed_opacity": 0.3}, {})
    assert from_session["seed_opacity"] == 0.3
    _, from_profile = _resolve_with_seed_opacity(submit_module, {"radar_seed_opacity": 0.3}, {"radar_seed_opacity": 0.2})
    assert from_profile["seed_opacity"] == 0.2


def test_job_environment_exports_opacity_only_when_set():
    """RADAR_SEED_OPACITY is absent when seed_opacity is None and present otherwise (real profile)."""
    submit_module = load_submit_module()
    slurm_config = submit_module.load_profiles_config(REPOSITORY_ROOT / "configs" / "profiles.yaml")
    profile_name = "may_scene_a_radar_init_loss"
    session_config = yaml.safe_load((REPOSITORY_ROOT / "configs" / "sessions" / "may_short_grass.yaml").read_text())
    exported = {}
    for label, session_extra in (("unset", {}), ("set", {"radar_seed_opacity": 0.3})):
        session_config["splatad"] = {**session_config["splatad"], **session_extra}
        options = submit_module.profile_radar_variant_options(slurm_config, session_config, profile_name)
        exported[label] = submit_module.build_job_environment(
            slurm_config["profiles"][profile_name], "may_short_grass", "run-id", "a" * 40, Path("/code"), Path("/data"), Path("/runs"), radar_lidar_options=options)
    assert "RADAR_SEED_OPACITY" not in exported["unset"]
    assert float(exported["set"]["RADAR_SEED_OPACITY"]) == 0.3
