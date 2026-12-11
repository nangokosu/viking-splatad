"""Radar-initialization model parameter, ground-truth isolation and dataparser tests (T41).

The dataparser test builds its artifact with the real builder (`build_unpainted_artifact`, plus the
schema /2 painting helper), so the train-only attachment is checked against a verified artifact.
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from viking_splatad.splatad.radar_init_model import covariance_to_log_scales_and_quaternions


def _neurad_ready() -> bool:
    """Return whether the pinned torch/neurad dataparser is importable."""
    try:
        from nerfstudio.cameras.lidars import LidarType
    except ImportError:
        return False
    return hasattr(LidarType, "OUSTER_OS0_32")


needs_image = pytest.mark.skipif(not _neurad_ready(), reason="needs the reference image")

# Synthetic stock Gaussians and seeds; only shapes and distinct values matter here.
STOCK_ROW_COUNT = 3
FEATURES_REST_WIDTH = 5
FEATURES_DC_WIDTH = 3
SEED_COUNT = 2
SEED_COVARIANCE_VARIANCE = 0.01
RNG_SEED = 1234
STOCK_INIT_OPACITY_AT_APPEND = 0.3  # value of config.init_opacities when the seeds are appended
OVERRIDE_OPACITY = 0.25


@pytest.mark.covers("T41")
def test_covariance_parameters_reconstruct_the_original_covariance():
    """T41 eigenscales and scalar-first quaternions reconstruct covariance exactly."""
    rotation = Rotation.from_euler("xyz", [20.0, -10.0, 35.0], degrees=True).as_matrix()
    covariance = rotation @ np.diag([0.01, 0.04, 0.09]) @ rotation.T
    log_scales, quaternions_wxyz = covariance_to_log_scales_and_quaternions(covariance[None])
    reconstructed_rotation = Rotation.from_quat(quaternions_wxyz[:, [1, 2, 3, 0]]).as_matrix()[0]
    reconstructed = reconstructed_rotation @ np.diag(np.exp(log_scales[0]) ** 2) @ reconstructed_rotation.T
    np.testing.assert_allclose(reconstructed, covariance, atol=1e-12)


@pytest.mark.skipif(not _neurad_ready(), reason="needs the reference image")
def test_model_appends_static_radar_parameters_without_new_parameter_keys(monkeypatch):
    """The model adds exact seed geometry/color while retaining stock parameter groups."""
    import torch
    from types import SimpleNamespace
    from nerfstudio.models.splatad import SplatADModel
    from viking_splatad.splatad.radar_init_model import RadarInitSplatADModel

    stock_parameters = torch.nn.ParameterDict({
        "means": torch.zeros((2, 3)),
        "scales": torch.zeros((2, 3)),
        "quats": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
        "features_dc": torch.zeros((2, 3)),
        "features_rest": torch.zeros((2, 13)),
        "opacities": torch.zeros((2, 1)),
        "id": torch.nn.Parameter(torch.zeros((2, 1)), requires_grad=False),
    })
    model = object.__new__(RadarInitSplatADModel)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(radar_seed_opacity=0.25)
    model.kwargs = {"metadata": {"radar_seeds": {
        "means": torch.tensor([[1.0, 2.0, 3.0]]),
        "covariances": torch.tensor([np.diag([0.01, 0.04, 0.09])]),
        "rgb": torch.tensor([[255, 128, 0]], dtype=torch.uint8),
    }}}
    monkeypatch.setattr(
        SplatADModel, "create_gauss_param_dict",
        lambda model_instance, *arguments, **keyword_arguments: stock_parameters,
    )
    appended = RadarInitSplatADModel.create_gauss_param_dict(model, [], [])
    assert set(appended) == set(stock_parameters)
    assert appended["means"].shape[0] == 3
    torch.testing.assert_close(appended["means"][-1], torch.tensor([1.0, 2.0, 3.0]))
    torch.testing.assert_close(appended["features_dc"][-1], torch.tensor([1.0, 128.0 / 255.0, 0.0]))
    assert appended["id"][-1].item() == stock_parameters["id"].max().item()
    assert not appended["id"].requires_grad


def test_radar_builder_never_imports_or_reads_ground_truth():
    """The offline builder (script 07 and the modules it wraps) has no GT/label dependency or path reference."""
    project_root = Path(__file__).parents[2]
    builder_paths = [
        project_root / "scripts" / "07_build_radar_seeds.py",
        project_root / "src" / "viking_splatad" / "radar_init" / "build.py",
        project_root / "src" / "viking_splatad" / "radar_init" / "seeds.py",
    ]
    for builder_path in builder_paths:
        builder_text = builder_path.read_text()
        assert "viking_splatad.labels" not in builder_text, builder_path
        assert "gt_dir" not in builder_text, builder_path
        assert "labels_json" not in builder_text, builder_path


def _build_parser_fixture(tmp_path, painted: bool):
    """Build a synthetic OUSTER-typed dataset plus a verified radar anchor artifact for the parser.

    Args:
        tmp_path: pytest temporary directory (parser data root).
        painted: Whether to rewrite the artifact into schema /2 with `rgb`.

    Returns:
        (parser config kwargs, artifact rgb array or None).
    """
    from tests.unit.test_radar_artifact import make_painted, synthetic_artifact
    from viking_splatad.radar_init.build import build_unpainted_artifact

    dataset_root, split_settings, session_config, calibration, options, _ = synthetic_artifact(tmp_path)
    # Step 1: the parser needs a typed lidar and a session name equal to the dataset directory name.
    manifest_path = dataset_root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["lidar"]["lidar_type"] = "OUSTER_OS0_32"
    manifest["session"]["name"] = dataset_root.name
    manifest_path.write_text(json.dumps(manifest))
    session_config["session"]["name"] = dataset_root.name
    calibration["session"] = dataset_root.name
    # Step 2: build into the session directory so the relative radar_inputs_dir resolves.
    artifact_directory = dataset_root / "radar_inputs"
    build_unpainted_artifact(dataset_root, session_config, split_settings, options, artifact_directory, calibration)
    artifact_rgb = None
    if painted:
        with np.load(artifact_directory / "radar_seeds.npz", allow_pickle=False) as archive:
            anchor_count = len(archive["means"])
        artifact_rgb = np.full((anchor_count, 3), 127, dtype=np.uint8)
        make_painted(artifact_directory, artifact_rgb, np.zeros(anchor_count, dtype=np.int64))
    # Step 3: parser split settings equal the artifact's (parser_split_settings maps the field names).
    parser_kwargs = dict(
        data=tmp_path, session_name=dataset_root.name, cameras=("cam_front",), lidars=("lidar_top",),
        dataset_start_fraction=split_settings["start_fraction"], dataset_end_fraction=split_settings["end_fraction"],
        train_split_fraction_override=split_settings["train_fraction"],
        test_block_count=split_settings["test_block_count"],
        test_block_core_fraction=split_settings["test_block_core_fraction"],
        test_split_method=split_settings["test_split_method"],
        test_render_fraction=split_settings["test_render_fraction"],
    )
    return parser_kwargs, artifact_rgb


@pytest.mark.skipif(not _neurad_ready(), reason="needs the reference image")
@pytest.mark.parametrize("painted", [False, True])
def test_dataparser_attaches_radar_only_to_train_and_stock_path_is_unchanged(tmp_path, painted):
    """Configured seeds are train-only (rgb as integers when painted); a stock parser has no radar key."""
    import torch
    from viking_splatad.splatad.viking_dataparser import VikingHillDataParserConfig

    parser_kwargs, artifact_rgb = _build_parser_fixture(tmp_path, painted)
    configured_parser = VikingHillDataParserConfig(radar_inputs_dir=Path("radar_inputs"), **parser_kwargs).setup()
    train_outputs = configured_parser.get_dataparser_outputs("train")
    evaluation_outputs = configured_parser.get_dataparser_outputs("eval")
    train_seeds = train_outputs.metadata["radar_seeds"]
    # Train outputs carry anchors with (N, 3) means; eval outputs carry none.
    assert train_seeds["means"].ndim == 2 and train_seeds["means"].shape[1] == 3
    assert train_seeds["means"].shape[0] >= 1
    assert "radar_seeds" not in evaluation_outputs.metadata
    # rgb reaches the train metadata, as an integer tensor, only for a painted artifact.
    if painted:
        assert train_seeds["rgb"].shape == (train_seeds["means"].shape[0], 3)
        assert not train_seeds["rgb"].dtype.is_floating_point
        np.testing.assert_array_equal(train_seeds["rgb"].numpy(), artifact_rgb)
    else:
        assert "rgb" not in train_seeds
    # A stock parser (no radar_inputs_dir) exposes no radar metadata key.
    stock_outputs = VikingHillDataParserConfig(**parser_kwargs).setup().get_dataparser_outputs("train")
    assert "radar_seeds" not in stock_outputs.metadata


def _stock_factory():
    """Return a stand-in stock create_gauss_param_dict that draws features_rest from the torch RNG."""
    import torch

    def create_stock(model_instance, *arguments, **keyword_arguments):
        """Build STOCK_ROW_COUNT stock rows; features_rest is randn like stock SplatAD."""
        return torch.nn.ParameterDict({
            "means": torch.nn.Parameter(torch.arange(STOCK_ROW_COUNT * 3, dtype=torch.float32).reshape(-1, 3)),
            "scales": torch.nn.Parameter(torch.zeros((STOCK_ROW_COUNT, 3))),
            "quats": torch.nn.Parameter(torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(STOCK_ROW_COUNT, 1)),
            "features_dc": torch.nn.Parameter(torch.zeros((STOCK_ROW_COUNT, FEATURES_DC_WIDTH))),
            "features_rest": torch.nn.Parameter(torch.randn(STOCK_ROW_COUNT, FEATURES_REST_WIDTH)),
            "opacities": torch.nn.Parameter(torch.zeros((STOCK_ROW_COUNT, 1))),
            "id": torch.nn.Parameter(torch.zeros((STOCK_ROW_COUNT, 1)), requires_grad=False),
        })

    return create_stock


def _seeds(with_seeds=True):
    """Return radar_seeds metadata (or None) with SEED_COUNT painted isotropic anchors."""
    import torch

    if not with_seeds:
        return None
    means = torch.arange(SEED_COUNT * 3, dtype=torch.float32).reshape(-1, 3) + 50.0
    covariances = (torch.eye(3) * SEED_COVARIANCE_VARIANCE).repeat(SEED_COUNT, 1, 1)
    return {"means": means, "covariances": covariances,
            "rgb": torch.full((SEED_COUNT, 3), 128, dtype=torch.uint8)}


def _build_gaussians(monkeypatch, with_seeds=True, init_opacities=None, **config_kwargs):
    """Run RadarInitSplatADModel.create_gauss_param_dict with stock patched; return (params, rng seeded run).

    Args:
        monkeypatch: pytest monkeypatch fixture.
        with_seeds: Whether radar_seeds metadata exists.
        init_opacities: Value assigned to config.init_opacities just before the call (None keeps it).
        **config_kwargs: RadarInitSplatADModelConfig overrides.

    Returns:
        The ParameterDict created under torch.manual_seed(RNG_SEED).
    """
    import torch
    from nerfstudio.models.splatad import SplatADModel
    from viking_splatad.splatad.radar_init_model import RadarInitSplatADModel, RadarInitSplatADModelConfig

    monkeypatch.setattr(SplatADModel, "create_gauss_param_dict", _stock_factory())
    model = RadarInitSplatADModel.__new__(RadarInitSplatADModel)
    torch.nn.Module.__init__(model)
    model.config = RadarInitSplatADModelConfig(**config_kwargs)
    if init_opacities is not None:
        model.config.init_opacities = init_opacities
    seeds = _seeds(with_seeds)
    model.kwargs = {"metadata": {} if seeds is None else {"radar_seeds": seeds}}
    torch.manual_seed(RNG_SEED)
    return model.create_gauss_param_dict([], [])


@needs_image
def test_seed_features_rest_are_random_like_stock(monkeypatch):
    """Seed rows equal torch.randn drawn right after stock's own draw; shape and dtype match stock."""
    import torch

    parameters = _build_gaussians(monkeypatch)
    torch.manual_seed(RNG_SEED)
    torch.randn(STOCK_ROW_COUNT, FEATURES_REST_WIDTH)  # stock's draw
    expected_seed_rows = torch.randn(SEED_COUNT, FEATURES_REST_WIDTH)
    seed_rows = parameters["features_rest"].detach()[STOCK_ROW_COUNT:]
    assert seed_rows.shape == (SEED_COUNT, FEATURES_REST_WIDTH)
    assert seed_rows.dtype == torch.float32
    assert not torch.all(seed_rows == 0)
    assert torch.equal(seed_rows, expected_seed_rows)


@needs_image
def test_stock_rows_identical_with_and_without_seeds(monkeypatch):
    """Appending seeds leaves every stock row bit-identical for the same RNG seed."""
    import torch

    with_seeds = _build_gaussians(monkeypatch, with_seeds=True)
    without_seeds = _build_gaussians(monkeypatch, with_seeds=False)
    for name in without_seeds:
        assert torch.equal(with_seeds[name].detach()[:STOCK_ROW_COUNT], without_seeds[name].detach())


# ---------------------------------------------------------------- 2. opacity from stock


@needs_image
def test_unset_seed_opacity_follows_init_opacities_at_append_time(monkeypatch):
    """With no override, seed opacity logits equal logit(config.init_opacities) when appended."""
    import torch

    parameters = _build_gaussians(monkeypatch, init_opacities=STOCK_INIT_OPACITY_AT_APPEND)
    seed_logits = parameters["opacities"].detach()[STOCK_ROW_COUNT:]
    expected_logit = math.log(STOCK_INIT_OPACITY_AT_APPEND / (1.0 - STOCK_INIT_OPACITY_AT_APPEND))
    assert torch.allclose(seed_logits, torch.full_like(seed_logits, expected_logit))


@needs_image
def test_override_wins_over_init_opacities(monkeypatch):
    """An explicit radar_seed_opacity is used instead of init_opacities."""
    import torch

    parameters = _build_gaussians(monkeypatch, init_opacities=STOCK_INIT_OPACITY_AT_APPEND,
                                  radar_seed_opacity=OVERRIDE_OPACITY)
    seed_logits = parameters["opacities"].detach()[STOCK_ROW_COUNT:]
    expected_logit = math.log(OVERRIDE_OPACITY / (1.0 - OVERRIDE_OPACITY))
    assert torch.allclose(seed_logits, torch.full_like(seed_logits, expected_logit))


@needs_image
def test_seed_opacity_default_is_none_and_validated_only_when_set():
    """None is accepted; a set value must lie strictly in (0, 1)."""
    from viking_splatad.splatad.radar_init_model import RadarInitSplatADModelConfig

    assert RadarInitSplatADModelConfig().radar_seed_opacity is None
    for invalid_value in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError):
            RadarInitSplatADModelConfig(radar_seed_opacity=invalid_value)


@needs_image
def test_stock_gaussian_hash_covers_only_stock_rows(monkeypatch, tmp_path):
    """stock_gaussian_sha256 equals the hash of the stock rows; gaussian_sha256 still covers all rows."""
    import torch
    from nerfstudio.models.splatad import SplatADModel
    from viking_splatad.splatad.radar_init_lidar_model import (
        RadarInitLidarSplatADModel, RadarInitLidarSplatADModelConfig)
    from viking_splatad.splatad.radar_lidar_model import gaussian_parameter_fingerprint

    diagnostics_path = tmp_path / "diagnostics.jsonl"
    stock_parameters = _stock_factory()(None)
    monkeypatch.setattr(SplatADModel, "create_gauss_param_dict", lambda model_instance, *a, **k: stock_parameters)

    def stock_populate_modules(model_instance):
        """Stand-in for stock setup: only the Gaussian parameters."""
        model_instance.device_indicator_param = torch.nn.Parameter(torch.empty(0))
        model_instance.gauss_params = model_instance.create_gauss_param_dict([], [])

    monkeypatch.setattr(SplatADModel, "populate_modules", stock_populate_modules)
    model = RadarInitLidarSplatADModel.__new__(RadarInitLidarSplatADModel)
    torch.nn.Module.__init__(model)
    model.config = RadarInitLidarSplatADModelConfig(radar_lidar_diagnostics_path=diagnostics_path)
    model.kwargs = {"metadata": {"radar_seeds": _seeds()}}
    model.populate_modules()
    record = next(json.loads(line) for line in diagnostics_path.read_text().splitlines()
                  if json.loads(line)["event"] == "stock_initialization")
    assert record["stock_gaussian_sha256"] == gaussian_parameter_fingerprint(stock_parameters)
    assert record["gaussian_sha256"] == gaussian_parameter_fingerprint(model.gauss_params)
    assert record["gaussian_sha256"] != record["stock_gaussian_sha256"]
