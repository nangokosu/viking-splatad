"""Radar anchor artifacts: fixed-anchor build and provenance gates, schema /2 painted colours, dataset-folder naming.

The dataset folder of a radar artifact may be named differently from the extraction session
(``manifest.json`` ``session.name``): the dataparser and the contract name a dataset by its folder,
the artifact and its clock report carry the session. ``may_chunks0_1_smoke`` was extracted with
``may_short_grass``; its artifact must still verify when named by its folder, and a name of neither
kind must still be refused.
"""

import json

import numpy as np
import pytest

from tests.unit.test_writer import build_synthetic_dataset
from viking_splatad.contract.splatad_contract import validate_radar_inputs
from viking_splatad.dataset.run_split import SplitFrame, file_sha256
from viking_splatad.dataset.writer import write_dataset
from viking_splatad.radar_init.artifact import (
    CLOCK_SCHEMA, anchor_split, crop_anchor_arrays, load_verified_anchors, validate_anchor_arrays,
    validate_painting_record,
)
from viking_splatad.radar_init.build import build_unpainted_artifact, source_digest
from viking_splatad.radar_init.seeds import NEUTRAL_GREY_RGB
from viking_splatad.splatad.viking_conversions import open_dataset_view


def synthetic_artifact(tmp_path):
    """Return a measured synthetic two-sweep stationary target and its immutable artifact inputs."""
    dataset = build_synthetic_dataset(num_frames=20)
    dataset.extrinsics.update({"base->lidar": np.eye(4), "base->radar": np.eye(4)})
    dataset.radar_sidecar = {}
    root = tmp_path / "dataset"
    write_dataset(root, dataset)
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["pipeline"] = {"reference_ns": 0, "radar": {"fields": ["x", "y", "z", "power", "doppler"]}}
    manifest_path.write_text(json.dumps(manifest))
    settings = {"start_fraction": 0., "end_fraction": 1., "train_fraction": 0.8,
                "test_split_method": "shared_interleaved", "test_block_count": 2,
                "test_block_core_fraction": 1., "test_render_fraction": 1.}
    view = open_dataset_view(root)
    _, lidar_frames, _ = anchor_split(view, settings)
    selected = [frame for frame in lidar_frames if frame.split == "train"][:2]
    records = []
    for frame_index, frame in enumerate(selected):
        # The fixture drives +0.5 m per 0.1 s: velocity = 5 m/s.
        point = np.array([10. - 5 * frame.time_s, 0., 1.])
        radial_velocity = -5 * point[0] / np.linalg.norm(point)
        path = root / "sidecar/radar" / f"{frame_index:06d}_{frame.timestamp_ns}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.array([[*point, 1., radial_velocity]]))
        records.append((frame.timestamp_ns, path))
    calibration = {"schema": CLOCK_SCHEMA, "session": "synthetic", "reference_ns": 0,
                   "method": "synthetic known clock", "offset_seconds": 0., "drift_rate": 0.,
                   "clock_reference_seconds": 0., "residual_rms_seconds": 0.,
                   "fit_stamps_ns": [stamp for stamp, _ in records], "fit_source_sha256": source_digest(records),
                   "doppler_noise_std_mps": 0.05, "doppler_sign": 1}
    session_config = {"session": {"name": "synthetic"}, "lidar": {"name": "lidar_top"},
                      "frames": {"base": "base", "lidar": "lidar", "radar": "radar"}}
    options = {"range_cell_m": 0.1, "azimuth_cell_degrees": 1.25, "elevation_cell_degrees": 1.7,
               "max_range_m": 42., "confidence_quantile": 0.95, "persistence_quantile": 0.5,
               "clock_search_periods": 0.5}
    return root, settings, session_config, calibration, options, records


def test_builder_publishes_only_loss_targets_and_preserves_baseline_inputs(tmp_path):
    """Two radar sweeps of one world target produce one fixed anchor without editing baseline data."""
    root, settings, config, calibration, options, _ = synthetic_artifact(tmp_path)
    manifest_hash, pose_hash = file_sha256(root / "manifest.json"), file_sha256(root / "poses.npz")
    output = tmp_path / "anchors"
    summary = build_unpainted_artifact(root, config, settings, options, output, calibration)
    arrays, metadata = load_verified_anchors(output, root, "synthetic", settings)
    np.testing.assert_allclose(arrays["means"], [[10., 0., 1.]])
    assert summary["anchor_count"] == 1 and metadata["gaussian_initialization"] is False
    assert file_sha256(root / "manifest.json") == manifest_hash
    assert file_sha256(root / "poses.npz") == pose_hash
    with pytest.raises(FileExistsError):
        build_unpainted_artifact(root, config, settings, options, output, calibration)


def test_artifact_rejects_wrong_split_and_modified_raw_source(tmp_path):
    """A different holdout or modified radar file cannot reuse the verified artifact."""
    root, settings, config, calibration, options, records = synthetic_artifact(tmp_path)
    output = tmp_path / "anchors"
    build_unpainted_artifact(root, config, settings, options, output, calibration)
    with pytest.raises(ValueError, match="split"):
        load_verified_anchors(output, root, "synthetic", dict(settings, train_fraction=0.5))
    np.save(records[0][1], np.zeros((1, 5)))
    with pytest.raises(ValueError, match="source.*checksum"):
        load_verified_anchors(output, root, "synthetic", settings)


def test_clock_report_rejects_held_out_fit_observation(tmp_path):
    """Training loss calibration cannot consume radar observations at a held-out instant."""
    root, settings, config, calibration, options, _ = synthetic_artifact(tmp_path)
    _, frames, _ = anchor_split(open_dataset_view(root), settings)
    heldout = next(frame for frame in frames if frame.split != "train")
    invalid = dict(calibration, fit_stamps_ns=[heldout.timestamp_ns])
    with pytest.raises(ValueError, match="non-training"):
        build_unpainted_artifact(root, config, settings, options, tmp_path / "refused", invalid)
    assert not (tmp_path / "refused").exists()


PAINTED_SCHEMA = "viking-radar-loss-anchors/2"
UNPAINTED_SCHEMA = "viking-radar-loss-anchors/1"
# Colour channels per anchor (RGB); a property of the format, not a tunable.
RGB_CHANNELS = 3
# Camera stamp meaning "this anchor was not painted" (contract of the /2 painting record).
UNPAINTED_STAMP_NS = -1
# The only camera stream of tests/unit/test_writer.py::build_synthetic_dataset; painting stamps
# must be train frames of the camera the painting record names.
FIXTURE_CAMERA_NAME = "cam_front"


def build_unpainted(tmp_path):
    """Build a real schema /1 artifact with the shared fixture.

    Args:
        tmp_path: pytest temporary directory.

    Returns:
        (dataset root, split settings, artifact directory, session name).
    """
    root, settings, config, calibration, options, _ = synthetic_artifact(tmp_path)
    output = tmp_path / "anchors"
    build_unpainted_artifact(root, config, settings, options, output, calibration)
    return root, settings, output, "synthetic"


def make_painted(directory, rgb, camera_stamps_ns):
    """Rewrite an unpainted artifact in place into schema /2.

    Adds `rgb` to radar_seeds.npz, tags the metadata and recomputes the npz checksum
    exactly as the builder does (`file_sha256` of radar_seeds.npz).

    Args:
        directory: Artifact directory holding radar_seeds.npz and radar_inputs.json.
        rgb: uint8 [S,3] colours to store.
        camera_stamps_ns: Per-anchor camera stamps for the painting record.

    Returns:
        The metadata dict that was written.
    """
    # Step 1: re-save the arrays with the extra rgb entry.
    with np.load(directory / "radar_seeds.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["rgb"] = rgb
    np.savez_compressed(directory / "radar_seeds.npz", **arrays)
    # Step 2: retag the metadata and refresh the checksum over the new npz bytes.
    metadata = json.loads((directory / "radar_inputs.json").read_text())
    metadata["schema"] = PAINTED_SCHEMA
    metadata["gaussian_initialization"] = True
    metadata["painting"] = {"camera": FIXTURE_CAMERA_NAME, "footprint_radius_pixels": 1.0,
                            "occlusion_margin_m": 0.5, "painted_fraction": 1.0,
                            "camera_stamps_ns": [int(stamp) for stamp in camera_stamps_ns]}
    metadata["artifact_sha256"] = file_sha256(directory / "radar_seeds.npz")
    (directory / "radar_inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


def rewrite_metadata(directory, **changes):
    """Overwrite top-level keys of radar_inputs.json (npz checksum untouched).

    Args:
        directory: Artifact directory.
        **changes: Keys to set.
    """
    metadata = json.loads((directory / "radar_inputs.json").read_text())
    metadata.update(changes)
    (directory / "radar_inputs.json").write_text(json.dumps(metadata, indent=2) + "\n")


def camera_frames_by_split(root, settings):
    """Return (train camera stamps, non-train camera stamps) of the split.

    Args:
        root: Dataset root; settings: split settings.

    Returns:
        Two lists of camera `timestamp_ns`.
    """
    frames, _, _ = anchor_split(open_dataset_view(root), settings)
    cameras = [frame for frame in frames if frame.kind == "camera"]
    train = [frame.timestamp_ns for frame in cameras if frame.split == "train"]
    other = [frame.timestamp_ns for frame in cameras if frame.split != "train"]
    return train, other


def synthetic_arrays(anchor_count):
    """Return minimal valid anchor arrays with `anchor_count` anchors (no rgb).

    Args:
        anchor_count: Number of anchors.

    Returns:
        Dict with the keys validate_anchor_arrays requires; each anchor has two
        distinct source sweeps.
    """
    sweeps_per_anchor = 2
    return {
        "means": np.arange(anchor_count * 3, dtype=np.float64).reshape(anchor_count, 3),
        "covariances": np.tile(np.eye(3), (anchor_count, 1, 1)),
        "sensor_origins": np.zeros((anchor_count, 3)),
        "time_spans": np.tile([0., 1.], (anchor_count, 1)),
        "support_count": np.full(anchor_count, sweeps_per_anchor, dtype=np.int64),
        "source_offsets": np.arange(anchor_count + 1, dtype=np.int64) * sweeps_per_anchor,
        "source_stamps_ns": np.tile(np.arange(sweeps_per_anchor, dtype=np.int64), anchor_count)
        + np.repeat(np.arange(anchor_count, dtype=np.int64) * sweeps_per_anchor, sweeps_per_anchor),
    }


def test_validate_anchor_arrays_accepts_rgb_and_rejects_bad_rgb():
    """uint8 [S,3] rgb passes; wrong dtype or row count raises; no rgb is unchanged."""
    anchor_count = 4
    arrays = synthetic_arrays(anchor_count)
    validate_anchor_arrays(arrays)
    good = np.zeros((anchor_count, RGB_CHANNELS), dtype=np.uint8)
    validate_anchor_arrays(dict(arrays, rgb=good))
    with pytest.raises(ValueError):
        validate_anchor_arrays(dict(arrays, rgb=good.astype(np.float32)))
    with pytest.raises(ValueError):
        validate_anchor_arrays(dict(arrays, rgb=good[:-1]))
    with pytest.raises(ValueError):
        validate_anchor_arrays(dict(arrays, rgb=good[:, :-1]))


@pytest.mark.covers("T40")
def test_crop_keeps_rgb_rows_aligned_with_means():
    """A crop dropping anchors 0 and 2 keeps exactly rows 1 and 3 of rgb, same dtype."""
    anchor_count = 4
    arrays = synthetic_arrays(anchor_count)
    # Anchors 0 and 2 sit far outside the scene box on x; anchors 1 and 3 sit inside it.
    arrays["means"] = np.array([[-50., 0., 0.], [1., 0., 0.], [-60., 0., 0.], [2., 0., 0.]])
    arrays["rgb"] = np.arange(anchor_count * RGB_CHANNELS, dtype=np.uint8).reshape(anchor_count, RGB_CHANNELS)
    scene_bounds = np.array([[0., -1., -1.], [10., 1., 1.]])
    kept_rows = np.flatnonzero((arrays["means"] >= scene_bounds[0]).all(axis=1)
                               & (arrays["means"] <= scene_bounds[1]).all(axis=1))
    assert kept_rows.tolist() == [1, 3]
    cropped = crop_anchor_arrays(arrays, (0., 1.), scene_bounds, 0.)
    np.testing.assert_array_equal(cropped["rgb"], arrays["rgb"][kept_rows])
    assert cropped["rgb"].dtype == np.uint8
    np.testing.assert_array_equal(cropped["means"], arrays["means"][kept_rows])


@pytest.mark.covers("T40")
def test_crop_without_rgb_has_no_rgb_key():
    """Unpainted anchors never gain an rgb key through the crop."""
    arrays = synthetic_arrays(2)
    arrays["means"] = np.zeros((2, 3))
    cropped = crop_anchor_arrays(arrays, (0., 1.), np.array([[-1.] * 3, [1.] * 3]), 0.)
    assert "rgb" not in cropped


def test_painted_artifact_round_trips(tmp_path):
    """A hand-made schema /2 artifact verifies and returns exactly the rgb that was written."""
    root, settings, output, session = build_unpainted(tmp_path)
    anchor_count = len(load_verified_anchors(output, root, session, settings)[0]["means"])
    rgb = (np.arange(anchor_count * RGB_CHANNELS) % np.iinfo(np.uint8).max).astype(np.uint8)
    rgb = rgb.reshape(anchor_count, RGB_CHANNELS)
    train_stamps, _ = camera_frames_by_split(root, settings)
    make_painted(output, rgb, [train_stamps[0]] * anchor_count)
    arrays, metadata = load_verified_anchors(output, root, session, settings)
    np.testing.assert_array_equal(arrays["rgb"], rgb)
    assert arrays["rgb"].dtype == np.uint8
    assert metadata["schema"] == PAINTED_SCHEMA and metadata["gaussian_initialization"] is True


def test_unpainted_schema_1_artifact_still_loads(tmp_path):
    """Regression: Neel's /1 artifact loads unchanged, with no rgb and the flag false."""
    root, settings, output, session = build_unpainted(tmp_path)
    arrays, metadata = load_verified_anchors(output, root, session, settings)
    assert "rgb" not in arrays
    assert metadata["schema"] == UNPAINTED_SCHEMA and metadata["gaussian_initialization"] is False
    assert "painting" not in metadata


def test_flag_without_rgb_is_refused(tmp_path):
    """gaussian_initialization true but no rgb array is refused."""
    root, settings, output, session = build_unpainted(tmp_path)
    rewrite_metadata(output, schema=PAINTED_SCHEMA, gaussian_initialization=True,
                     painting={"camera": "c", "footprint_radius_pixels": 1.0, "occlusion_margin_m": 0.5,
                               "painted_fraction": 0.0, "camera_stamps_ns": [UNPAINTED_STAMP_NS]})
    with pytest.raises(ValueError):
        load_verified_anchors(output, root, session, settings)


def test_rgb_with_flag_false_is_refused(tmp_path):
    """An rgb array under gaussian_initialization false is refused."""
    root, settings, output, session = build_unpainted(tmp_path)
    anchor_count = len(load_verified_anchors(output, root, session, settings)[0]["means"])
    train_stamps, _ = camera_frames_by_split(root, settings)
    make_painted(output, np.zeros((anchor_count, RGB_CHANNELS), dtype=np.uint8),
                 [train_stamps[0]] * anchor_count)
    rewrite_metadata(output, gaussian_initialization=False)
    with pytest.raises(ValueError):
        load_verified_anchors(output, root, session, settings)


def test_heldout_painting_camera_stamp_is_refused(tmp_path):
    """A painting stamp that is a test/guard camera frame leaks held-out data and is refused."""
    root, settings, output, session = build_unpainted(tmp_path)
    anchor_count = len(load_verified_anchors(output, root, session, settings)[0]["means"])
    _, held_out_stamps = camera_frames_by_split(root, settings)
    assert held_out_stamps, "fixture must have a non-train camera frame"
    make_painted(output, np.zeros((anchor_count, RGB_CHANNELS), dtype=np.uint8),
                 [held_out_stamps[0]] * anchor_count)
    with pytest.raises(ValueError):
        load_verified_anchors(output, root, session, settings)


def test_unpainted_marker_stamp_is_allowed(tmp_path):
    """Stamp -1 (unpainted anchor) is not a held-out reference and passes."""
    root, settings, output, session = build_unpainted(tmp_path)
    anchor_count = len(load_verified_anchors(output, root, session, settings)[0]["means"])
    # An unpainted anchor carries exactly the neutral grey seed colour.
    make_painted(output, np.repeat(NEUTRAL_GREY_RGB[None, :], anchor_count, axis=0),
                 [UNPAINTED_STAMP_NS] * anchor_count)
    load_verified_anchors(output, root, session, settings)


def test_validate_radar_inputs_colour_requirement(tmp_path):
    """require_seed_colours fails an unpainted artifact, passes a painted one; False passes both."""
    root, settings, output, session = build_unpainted(tmp_path)
    assert validate_radar_inputs(output, session, root, settings, require_seed_colours=False).passed
    unpainted_report = validate_radar_inputs(output, session, root, settings, require_seed_colours=True)
    assert not unpainted_report.passed
    anchor_count = len(load_verified_anchors(output, root, session, settings)[0]["means"])
    train_stamps, _ = camera_frames_by_split(root, settings)
    make_painted(output, np.zeros((anchor_count, RGB_CHANNELS), dtype=np.uint8),
                 [train_stamps[0]] * anchor_count)
    assert validate_radar_inputs(output, session, root, settings, require_seed_colours=True).passed
    assert validate_radar_inputs(output, session, root, settings, require_seed_colours=False).passed


def build_artifact_in_differently_named_folder(tmp_path):
    """Build the synthetic artifact; its dataset folder name differs from its session name.

    Args:
        tmp_path: pytest temporary directory.

    Returns:
        (artifact directory, dataset directory, split settings, extraction session name).
    """
    dataset_directory, settings, session_config, calibration, options, _ = synthetic_artifact(tmp_path)
    extraction_session = session_config["session"]["name"]
    # The premise of every test below: folder name and extraction session differ.
    assert dataset_directory.name != extraction_session
    artifact_directory = tmp_path / "anchors"
    build_unpainted_artifact(dataset_directory, session_config, settings, options, artifact_directory, calibration)
    return artifact_directory, dataset_directory, settings, extraction_session


def test_artifact_verifies_when_named_by_its_dataset_folder(tmp_path):
    """The dataparser passes the folder name; the artifact's session tag is the extraction session."""
    artifact_directory, dataset_directory, settings, extraction_session = (
        build_artifact_in_differently_named_folder(tmp_path))
    _, metadata = load_verified_anchors(artifact_directory, dataset_directory, dataset_directory.name, settings)
    # The tag stays the extraction session; only the caller's naming differs.
    assert metadata["session"] == extraction_session


def test_artifact_still_verifies_when_named_by_its_extraction_session(tmp_path):
    """The builder's own check passes the extraction session; that must keep working."""
    artifact_directory, dataset_directory, settings, extraction_session = (
        build_artifact_in_differently_named_folder(tmp_path))
    load_verified_anchors(artifact_directory, dataset_directory, extraction_session, settings)


def test_artifact_refuses_a_name_of_neither_the_folder_nor_the_session(tmp_path):
    """A caller naming another dataset is refused even though the artifact itself is intact."""
    artifact_directory, dataset_directory, settings, extraction_session = (
        build_artifact_in_differently_named_folder(tmp_path))
    unrelated_name = f"{dataset_directory.name}_{extraction_session}_other"
    with pytest.raises(ValueError, match="requested for session"):
        load_verified_anchors(artifact_directory, dataset_directory, unrelated_name, settings)


def test_artifact_with_a_session_tag_other_than_the_manifest_is_refused(tmp_path):
    """The tag is compared with the dataset manifest; its checksum covers only the npz, so this is the guard."""
    artifact_directory, dataset_directory, settings, extraction_session = (
        build_artifact_in_differently_named_folder(tmp_path))
    metadata_path = artifact_directory / "radar_inputs.json"
    metadata = json.loads(metadata_path.read_text())
    # Retag the artifact with the folder name: a name the caller may use, but not the extraction session.
    metadata["session"] = dataset_directory.name
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="tags do not match"):
        load_verified_anchors(artifact_directory, dataset_directory, dataset_directory.name, settings)


def test_contract_passes_when_named_by_the_dataset_folder(tmp_path):
    """Scripts 06/07 and run_variant's gates pass the dataset folder name to the contract."""
    artifact_directory, dataset_directory, settings, _ = build_artifact_in_differently_named_folder(tmp_path)
    report = validate_radar_inputs(artifact_directory, dataset_directory.name, dataset_directory, settings,
                                   require_seed_colours=False)
    assert report.passed, report.to_markdown()


def test_zero_persistent_anchors_raise_a_clear_error(tmp_path, monkeypatch):
    """No anchors after the persistence filter stops the build with a named error."""
    from viking_splatad.radar_init import build as build_module

    monkeypatch.setattr(build_module, "persistent_anchors", lambda *arguments: {"means": np.empty((0, 3))})
    root, settings, config, calibration, options, _ = synthetic_artifact(tmp_path)
    with pytest.raises(ValueError, match="no persistent radar anchors"):
        build_module.build_unpainted_artifact(root, config, settings, options, tmp_path / "out", calibration)


CAMERA_A_STAMP_NS = 100
CAMERA_B_STAMP_NS = 200


def _two_camera_frames():
    """Two cameras, one train frame each, with distinct stamps."""
    return [
        SplitFrame(sensor="cam_a", kind="camera", split="train", frame_index=0,
                   timestamp_ns=CAMERA_A_STAMP_NS, time_s=0.0, file="a.jpg"),
        SplitFrame(sensor="cam_b", kind="camera", split="train", frame_index=0,
                   timestamp_ns=CAMERA_B_STAMP_NS, time_s=0.0, file="b.jpg"),
    ]


def _record(camera, stamps):
    """Painting record carrying only the keys the validator reads."""
    return {"camera": camera, "camera_stamps_ns": list(stamps)}


def test_stamp_of_another_cameras_train_frame_is_refused():
    """A train frame of cam_b cannot be the source of a painting recorded for cam_a."""
    frames = _two_camera_frames()
    rgb = np.zeros((1, 3), dtype=np.uint8)
    validate_painting_record(_record("cam_a", [CAMERA_A_STAMP_NS]), 1, frames, rgb)
    with pytest.raises(ValueError, match="train frames"):
        validate_painting_record(_record("cam_a", [CAMERA_B_STAMP_NS]), 1, frames, rgb)


def test_unpainted_stamp_must_hold_exactly_neutral_grey():
    """Rows with stamp -1 must be NEUTRAL_GREY_RGB; any other colour there is refused."""
    frames = _two_camera_frames()
    grey_rows = np.tile(NEUTRAL_GREY_RGB, (1, 1))
    validate_painting_record(_record("cam_a", [-1]), 1, frames, grey_rows)
    off_grey_rows = grey_rows.copy()
    off_grey_rows[0, 0] += 1
    with pytest.raises(ValueError, match="grey"):
        validate_painting_record(_record("cam_a", [-1]), 1, frames, off_grey_rows)
    # A painted row may hold any colour, grey included.
    validate_painting_record(_record("cam_a", [CAMERA_A_STAMP_NS]), 1, frames, off_grey_rows)


def test_corrupt_npz_with_matching_checksum_fails_the_report(tmp_path):
    """A truncated radar_seeds.npz whose recorded checksum matches gives a failed check, not BadZipFile."""
    root, settings, output, session = build_unpainted(tmp_path)
    # Truncating a real archive keeps the zip magic but loses the central directory (BadZipFile).
    intact_bytes = (output / "radar_seeds.npz").read_bytes()
    (output / "radar_seeds.npz").write_bytes(intact_bytes[: len(intact_bytes) // 2])
    metadata = json.loads((output / "radar_inputs.json").read_text())
    metadata["artifact_sha256"] = file_sha256(output / "radar_seeds.npz")
    (output / "radar_inputs.json").write_text(json.dumps(metadata))
    report = validate_radar_inputs(output, session, root, settings, require_seed_colours=False)
    assert not report.passed


def test_list_top_level_metadata_fails_the_report(tmp_path):
    """radar_inputs.json holding a list gives a failed check, not AttributeError."""
    root, settings, output, session = build_unpainted(tmp_path)
    (output / "radar_inputs.json").write_text(json.dumps([1, 2, 3]))
    report = validate_radar_inputs(output, session, root, settings, require_seed_colours=False)
    assert not report.passed
