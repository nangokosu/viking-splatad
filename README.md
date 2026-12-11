# Seeing Through Tall Grass: 4D Radar-Guided Gaussian Splatting for Forest Scene Reconstruction

Khai Nguyen, Dorsa Molaverdikhani, Neel Joshi (University of Toronto)

[Paper (PDF)](docs/Seeing-Through-Tall-Grass-paper.pdf) | [Poster (PDF)](docs/proposal/Viking-Forest-Poster-Obstacles-v2-3d.pdf)

## TL;DR

- We add 4D imaging radar to the LiDAR+camera Gaussian-splatting model SplatAD in two ways: radar-seeded Gaussians at initialization, and a label-free opacity loss near radar anchors.
- Radar initialization alone lowers obstacle recall of the Gaussian occupancy in both recordings (May short grass, June tall grass).
- Radar initialization plus the opacity loss raises recall and IoU in both recordings, with a precision cost in May and no separated precision change in June.
- Rendered-LiDAR occupancy shows no separated gain, and the camera metrics are mixed.
- The evidence is one forest site, two recordings, and five repeats per variant at a fixed seed, so the repeat ranges reflect GPU nondeterminism only.

## Summary of the paper

**Problem.** Tall grass can hide obstacles (tree trunks, rocks, bushes) from cameras and LiDAR, which leaves gaps in 3D forest reconstructions. 4D imaging radar can provide complementary geometric information about obstacles obscured by vegetation, but its limited spatial resolution adds localization uncertainty. We ask whether feeding radar into a LiDAR+camera Gaussian-splatting model (SplatAD) improves obstacle reconstruction. Data: the Viking Hill dataset (co-registered camera, 32-beam LiDAR, 4D radar, annotated 3D obstacle cuboids at one forest site).

**Method.** Radar is never rendered and never a SplatAD sensor; it enters only through radar anchors.
1. *Radar anchors.* Static radar returns are selected with a Doppler check and aligned in time (clock offset and drift fitted against the pose-derived velocity). Each detection gets a covariance from its radar resolution cell (range, azimuth, elevation) plus timestamp uncertainty. Detections are pooled in map-frame voxels, and a voxel becomes an anchor only if enough distinct sweeps support it (sweep persistence). Anchor means and covariances are built offline in the map frame from the training split only.
2. *Radar-seeded Gaussians (radar init).* One trainable static Gaussian per anchor is appended to SplatAD's usual initial Gaussians. Its shape comes from the anchor covariance and its colour is painted from the nearest training camera images.
3. *Radar opacity loss (radar init + loss).* Anchors stay fixed during training. In each LiDAR batch, the Gaussians whose means fall inside an anchor ellipsoid (a Mahalanobis gate at the 0.95 chi-square quantile) are encouraged to be opaque. The loss weight is calibrated once at step zero against SplatAD's own opacity regularizer.

**Evaluation.** The scene is cut into cubic cells of 0.522 m. For each cell, the Gaussian opacities give an occupancy score, and a cell counts as occupied above a threshold t (main analysis t = 0.5, check at t = 0.8). Occupancy is scored against annotated obstacle cuboids (trunks, rocks, bushes) by recall, precision and IoU, pooled over cells. The ground-truth cuboids are used only for scoring. We also score occupancy of LiDAR sweeps rendered at held-out poses (rendered-LiDAR occupancy) and report LiDAR render metrics and camera metrics (PSNR, SSIM, LPIPS).

**Design.** Three variants (SplatAD baseline, radar init, radar init + loss) on two recordings (May with short grass, June with tall grass), each trained 5 times at a fixed seed (30 runs). Each recording has its own frame split. A difference between variants is called separated only when their repeat [min, max] ranges are disjoint. The comparison is descriptive, with no significance claims.

## Key results

- At t = 0.5, radar init alone lowers Gaussian-occupancy obstacle recall in both recordings, with separated ranges.
- Radar init + loss raises recall and IoU over the SplatAD baseline in both recordings with separated ranges; the recall gain is larger in May than in June, and the sessions are not aligned, so the paper does not read the difference as an effect of grass height.
- Precision drops in May with radar init + loss (separated) and does not change with separated ranges in June.
- The stricter threshold t = 0.8 preserves the recall result (second table below).
- Rendered-LiDAR occupancy shows no separated gain for the combined method, the LiDAR render metrics are mixed, and the camera metrics are mixed (for the combined method, LPIPS is lower than the baseline in both recordings while SSIM and PSNR are slightly lower).
- Limitations: one forest site, two recordings, a fixed seed; the repeat ranges reflect GPU nondeterminism only (not seed, data or site variation); there is no control for the anchor source, so the gain cannot be attributed to radar information rather than to the added opacity term; improved recall does not establish accurate obstacle localization.

Arm names follow the paper: "SplatAD baseline", "radar init", "radar init + loss". The code and the report files keep the config key `stock` for the baseline arm; the figures label it "SplatAD baseline" (display label `arm_labels` in `configs/eval.yaml`). Cells are mean [min, max] over 5 repeats unless noted. Every number below is copied from the committed script-20 summaries in `reports/gaussian_occupancy/`. The [min, max] ranges of every metric (paper Tables 3-4) are in `reports/gaussian_occupancy/<session>/gaussian_occupancy_summary.json`, under `arms.<profile>.metrics.<class>/<P1|P2@0.5|P2@0.8>/<recall|precision|iou>/<mean|pooled>` (and `quality/image/<psnr|ssim|lpips>`, `quality/lidar_render/<metric>`), each with the keys `min`, `max`, `mean`, `std`, `n` and `undefined`.

### Gaussian occupancy of obstacles, t = 0.5

| Recording | Metric | SplatAD baseline | radar init | radar init + loss |
|---|---|---|---|---|
| May (short grass) | recall | 0.278 [0.275, 0.283] | 0.221 [0.218, 0.225] | 0.370 [0.366, 0.374] |
| May (short grass) | precision | 0.838 [0.834, 0.843] | 0.810 [0.805, 0.817] | 0.758 [0.749, 0.762] |
| May (short grass) | IoU | 0.264 [0.261, 0.268] | 0.210 [0.208, 0.215] | 0.331 [0.328, 0.333] |
| June (tall grass) | recall | 0.342 [0.336, 0.351] | 0.312 [0.310, 0.314] | 0.380 [0.376, 0.383] |
| June (tall grass) | precision | 0.789 [0.783, 0.796] | 0.784 [0.778, 0.788] | 0.796 [0.790, 0.801] |
| June (tall grass) | IoU | 0.313 [0.309, 0.320] | 0.287 [0.285, 0.290] | 0.346 [0.342, 0.349] |

Source: `reports/gaussian_occupancy/may_short_grass/gaussian_occupancy_summary.md` lines 67-69 and `reports/gaussian_occupancy/june_tall_grass/gaussian_occupancy_summary.md` lines 67-69 (section "obstacles, P2 occupied at >= 0.5").

Gap, radar init + loss minus SplatAD baseline, pooled recall at t = 0.5: May 0.092 (separated), June 0.038 (separated) (`gaussian_occupancy_summary.md` line 160 of each session).

### Gaussian occupancy of obstacles, t = 0.8

| Recording | Metric | SplatAD baseline | radar init | radar init + loss |
|---|---|---|---|---|
| May (short grass) | recall | 0.244 [0.241, 0.247] | 0.190 [0.187, 0.193] | 0.326 [0.324, 0.327] |
| May (short grass) | precision | 0.863 [0.859, 0.866] | 0.831 [0.827, 0.834] | 0.772 [0.768, 0.774] |
| May (short grass) | IoU | 0.234 [0.232, 0.237] | 0.183 [0.180, 0.186] | 0.297 [0.296, 0.298] |
| June (tall grass) | recall | 0.304 [0.302, 0.307] | 0.276 [0.274, 0.279] | 0.338 [0.335, 0.341] |
| June (tall grass) | precision | 0.813 [0.806, 0.821] | 0.803 [0.798, 0.807] | 0.823 [0.820, 0.826] |
| June (tall grass) | IoU | 0.284 [0.282, 0.286] | 0.259 [0.256, 0.261] | 0.315 [0.312, 0.318] |

Source: the same files, lines 75-77 (section "obstacles, P2 occupied at >= 0.8").

### Rendered-LiDAR occupancy of obstacles, t = 0.5 (mean ± std over 5 repeats)

| Recording | Metric | SplatAD baseline | radar init | radar init + loss |
|---|---|---|---|---|
| May (short grass) | Recall (pooled) | 0.299 ± 0.001 | 0.273 ± 0.002 | 0.298 ± 0.002 |
| May (short grass) | Precision (pooled) | 0.680 ± 0.004 | 0.660 ± 0.004 | 0.673 ± 0.003 |
| June (tall grass) | Recall (pooled) | 0.322 ± 0.003 | 0.311 ± 0.003 | 0.329 ± 0.003 |
| June (tall grass) | Precision (pooled) | 0.644 ± 0.003 | 0.640 ± 0.003 | 0.644 ± 0.002 |

Source: both summaries, lines 252 and 254 (rows `P1/recall/pooled`, `P1/precision/pooled`). The summaries label rendered-LiDAR occupancy "P1" and Gaussian occupancy "P2"; see `reports/gaussian_occupancy/terminology.md`.

### LiDAR render metrics (mean ± std over 5 repeats, lower is better)

| Recording | Metric | SplatAD baseline | radar init | radar init + loss |
|---|---|---|---|---|
| May (short grass) | Chamfer, expected range | 1.039 ± 0.039 | 1.808 ± 0.113 | 0.978 ± 0.010 |
| May (short grass) | Chamfer, median range | 1.012 ± 0.051 | 1.724 ± 0.132 | 1.054 ± 0.312 |
| May (short grass) | Depth squared error (median) | 0.004 ± 0.000 | 0.005 ± 0.000 | 0.006 ± 0.000 |
| June (tall grass) | Chamfer, expected range | 0.739 ± 0.021 | 0.821 ± 0.038 | 0.703 ± 0.019 |
| June (tall grass) | Chamfer, median range | 0.868 ± 0.074 | 0.875 ± 0.034 | 1.626 ± 0.315 |
| June (tall grass) | Depth squared error (median) | 0.037 ± 0.000 | 0.041 ± 0.001 | 0.040 ± 0.000 |

Source: both summaries, lines 750-752 (rows `lidar_render/chamfer_distance`, `lidar_render/median_chamfer_distance`, `lidar_render/depth_median_l2`).

### Camera metrics on held-out frames (mean ± std over 5 repeats; higher PSNR and SSIM, lower LPIPS is better)

| Recording | Metric | SplatAD baseline | radar init | radar init + loss |
|---|---|---|---|---|
| May (short grass) | PSNR | 18.215 ± 0.050 | 17.849 ± 0.061 | 18.118 ± 0.042 |
| May (short grass) | SSIM | 0.535 ± 0.000 | 0.531 ± 0.001 | 0.523 ± 0.000 |
| May (short grass) | LPIPS | 0.637 ± 0.001 | 0.653 ± 0.002 | 0.602 ± 0.001 |
| June (tall grass) | PSNR | 15.917 ± 0.035 | 15.861 ± 0.040 | 15.887 ± 0.012 |
| June (tall grass) | SSIM | 0.413 ± 0.000 | 0.410 ± 0.000 | 0.408 ± 0.000 |
| June (tall grass) | LPIPS | 0.688 ± 0.002 | 0.707 ± 0.003 | 0.635 ± 0.001 |

Source: both summaries, lines 742-744 (rows `image/psnr`, `image/ssim`, `image/lpips`).

## Figures

Threshold curves: recall and precision of obstacle occupancy against the occupancy threshold, with the min-max band over the repeats.

| May (short grass) | June (tall grass) |
|---|---|
| ![May threshold curves](reports/gaussian_occupancy/figures/may_short_grass/threshold_curves_scene.png) | ![June threshold curves](reports/gaussian_occupancy/figures/june_tall_grass/threshold_curves_scene.png) |

Hit difference: obstacle cells hit only by radar init + loss, only by the baseline, or by both (median repeat of each arm).

| May (short grass) | June (tall grass) |
|---|---|
| ![May hit difference](reports/gaussian_occupancy/figures/may_short_grass/hit_difference_scene.png) | ![June hit difference](reports/gaussian_occupancy/figures/june_tall_grass/hit_difference_scene.png) |

Interactive Gaussian splat scenes: [Gaussian splat scene 1](https://superspl.at/scene/0e819792), [Gaussian splat scene 2](https://superspl.at/scene/ef0ef96d).

## Reproduce

Run outputs (checkpoints, renders) are not distributed; you rebuild them from the public dataset. The campaign is 30 runs of 20,001 iterations each.

Clone the repository with git (do not download a zip): `scripts/run_variant.py` records the git commit of each run.

The committed results in `reports/` were produced from the 30 campaign runs before the repository was cleaned up: 28 runs carry code commit `17bb7a1` in their run id and 2 June runs (`june_scene_a_cam` and `june_scene_a_radar_init_loss_cam`, one each) carry `c28a956`. The commits between them changed no training code, only evaluation scripts and the cluster node list. The clean-up removed only internal tooling and was verified not to change training behaviour.

**Prerequisites**
- Docker and an NVIDIA GPU with the NVIDIA container toolkit. The paper's runs used an RTX A6000 (compute capability 8.6). The image compiles CUDA kernels for the architectures in the `CUDA_ARCHITECTURES` build argument (default `90;89;86;80;75` in [`docker/Dockerfile.splatad`](docker/Dockerfile.splatad)); pass your GPU's capability without the dot (for example `86`) to build faster and smaller.
- [uv](https://docs.astral.sh/uv/) for the CPU steps: `uv sync --locked --extra dev`.
- Disk space for the raw bag chunks and the extracted datasets.

**Steps** (replace `may_short_grass` with `june_tall_grass` for the second recording; session configs: [May](configs/sessions/may_short_grass.yaml), [June](configs/sessions/june_tall_grass.yaml))

1. Build the image (details in [docker/README.md](docker/README.md)):
   ```bash
   docker build --platform linux/amd64 -f docker/Dockerfile.splatad --build-arg CUDA_ARCHITECTURES="86" -t viking-splatad:cu118 .
   ```
2. Fetch the bag chunks of the session from the Viking Hill Zenodo archive, plus calibration and labels ([`scripts/00_fetch_chunk.py`](scripts/00_fetch_chunk.py)). The chunks are May 7-9 and June 20-22:
   ```bash
   uv run python scripts/00_fetch_chunk.py --config configs/sessions/may_short_grass.yaml --chunks 7 8 9 --fetch-calibration
   uv run python scripts/00_fetch_chunk.py --config configs/sessions/june_tall_grass.yaml --chunks 20 21 22 --fetch-calibration
   ```
3. Extract the intermediate dataset with the session YAML's pinned `window.chunk_files`; never pass `--chunks` and never reuse an old output directory ([`scripts/03_extract.py`](scripts/03_extract.py)):
   ```bash
   uv run python scripts/03_extract.py --config configs/sessions/may_short_grass.yaml
   ```
4. Extract the ground-truth cuboids, kept apart from the training inputs and used only for evaluation ([`scripts/05_extract_cuboids.py`](scripts/05_extract_cuboids.py)):
   ```bash
   uv run python scripts/05_extract_cuboids.py --config configs/sessions/may_short_grass.yaml
   ```
5. Validate the SplatAD input contract ([`scripts/06_validate_contract.py`](scripts/06_validate_contract.py)); exit code 0 means every check passed:
   ```bash
   uv run python scripts/06_validate_contract.py --dataset data/intermediate/may_short_grass
   ```
6. Build the radar anchor artifact once per session; the profile named here serves both radar variants of that session ([`scripts/07_build_radar_seeds.py`](scripts/07_build_radar_seeds.py), settings in [`configs/radar/radar_anchors.yaml`](configs/radar/radar_anchors.yaml)):
   ```bash
   uv run python scripts/07_build_radar_seeds.py --dataset data/intermediate/may_short_grass --session may_short_grass --profile may_scene_a_radar_init
   uv run python scripts/07_build_radar_seeds.py --dataset data/intermediate/june_tall_grass --session june_tall_grass --profile june_scene_a_radar_init_cam
   ```
7. Check that your dataset yields the committed reference split ([`scripts/16_check_reference_split.py`](scripts/16_check_reference_split.py), records in [`configs/reference_splits/`](configs/reference_splits/)). Exit code 0 means identical:
   ```bash
   uv run python scripts/16_check_reference_split.py --session may_short_grass
   ```
8. Train inside the image with [`scripts/run_variant.py`](scripts/run_variant.py), one run per call. The six profiles are in [`configs/profiles.yaml`](configs/profiles.yaml):
   - May: `may_scene_a` (baseline), `may_scene_a_radar_init`, `may_scene_a_radar_init_loss`
   - June: `june_scene_a_cam` (baseline), `june_scene_a_radar_init_cam`, `june_scene_a_radar_init_loss_cam`

   ```bash
   docker run --rm --gpus all --platform linux/amd64 \
     -e GIT_CONFIG_COUNT=1 -e GIT_CONFIG_KEY_0=safe.directory -e GIT_CONFIG_VALUE_0=/workspace/viking-splatad \
     -v "$PWD":/workspace/viking-splatad -w /workspace/viking-splatad \
     viking-splatad:cu118 \
     python scripts/run_variant.py --session may_short_grass --profile may_scene_a_radar_init_loss
   ```
   The objective settings are the upstream SplatAD defaults at the NeuRAD Studio commit pinned in the Dockerfile; this repository does not set them. Camera: L1 weight 0.8 plus 1 - SSIM weight 0.2. LiDAR: trimmed absolute range error 0.1 (the largest 5% of residuals excluded), intensity MSE 1, line-of-sight opacity 0.1, ray-drop BCE 0.1. MCMC scale penalty 0.001 and opacity penalty 0.005 (paper Sec. 4.3).

   Run each of the 6 profiles 5 times (each call writes a new `runs/<run_id>/` and appends a row to `runs/submitted.tsv`, which script 20 reads to group repeats into arms). For a quick smoke test add `--max-num-iterations 200` (the evaluation cadence is re-derived from it); `--dry-run` prints the job variables and stops. The run checks the contract, the reference split and the radar anchor split before it trains.
9. Evaluate (all on the host with `uv`; script 19 starts the image itself to read the checkpoint, so it needs no GPU):
   ```bash
   uv run python scripts/24_build_scored_cells.py --session may_short_grass
   uv run python scripts/19_eval_gaussian_occupancy.py runs/<run_id> [runs/<run_id> ...]
   uv run --project viz python scripts/26_occupancy_figures.py --session may_short_grass
   uv run python scripts/20_summarize_gaussian_occupancy.py --session may_short_grass runs/<run_id> [runs/<run_id> ...]
   uv run python scripts/21_compare_sessions.py reports/gaussian_occupancy/may_short_grass/gaussian_occupancy_summary.json reports/gaussian_occupancy/june_tall_grass/gaussian_occupancy_summary.json
   ```
   Scripts: [24](scripts/24_build_scored_cells.py) (scored cells), [19](scripts/19_eval_gaussian_occupancy.py) (per-run occupancy; `--no-viz` skips the PyVista picture), [26](scripts/26_occupancy_figures.py) (figures; script 20 needs its `figures_manifest.json`, so run 26 before 20), [20](scripts/20_summarize_gaussian_occupancy.py) (per-session summary over the repeats), [21](scripts/21_compare_sessions.py) (both sessions; writes `terminology.md`).

Fig. 3 of the paper (camera renders) is assembled by hand from each run's `renders/test/gt-rgb/` and `renders/test/rgb/` images; no script produces it.

**Reading the results.** Compare arms by the gap between their means against the min-max spread over the repeats. SplatAD training is not bit-deterministic on GPU, so your re-runs will not match the numbers above exactly, and compare your repeats to the ranges above rather than to single digits.

## Tests

Run the full suite inside the reference image (never the host Python):

```bash
scripts/test_in_image.sh
```

## Repository layout

```
configs/      session configs, run profiles, eval settings, radar anchor settings, reference splits
docker/       Dockerfile.splatad (single recipe and source of all pins), constraints.txt, README.md
docs/         paper PDF and poster PDF
reports/      committed script-20 summaries, figures and terminology of the results
scripts/      numbered pipeline scripts (fetch, extract, radar seeds, training, evaluation, figures), run_variant.py, test_in_image.sh
src/          the viking_splatad package (extraction, contract, radar anchors, SplatAD extensions, evaluation, viz)
tests/        unit, contract and integration tests
viz/          isolated PyVista/matplotlib environment for the viewer and figures
```

Contributor rules are in [CLAUDE.md](CLAUDE.md).
