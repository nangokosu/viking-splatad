# CLAUDE.md — viking-splatad

Contributor rules for this repository (for people and coding agents). `AGENTS.md` is a symlink to this file. Edit `CLAUDE.md` only.

Goal: answer the research question of the paper (`docs/Seeing-Through-Tall-Grass-paper.pdf`): *does adding 4D radar to LiDAR+camera SplatAD improve tree-trunk and obstacle reconstruction when tall grass occludes them?*

Current scope: **Scene A**, a region with tree trunks, low grass in May and high grass in June. It covers 3 consecutive bag chunks per run (May 7–9, June 20–22), chosen by guess and check. Three variants on each of the two sessions (`may_short_grass`, `june_tall_grass`), each trained 5 times, make the 30-run repeat campaign, each run a separate training job:
- **stock** (the paper's "SplatAD baseline"): `splatad`, no radar.
- **radar init:** `splatad-radar-init`. Radar anchors are appended as seed Gaussians with camera-painted colours; no radar loss.
- **radar init + loss:** `splatad-radar-init-lidar`. The same seeds, plus a label-free radar opacity loss near the anchors.

Both sessions train with the camera (photometric) loss. May's campaign profiles are `may_scene_a{,_radar_init,_radar_init_loss}`. June's are the `june_scene_a{,_radar_init,_radar_init_loss}_cam` profiles (`train_lidar_only: false`). Radar is **never rendered**.

Evaluation: the whole scene (recall, precision and IoU of Gaussian occupancy for the class group `obstacles`, each class beside it, with the rendered-LiDAR view), plus image and LiDAR-render metrics (scripts 24 → 19 → 20 → 21, and 26 for the figures). Compare arms only by the gap against the spread over the repeats.

**No May ↔ June mapping:** no ICP and no cross-run alignment.

SplatAD terms and metric definitions: `reports/gaussian_occupancy/terminology.md`.

## General code rules (every language, every contributor and agent)
1. **Comments:** the math or algorithm explained where used (formulas, invariants, complexity). Precise and concise: no restating obvious code, no filler. Docstrings and inline step comments are not required.
2. **Names:** unambiguous and descriptive of the role. No single-letter or vague names (`i`, `s`, `tmp`, `x`), loop indices included: `row_index`, not `i`.
3. **Values:** every number is computed, measured or derived from config/data, never hardcoded or guessed. When a hardcoded value is truly unavoidable, a comment justifies it.
4. **Bash:** simple single or `&&`/`;`-chained commands rather than `for`/`while`/`if` constructs when an equivalent simpler form exists.
5. **Personal information:** never put an email, name, account ID, username, password or token into repo files or outbound requests (headers, URLs, query strings, bodies).
6. **Machine-specific settings:** never commit settings that only apply to one person's machine (absolute paths, local tool or editor config). Keep them in a gitignored local file.

## Project rules
1. Every conversion/calibration function is decorated `@transform("T<n>", "<description>")` (see `src/viking_splatad/registry.py`).
2. Every registered transform has at least one unit test marked `@pytest.mark.covers("T<n>")`. `tests/test_traceability.py` enforces this statically.
3. Unit tests use synthetic known-answer input; expected values are computed in the test from first principles.
4. Converter output must satisfy the SplatAD input contract (`src/viking_splatad/contract/splatad_contract.py`); never start a training run without a passing contract report (`scripts/06_validate_contract.py`; `scripts/run_variant.py` checks it again).
5. Radar is never a SplatAD *sensor* and never rendered: `radars=()` stays empty because SplatAD asserts there are no radars. It enters SplatAD **only** as the `radar_seeds` metadata:
   - built offline in the map frame (`src/viking_splatad/radar_init/`, `scripts/07_build_radar_seeds.py`);
   - transformed into the dataparser frame only by `VikingHillDataParser`, for the train split only;
   - gated by the contract.

   The seeds serve two purposes: extra Gaussians at init, and the anchors of the label-free opacity loss. Raw radar is otherwise only a sidecar for alignment diagnostics.
6. Ground-truth cuboids stay separate from SplatAD inputs (`data/gt/`) and are used only for evaluation (occupancy, trunk mask). They never become seeds, seed filters or loss targets.
7. SplatAD training and rendering need CUDA, so they run only inside the reference image on an NVIDIA GPU (`scripts/run_variant.py`, see `docker/README.md`). Everything else (tests, conversion, evaluation of fetched runs) runs on the host with `uv run ...`.
8. Network fetches use an anonymous identifier (e.g. `viking-splatad/0.1`); no personal info in headers, URLs or bodies.
9. **Tests always run in the reference image**, never on the host Python, so that results are reproducible and no test is skipped for a missing package. Use `scripts/test_in_image.sh` (full suite), or `scripts/test_in_image.sh python -m pytest -q <test file>` for one file. A skip other than a test's own "nothing to check" skip (today only `test_traceability.py`'s "0 transforms pending") is a defect to fix, not to accept. Other Python (conversion, scripts) uses the project venv: `uv sync --locked --extra dev`, then `uv run ...` (`.python-version` pins the Python minor and `uv.lock` the libraries). Every import must be declared in `pyproject.toml`.
   **Extraction:** run `scripts/03_extract.py` with the session YAML's pinned `window.chunk_files`. Never pass `--chunks` and never reuse an old output directory: the camera/lidar parameters are derived from the first chunk processed and cached in `derived.json`, so a different chunk set silently changes the dataset.
10. **Reproducibility (core goal):** `docker/Dockerfile.splatad` is the single recipe and the source of every pin: git by full SHA, pip by `docker/constraints.txt`, toolchain versions. Build the image from the committed recipe with the command in `docker/README.md`, tag it `viking-splatad:cu118`, and rebuild it after any recipe change. The image is never shipped as a binary. **SplatAD's run-to-run noise is accepted**: we do not change gsplat, tcnn or SplatAD kernels to make them deterministic. Measured on a smoke window (3000 steps), identical-seed runs agree to <1% on PSNR/SSIM/LPIPS but differ by 10–340% on chamfer and relative-depth metrics. So no comparison between variants (or any other) is read without repeats: compare the gap between arms to the spread within an arm. New dependencies go into the Dockerfile and `docker/constraints.txt`.
11. **Eval is accompanied by its picture:** every semantic-occupancy evaluation (`scripts/13_eval_semantic_occupancy.py`) draws its pooled test sweeps as a voxel precision map with `scripts/15_view_pose_pyvista.py` by default (opt-out `--no-viz`; a failed drawing is reported, never silent). PyVista is declared in the isolated `viz/pyproject.toml`. A new evaluation metric gets a matching view in the same change. The viewer calls the evaluation's own functions (`src/` viz code imports `src/` eval code, never the reverse).
12. **Reference splits (comparability across people and machines):** the comparison between variants is valid only if every run of a session trains and tests on the same frames. The split has no randomness, but it depends on the extracted data, so the committed record `configs/reference_splits/<session>.json` pins it: the test and guard frames of each sensor, identified by `timestamp_ns` (never by frame index or file name), plus the settings that produce it. `scripts/16_check_reference_split.py --session <s>` rebuilds the split from the dataset and compares; `scripts/run_variant.py` runs the same check and refuses a run on a different split. Never change a session's `window`, `split` settings, or the extraction in a way that moves frames without regenerating the record (`--write-from-run <run dir>`, from a successful run) in the same change; arms that were run on the old record are then no longer comparable and must be re-run.

## Tests and changes
- After modifying anything under `src/`, `tests/`, `scripts/` or `configs/`, run the tests in the reference image (rule 9).
- **Tests are the spec; the burden is on the module.** When a test fails, fix the module. Modify an existing test only when it is wrong (e.g. its expected value contradicts first-principles math or the documented SplatAD contract), and state the reason in the commit message. Never loosen a tolerance, drop an assertion, skip, or delete an existing test to get green. Add a new test only for new behavior that no existing test covers (no tests of argument parsing, wiring, prose or layout). Deleting a test is allowed when the code it tests was deleted or when it duplicates another test; the commit message names the test and the reason.
