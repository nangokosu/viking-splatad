"""One-off audit: every number in paper/sec/4_experiments.tex, 5_results.tex and 6_future_work.tex
must be traceable to paper/generated/section_numbers.md or to a named verified setting value."""
import re
import sys
from decimal import Decimal
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SECTION_FILES = [
    REPO_ROOT / "paper/sec/4_experiments.tex",
    REPO_ROOT / "paper/sec/5_results.tex",
    REPO_ROOT / "paper/sec/6_future_work.tex",
]
SPLIT_TABLE_FILE = REPO_ROOT / "paper/sec/4_experiments.tex"
NUMBERS_FILE = REPO_ROOT / "paper/generated/section_numbers.md"
SPLIT_TABLE_LABEL = "tab:scene-splits"

NUMBER_PATTERN = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
# Commands whose arguments hold no reported numbers (paths, keys, widths, spacing).
IGNORED_COMMAND_PATTERN = re.compile(
    r"\\(?:input|label|ref|cite[a-z]*|includegraphics|setlength|begin\{subfigure\})\s*(?:\[[^\]]*\])?\s*(?:\{[^}]*\})+"
    r"|\\(?:textwidth|linewidth)"
)

# Verified settings, from writing-rules.md "Verified facts" plus the loss weights "as in the
# current text" (the rules mark them all verified but do not list them).
VERIFIED_SETTING_VALUES = {
    "gpu_count": "1", "python_version": "3.10.12", "pytorch_version": "2.0.1", "cuda_version": "11.8",
    "neurad_studio_revision": "8ba9b511", "rasterizer_revision": "6e31ad76",
    "iterations": "20001", "last_step": "20000", "scheduling_horizon_steps": "30000",
    "eval_every_steps": "400", "checkpoint_every_steps": "2000", "seed": "42",
    "cell_edge_m": "0.522", "scored_range_quantile_pct": "99.99",
    "scored_range_may_m": "56.18", "scored_range_june_m": "40.18", "vertical_fov_deg": "44.8",
    "mahalanobis_limit": "3", "main_threshold": "0.5", "check_threshold": "0.8",
    "threshold_count": "15", "threshold_min": "0.2", "threshold_max": "0.9", "threshold_step": "0.05",
    "median_ray_transmittance": "0.5", "two_radar_methods": "2",
    "loss_weight_l1": "0.8", "loss_weight_ssim": "0.2", "loss_weight_range": "0.1",
    "loss_weight_intensity": "1", "loss_weight_los_opacity": "0.1", "loss_weight_ray_drop": "0.1",
    "range_loss_trimmed_pct": "5", "mcmc_scale_weight": "0.001", "mcmc_opacity_weight": "0.005",
    "radar_gate_quantile": "0.95", "step_zero_ssim_unit": "10",
    # configs/sessions/may_short_grass.yaml line 1 (recording year) and line 72 (intensity_percentile: 99.0)
    "recording_year": "2024", "intensity_percentile": "99",
}
VERIFIED_IDENTIFIERS = [VERIFIED_SETTING_VALUES[key] for key in
                        ("neurad_studio_revision", "rasterizer_revision", "python_version")]


def load_reported_values():
    """Return the set of Decimals appearing anywhere in section_numbers.md, sign dropped."""
    text = NUMBERS_FILE.read_text()
    body = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    return {Decimal(token.replace(",", "")) for token in NUMBER_PATTERN.findall(body)}


def load_split_table_values(section_text):
    """Return Decimals of the integers inside the tab:scene-splits table."""
    table = re.search(r"\\begin\{table\}.*?\\label\{%s\}.*?\\end\{table\}" % re.escape(SPLIT_TABLE_LABEL), section_text, re.S)
    if table is None:
        return set()
    rows = re.findall(r"^(?:May|June) &.*$", table.group(0), re.M)
    return {Decimal(token) for row in rows for token in re.findall(r"\b\d+\b", row)}


def audit_file(section_path, allowed_values):
    """Return (line_number, token, line_text) for each number in the file not in allowed_values."""
    unmatched = []
    for line_number, raw_line in enumerate(section_path.read_text().splitlines(), start=1):
        line = re.sub(r"(?<!\\)%.*$", "", raw_line)  # drop LaTeX comments
        line = IGNORED_COMMAND_PATTERN.sub(" ", line)
        for identifier in VERIFIED_IDENTIFIERS:  # revisions and versions are matched as strings
            line = line.replace(identifier, " ")
        for token in NUMBER_PATTERN.findall(line):
            if Decimal(token.replace(",", "")) not in allowed_values:
                unmatched.append((line_number, token, raw_line.strip()))
    return unmatched


def main():
    """Audit both section files, print unmatched numbers, exit 1 if any."""
    reported_values = load_reported_values()
    setting_values = {Decimal(value) for value in VERIFIED_SETTING_VALUES.values() if re.fullmatch(r"\d+(?:\.\d+)?", value)}
    # The split table lives in 4_experiments.tex, but its integers may be quoted in both files.
    split_values = load_split_table_values(SPLIT_TABLE_FILE.read_text())
    allowed_values = reported_values | setting_values | split_values
    total_unmatched = 0
    for section_path in SECTION_FILES:
        for line_number, token, line_text in audit_file(section_path, allowed_values):
            total_unmatched += 1
            print(f"{section_path.relative_to(REPO_ROOT)}:{line_number}: {token}   | {line_text}")
    print(f"unmatched numbers: {total_unmatched}")
    sys.exit(1 if total_unmatched else 0)


if __name__ == "__main__":
    main()
