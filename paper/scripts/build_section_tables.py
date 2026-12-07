"""Build the paper's evaluation tables and the number sheet from the committed script-20 summaries.

Every number in the paper comes from here: it reads reports/gaussian_occupancy/<session>/
gaussian_occupancy_summary.json and configs/eval.yaml and writes, into paper/generated/,
table_occupancy.tex, table_lidar.tex, table_camera.tex (complete tabulars) and section_numbers.md.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_arm_labels import apply_paper_arm_labels  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_CONFIG_PATH = REPO_ROOT / "configs" / "eval.yaml"
SUMMARY_PATH_TEMPLATE = "reports/gaussian_occupancy/{session}/gaussian_occupancy_summary.json"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "paper" / "generated"

# Session id -> display name in the tables; rows run in this order (May then June).
SESSION_DISPLAY_NAMES = {"may_short_grass": "May", "june_tall_grass": "June"}
# Table class id -> table label (the two classes shown in table_occupancy.tex).
TABLE_CLASS_LABELS = {"obstacles": "Obstacles", "tree_trunk": "Trunks"}
# The binding P2 threshold of the paper tables (configs/eval.yaml p2_thresholds, 0.5 = even odds).
TABLE_THRESHOLD_KEY = "P2@0.5"
# Decimals in every table cell and number-sheet value (one precision, so cells never drift from the source).
DECIMALS = 3
# Fractions are also given as percent / percentage points: factor.
PERCENT_FACTOR = 100.0
# Arm pairs of the number sheet as (first arm, second arm); a comparison's gap is first - second.
ARM_PAIRS = [("radar_init", "stock"), ("radar_init_loss", "stock"), ("radar_init_loss", "radar_init")]
# Occupancy metrics (fractions) per aggregation and the keys under each class.
OCCUPANCY_METRICS = ["recall", "precision", "iou"]
AGGREGATIONS = {"pooled": "pooled", "mean over objects": "mean"}
# Quality metrics (not fractions) as (group, name) under the summary's "quality" key.
CAMERA_METRICS = [("image", "psnr"), ("image", "ssim"), ("image", "lpips")]
LIDAR_RENDER_METRICS = [("lidar_render", "chamfer_distance"), ("lidar_render", "median_chamfer_distance"),
                        ("lidar_render", "depth_median_l2"), ("lidar_render", "depth_mean_rel_l2")]
SEPARATED_FLAG = "sep"
OVERLAPPING_FLAG = "ovl"
# Column spec and header row of each table, copied verbatim from the wrappers in paper/sec/5_results.tex.
TABLE_LAYOUTS = {
    "table_occupancy.tex": ("lllccc", "Session & Class & Method & Recall & Precision & IoU \\\\"),
    "table_lidar.tex": ("llcccccc", "Session & Method & P1 Recall $\\uparrow$ & P1 Precision $\\uparrow$ & Chamfer (mean) $\\downarrow$ & "
                        "Chamfer (median) $\\downarrow$ & Depth L2 (median) $\\downarrow$ & Depth rel.\\ L2 (mean) $\\downarrow$ \\\\"),
    "table_camera.tex": ("llccc", "Session & Method & PSNR $\\uparrow$ & SSIM $\\uparrow$ & LPIPS $\\downarrow$ \\\\"),
}
CLASS_NAME_ORDER_KEY = "class_names"


class MissingKeyError(Exception):
    """A required key is missing from the config or a summary JSON."""


def require(mapping: Dict[str, Any], key: str, where: str) -> Any:
    """Return mapping[key] or raise MissingKeyError naming the key and its location.

    Args:
        mapping: Dict expected to hold the key.
        key: Required key.
        where: Human-readable location for the error message.
    Returns:
        The value stored under key.
    """
    if not isinstance(mapping, dict) or key not in mapping:
        raise MissingKeyError(f"missing key '{key}' in {where}")
    return mapping[key]


def load_inputs(repo_root: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    """Load the figures block of configs/eval.yaml and each session's summary JSON.

    Args:
        repo_root: Repository root.
    Returns:
        (figures settings with arm_order, arm_labels, campaign_profiles; session id -> summary).
    """
    eval_config = yaml.safe_load((repo_root / "configs" / "eval.yaml").read_text())
    figures = require(require(eval_config, "eval", "configs/eval.yaml"), "figures", "configs/eval.yaml eval")
    for key in ("arm_order", "arm_labels", "campaign_profiles"):
        require(figures, key, "configs/eval.yaml eval.figures")
    summaries = {}
    for session_id in SESSION_DISPLAY_NAMES:
        summary_path = repo_root / SUMMARY_PATH_TEMPLATE.format(session=session_id)
        if not summary_path.exists():
            raise MissingKeyError(f"missing summary file {summary_path}")
        summaries[session_id] = json.loads(summary_path.read_text())
    return figures, summaries


def metric_stats(summary: Dict[str, Any], figures: Dict[str, Any], session_id: str, arm: str, metric_key: str) -> Dict[str, Any]:
    """Return the {mean, std, min, max, ...} entry of one arm's metric.

    Args:
        summary: The session's summary JSON.
        figures: eval.figures settings (for the arm's campaign profile).
        session_id: Session id.
        arm: Arm key (e.g. "stock").
        metric_key: Flat metric key such as "obstacles/P2@0.5/recall/pooled".
    Returns:
        The metric's statistics dict.
    """
    profile = require(require(figures["campaign_profiles"], session_id, "campaign_profiles"), arm, f"campaign_profiles.{session_id}")
    arm_block = require(require(summary, "arms", f"{session_id} summary"), profile, f"{session_id} arms")
    return require(require(arm_block, "metrics", f"{session_id} {profile}"), metric_key, f"{session_id} {profile} metrics")


def comparison_entry(summary: Dict[str, Any], figures: Dict[str, Any], session_id: str, pair: Tuple[str, str], metric_key: str) -> Dict[str, Any]:
    """Return the comparison entry (gap, separated, ...) of an arm pair for a metric.

    Args:
        summary: The session's summary JSON.
        figures: eval.figures settings.
        session_id: Session id.
        pair: (first arm, second arm); the entry's gap is first - second.
        metric_key: Flat metric key.
    Returns:
        The comparison's metric dict.
    """
    profiles = figures["campaign_profiles"][session_id]
    first_profile, second_profile = profiles[pair[0]], profiles[pair[1]]
    for comparison in require(summary, "comparisons", f"{session_id} summary"):
        if comparison.get("first") == first_profile and comparison.get("second") == second_profile:
            return require(comparison["metrics"], metric_key, f"{session_id} comparison {first_profile} vs {second_profile}")
    raise MissingKeyError(f"missing comparison {first_profile} vs {second_profile} in {session_id} summary")


def format_cell(stats: Dict[str, Any]) -> str:
    """Format a statistics dict as ``$mean$\\,{\\scriptsize[$min$, $max$]}`` with DECIMALS decimals.

    Args:
        stats: Dict with mean, min, max.
    Returns:
        The LaTeX cell text.
    """
    mean, low, high = (f"{stats[name]:.{DECIMALS}f}" for name in ("mean", "min", "max"))
    return f"${mean}$\\,{{\\scriptsize[${low}$, ${high}$]}}"


def table_rows(figures: Dict[str, Any], summaries: Dict[str, Dict[str, Any]], row_specs: List[Tuple[str, List[str]]], row_label_cells) -> List[str]:
    """Build tabular body rows, one per (session, row spec, arm), with \\midrule between sessions.

    Args:
        figures: eval.figures settings.
        summaries: Session id -> summary.
        row_specs: (row key, metric keys of its cells) per row group inside a session.
        row_label_cells: Function (session name, row key, arm label, first row of session?) -> leading cell texts.
    Returns:
        The LaTeX lines.
    """
    lines: List[str] = []
    for session_index, session_id in enumerate(SESSION_DISPLAY_NAMES):
        if session_index > 0:
            lines.append("\\midrule")
        is_first = True
        for row_key, metric_keys in row_specs:
            for arm in figures["arm_order"]:
                cells = [format_cell(metric_stats(summaries[session_id], figures, session_id, arm, key)) for key in metric_keys]
                leading = row_label_cells(SESSION_DISPLAY_NAMES[session_id], row_key, figures["arm_labels"][arm], is_first)
                lines.append(" & ".join(leading + cells) + " \\\\")
                is_first = False
    return lines


def build_tables(figures: Dict[str, Any], summaries: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    """Build the three complete LaTeX tabulars.

    Args:
        figures: eval.figures settings.
        summaries: Session id -> summary.
    Returns:
        File name -> text.
    """
    occupancy_specs = [(class_name, [f"{class_name}/{TABLE_THRESHOLD_KEY}/{metric}/pooled" for metric in OCCUPANCY_METRICS])
                       for class_name in TABLE_CLASS_LABELS]

    def occupancy_label(session_name, class_name, arm_label, is_first):
        return [session_name if is_first else "", TABLE_CLASS_LABELS[class_name], arm_label]

    lidar_keys = [f"obstacles/P1/{metric}/pooled" for metric in ("recall", "precision")]
    lidar_keys += [f"quality/{group}/{name}" for group, name in LIDAR_RENDER_METRICS]

    def method_label(session_name, row_key, arm_label, is_first):
        return [session_name if is_first else "", arm_label]

    camera_keys = [f"quality/{group}/{name}" for group, name in CAMERA_METRICS]
    bodies = {
        "table_occupancy.tex": table_rows(figures, summaries, occupancy_specs, occupancy_label),
        "table_lidar.tex": table_rows(figures, summaries, [("lidar", lidar_keys)], method_label),
        "table_camera.tex": table_rows(figures, summaries, [("camera", camera_keys)], method_label),
    }
    # Complete tabulars: \input of bare rows would put \midrule after a robust \input and fail with "Misplaced \noalign".
    complete = {}
    for file_name, body_rows in bodies.items():
        column_spec, header_row = TABLE_LAYOUTS[file_name]
        lines = [f"\\begin{{tabular}}{{{column_spec}}}", "\\toprule", header_row, "\\midrule"] + body_rows + ["\\bottomrule", "\\end{tabular}"]
        complete[file_name] = "\n".join(lines) + "\n"
    return complete


def number_sheet_metrics(summary: Dict[str, Any], figures: Dict[str, Any]) -> List[Tuple[str, str, str, str, str, bool]]:
    """List every metric the number sheet cites.

    Args:
        summary: A session summary (for class names and thresholds).
        figures: eval.figures settings (unused for lookup, kept for symmetry).
    Returns:
        Tuples (class label, threshold label, aggregation label, metric label, flat key, is fraction).
    """
    entries = []
    classes = require(summary, CLASS_NAME_ORDER_KEY, "summary")
    for class_name in classes:
        for threshold_text in ["P1"] + [f"P2@{threshold}" for threshold in require(summary, "p2_thresholds", "summary")]:
            for aggregation_label, aggregation_key in AGGREGATIONS.items():
                for metric in OCCUPANCY_METRICS:
                    entries.append((class_name, threshold_text, aggregation_label, metric,
                                    f"{class_name}/{threshold_text}/{metric}/{aggregation_key}", True))
    for group, name in CAMERA_METRICS + LIDAR_RENDER_METRICS:
        entries.append(("-", "quality", "-", f"{group}/{name}", f"quality/{group}/{name}", False))
    return entries


def format_value(value: float, is_fraction: bool, signed: bool = False) -> str:
    """Format a number with DECIMALS decimals, plus percent / pp for fractions.

    Args:
        value: The number.
        is_fraction: Whether it is a fraction in [0, 1] (then append percent form).
        signed: Always show the sign (gaps).
    Returns:
        E.g. "0.278 (27.8%)" or "+0.038 (+3.8 pp)".
    """
    sign = "+" if signed else ""
    text = f"{value:{sign}.{DECIMALS}f}"
    if not is_fraction:
        return text
    percent_decimals = DECIMALS - 2
    suffix = " pp" if signed else "%"
    return f"{text} ({value * PERCENT_FACTOR:{sign}.{percent_decimals}f}{suffix})"


def build_number_sheet(figures: Dict[str, Any], summaries: Dict[str, Dict[str, Any]]) -> str:
    """Build section_numbers.md, one greppable line per value.

    Args:
        figures: eval.figures settings.
        summaries: Session id -> summary.
    Returns:
        The markdown text.
    """
    lines = ["# Section numbers (generated by paper/scripts/build_section_tables.py; do not edit)",
             "# fields: session | class | threshold | aggregation | metric | arm or pair | value"]
    for session_id, summary in summaries.items():
        for class_name, threshold_text, aggregation, metric, key, is_fraction in number_sheet_metrics(summary, figures):
            prefix = f"{session_id} | {class_name} | {threshold_text} | {aggregation} | {metric}"
            for arm in figures["arm_order"]:
                stats = metric_stats(summary, figures, session_id, arm, key)
                parts = [f"{name} {format_value(stats[name], is_fraction)}" for name in ("mean", "std", "min", "max")]
                lines.append(f"{prefix} | {figures['arm_labels'][arm]} | " + ", ".join(parts))
            for first_arm, second_arm in ARM_PAIRS:
                entry = comparison_entry(summary, figures, session_id, (first_arm, second_arm), key)
                flag = SEPARATED_FLAG if entry["separated"] else OVERLAPPING_FLAG
                pair_label = f"{figures['arm_labels'][first_arm]} − {figures['arm_labels'][second_arm]}"
                lines.append(f"{prefix} | {pair_label} | gap {format_value(entry['gap'], is_fraction, signed=True)} | {flag}")
    return "\n".join(lines) + "\n"


def main(argument_list: List[str] = None) -> int:
    """Generate all outputs.

    Args:
        argument_list: CLI arguments (default sys.argv).
    Returns:
        Exit status: 0 on success, 1 when a required key is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    arguments = parser.parse_args(argument_list)
    try:
        figures, summaries = load_inputs(arguments.repo_root)
        # Paper arm labels apply to the tables only; the number sheet keeps the config's labels (its tests grep them).
        paper_figures = apply_paper_arm_labels({"eval": {"figures": figures}})["eval"]["figures"]
        outputs = build_tables(paper_figures, summaries)
        outputs["section_numbers.md"] = build_number_sheet(figures, summaries)
    except MissingKeyError as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    arguments.output_dir.mkdir(parents=True, exist_ok=True)
    for file_name, text in outputs.items():
        (arguments.output_dir / file_name).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
