"""Paper threshold figure: recall and precision of class obstacles vs occupancy threshold, May and June side by side.

Redraws the stored ``threshold_curves_scene`` numbers of each session's ``figures_manifest.json``. Nothing is
recomputed: the pooled curves and the min-max bands over the repeats are read as stored (parsing and limit
helpers come from the poster figure script, so the two figures cannot drift apart). One y axis is shared by
both panels; one legend above them lists the arms (colour) and the two line styles (recall solid, precision dashed).

Run in the isolated viz environment:
    uv run --project viz python paper/scripts/paper_threshold_figure.py
Outputs: a vector PDF (default paper/figures/threshold_pr_shared.pdf) and a PNG preview next to it.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Tuple

import matplotlib

matplotlib.use("Agg")  # headless backend: the figure is only written to files
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import PercentFormatter  # noqa: E402

from viking_splatad.viz.figure_runs import FigureSettings, load_figure_settings  # noqa: E402
from viking_splatad.viz.figures_mpl import _arm_colour  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# Reuse the poster script's manifest parser, panel value collector and axis-limit rule (no copies).
POSTER_SCRIPT_DIRECTORY = PROJECT_ROOT / "docs" / "proposal" / "poster"
sys.path.insert(0, str(POSTER_SCRIPT_DIRECTORY))
import poster_threshold_figure as poster_helpers  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_arm_labels import apply_paper_arm_labels  # noqa: E402

EVAL_CONFIG_PATH = PROJECT_ROOT / "configs" / "eval.yaml"
MANIFEST_PATH_TEMPLATE = "reports/gaussian_occupancy/figures/{session}/figures_manifest.json"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "paper" / "figures" / "threshold_pr_shared.pdf"

# Panels: (session key, panel title), left to right.
PANELS = (("may_short_grass", "May (short grass)"), ("june_tall_grass", "June (tall grass)"))
RECALL_CURVE_KEY = "pooled_recall"
PRECISION_CURVE_KEY = "pooled_precision"
RECALL_LEGEND_LABEL = "recall"
PRECISION_LEGEND_LABEL = "precision"
RECALL_LINE_STYLE = "-"  # solid
PRECISION_LINE_STYLE = "--"  # dashed
STYLE_LEGEND_COLOUR = "black"

# Slot size: CVPR \textwidth in inches, and the height that keeps the two panels readable.
FIGURE_WIDTH_IN = 6.875
FIGURE_HEIGHT_IN = 2.6
PNG_PREVIEW_DPI = 200
# Embed TrueType fonts in the PDF (CVPR requires Type 1 or TrueType; Type 3 is refused).
PDF_FONT_TYPE = 42

# Font sizes in points (8-9 pt in the printed paper).
TICK_FONT_PT = 8
AXIS_LABEL_FONT_PT = 9
PANEL_TITLE_FONT_PT = 9
LEGEND_FONT_PT = 8
# Line geometry in points: thin enough for a 2.6 in tall figure.
CURVE_LINE_WIDTH_PT = 1.2
MARKER_SIZE_PT = 2.5
GUIDE_LINE_WIDTH_PT = 0.8
GRID_LINE_WIDTH_PT = 0.5
# Band opacity: light fill behind each line's min-max band over the repeats.
BAND_ALPHA = 0.2
# Grey level of the threshold guides and of the light horizontal grid.
GUIDE_COLOUR = "0.5"
GRID_COLOUR = "0.9"
GUIDE_LINE_STYLE = ":"  # dotted
# Axis margin as a fraction of the data range, before the limits are rounded outward (same as the poster).
Y_MARGIN_FRACTION = 0.08
# Rounding step of the shared y limits and spacing of the y ticks, in fractions (0.1 = 10 percentage points).
Y_TICK_STEP = 0.1
# Percent tick labels with no decimals (whole percentages).
Y_TICK_DECIMALS = 0
# Outward-rounded limits are whole tick steps, so this many ticks fit the span exactly (count = span / step + 1).
TICK_COUNT_OFFSET = 1
# Legend entries: arms plus the two line styles, all in one row.
LEGEND_COLUMN_COUNT = 5
Y_LABEL = "Recall / precision"
X_LABEL = "Occupancy threshold $t$"
DEFAULT_LEGEND_LOCATION = "outside upper center"


def load_session_curves(session: str, eval_config: Mapping[str, Any]) -> Tuple[Dict[str, Any], FigureSettings]:
    """Read one session's figures manifest and the shared figure settings.

    Args:
        session: Session key (a PANELS key).
        eval_config: Parsed configs/eval.yaml (its ``eval`` section is used).

    Returns:
        (parsed curves from poster_helpers.parse_threshold_curves, FigureSettings).
    """
    manifest_path = PROJECT_ROOT / MANIFEST_PATH_TEMPLATE.format(session=session)
    manifest = json.loads(manifest_path.read_text())
    return poster_helpers.parse_threshold_curves(manifest), load_figure_settings(apply_paper_arm_labels(eval_config)["eval"])


def shared_y_limits(parsed_by_session: Mapping[str, Mapping[str, Any]]) -> Tuple[float, float]:
    """Compute the one y range both panels share, from every curve and band of both sessions.

    Args:
        parsed_by_session: session -> parsed curves (poster_helpers.parse_threshold_curves output).

    Returns:
        (lower, upper) limits rounded outward to Y_TICK_STEP.
    """
    # Step 1: collect every recall and precision value (curves and band edges) of every session.
    all_values: List[float] = []
    for parsed in parsed_by_session.values():
        for curve_key in (RECALL_CURVE_KEY, PRECISION_CURVE_KEY):
            all_values.extend(poster_helpers.panel_values(parsed, curve_key))
    # Step 2: pad and round outward to whole tick steps.
    return poster_helpers.data_axis_limits(all_values, Y_MARGIN_FRACTION, Y_TICK_STEP)


def draw_figure(
    parsed_by_session: Mapping[str, Mapping[str, Any]],
    settings: FigureSettings,
    output_path: Path,
) -> Tuple[float, float]:
    """Draw the two shared-axis panels with one legend and save the PDF and PNG preview.

    Args:
        parsed_by_session: session -> parsed curves, in PANELS order.
        settings: Repo figure settings (arm order, labels, colours).
        output_path: PDF path; the PNG preview is written next to it with the same stem.

    Returns:
        The shared (lower, upper) y limits used.
    """
    # Step 1: font embedding and the one y range for both panels.
    plt.rcParams["pdf.fonttype"] = PDF_FONT_TYPE
    lower_limit, upper_limit = shared_y_limits(parsed_by_session)
    figure, panel_axes = plt.subplots(
        1, len(PANELS), sharey=True, figsize=(FIGURE_WIDTH_IN, FIGURE_HEIGHT_IN), layout="constrained",
    )
    arm_handles: Dict[str, Line2D] = {}
    # Step 2: one panel per session.
    for panel_axis, (session, panel_title) in zip(panel_axes, PANELS):
        parsed = parsed_by_session[session]
        grid = parsed["grid"]
        for arm in settings.arm_order:
            if arm not in parsed["curves"]:
                continue
            colour = _arm_colour(settings, arm)
            # Step 2a: recall (solid) and precision (dashed) with their min-max bands over the repeats.
            for curve_key, line_style in ((RECALL_CURVE_KEY, RECALL_LINE_STYLE), (PRECISION_CURVE_KEY, PRECISION_LINE_STYLE)):
                (line,) = panel_axis.plot(
                    grid, parsed["curves"][arm][curve_key], color=colour, linestyle=line_style,
                    linewidth=CURVE_LINE_WIDTH_PT, marker="o", markersize=MARKER_SIZE_PT,
                )
                if arm in parsed["bands"]:
                    band_lower, band_upper = parsed["bands"][arm][curve_key]
                    panel_axis.fill_between(grid, band_lower, band_upper, color=colour, alpha=BAND_ALPHA, linewidth=0)
                if curve_key == RECALL_CURVE_KEY:
                    arm_handles[arm] = line  # legend shows the arm colour once, from its recall line
        # Step 2b: dotted guides at the manifest's P2 thresholds.
        for threshold in parsed["p2_thresholds"]:
            panel_axis.axvline(threshold, color=GUIDE_COLOUR, linestyle=GUIDE_LINE_STYLE, linewidth=GUIDE_LINE_WIDTH_PT, zorder=0)
        # Step 2c: limits, ticks, grid and labels.
        panel_axis.set_ylim(lower_limit, upper_limit)
        panel_axis.set_xlim(float(np.nanmin(grid)) - poster_helpers.X_PADDING, float(np.nanmax(grid)) + poster_helpers.X_PADDING)
        tick_count = round((upper_limit - lower_limit) / Y_TICK_STEP) + TICK_COUNT_OFFSET
        panel_axis.set_yticks(np.linspace(lower_limit, upper_limit, tick_count))
        panel_axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=Y_TICK_DECIMALS))
        panel_axis.set_title(panel_title, fontsize=PANEL_TITLE_FONT_PT, fontweight="bold")
        panel_axis.set_xlabel(X_LABEL, fontsize=AXIS_LABEL_FONT_PT)
        panel_axis.tick_params(labelsize=TICK_FONT_PT)
        panel_axis.grid(axis="y", color=GRID_COLOUR, linewidth=GRID_LINE_WIDTH_PT)
        panel_axis.set_axisbelow(True)
        for spine_name in ("top", "right"):
            panel_axis.spines[spine_name].set_visible(False)
    # Step 3: y label on the left panel only (the axis is shared).
    panel_axes[0].set_ylabel(Y_LABEL, fontsize=AXIS_LABEL_FONT_PT)
    # Step 4: one legend above the panels: arms in colour, then the two line styles in black.
    ordered_arms = [arm for arm in settings.arm_order if arm in arm_handles]
    style_handles = [
        Line2D([], [], color=STYLE_LEGEND_COLOUR, linestyle=RECALL_LINE_STYLE, linewidth=CURVE_LINE_WIDTH_PT,
               marker="o", markersize=MARKER_SIZE_PT),
        Line2D([], [], color=STYLE_LEGEND_COLOUR, linestyle=PRECISION_LINE_STYLE, linewidth=CURVE_LINE_WIDTH_PT,
               marker="o", markersize=MARKER_SIZE_PT),
    ]
    figure.legend(
        [arm_handles[arm] for arm in ordered_arms] + style_handles,
        [settings.arm_labels[arm] for arm in ordered_arms] + [RECALL_LEGEND_LABEL, PRECISION_LEGEND_LABEL],
        loc=DEFAULT_LEGEND_LOCATION,
        ncol=LEGEND_COLUMN_COUNT,
        fontsize=LEGEND_FONT_PT,
        frameon=False,
    )
    # Step 5: save the vector PDF and the PNG preview, then release the figure.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path)
    figure.savefig(output_path.with_suffix(".png"), dpi=PNG_PREVIEW_DPI)
    plt.close(figure)
    return lower_limit, upper_limit


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line parser.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="PDF path (PNG written beside it)")
    parser.add_argument("--eval-config", type=Path, default=EVAL_CONFIG_PATH)
    return parser


def main() -> None:
    """Read both sessions' stored curves, draw the figure and print the shared y limits."""
    arguments = build_parser().parse_args()
    eval_config = yaml.safe_load(arguments.eval_config.read_text())
    parsed_by_session: Dict[str, Dict[str, Any]] = {}
    settings = None
    for session, _ in PANELS:
        parsed_by_session[session], settings = load_session_curves(session, eval_config)
    y_limits = draw_figure(parsed_by_session, settings, arguments.output)
    print(f"wrote {arguments.output} and its PNG preview, shared y limits={y_limits}")


if __name__ == "__main__":
    main()
