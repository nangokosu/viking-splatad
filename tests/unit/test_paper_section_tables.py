"""Smoke test of paper/scripts/build_section_tables.py on the committed summaries."""

import importlib.util
import json
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("build_section_tables_for_test", REPO_ROOT / "paper" / "scripts" / "build_section_tables.py")
tables = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tables)


def _arm_metric(session: str, arm: str, key: str) -> dict:
    """Read one arm's metric stats straight from the JSON and config, independent of the script."""
    figures = yaml.safe_load((REPO_ROOT / "configs" / "eval.yaml").read_text())["eval"]["figures"]
    summary = json.loads((REPO_ROOT / f"reports/gaussian_occupancy/{session}/gaussian_occupancy_summary.json").read_text())
    return summary["arms"][figures["campaign_profiles"][session][arm]]["metrics"][key]


def test_tables_and_sheet_match_summary_json(tmp_path):
    """The May stock cell and the June radar init + loss - stock gap equal values recomputed from the JSON."""
    assert tables.main(["--output-dir", str(tmp_path)]) == 0
    key = "obstacles/P2@0.5/recall/pooled"
    may = _arm_metric("may_short_grass", "stock", key)
    expected_cell = f"${may['mean']:.3f}$\\,{{\\scriptsize[${may['min']:.3f}$, ${may['max']:.3f}$]}}"
    assert expected_cell in (tmp_path / "table_occupancy.tex").read_text().splitlines()[4]

    figures = yaml.safe_load((REPO_ROOT / "configs" / "eval.yaml").read_text())["eval"]["figures"]
    summary = json.loads((REPO_ROOT / "reports/gaussian_occupancy/june_tall_grass/gaussian_occupancy_summary.json").read_text())
    profiles = figures["campaign_profiles"]["june_tall_grass"]
    entry = next(comparison for comparison in summary["comparisons"]
                 if comparison["first"] == profiles["radar_init_loss"] and comparison["second"] == profiles["stock"])["metrics"][key]
    flag = "sep" if entry["separated"] else "ovl"
    expected_line = (f"june_tall_grass | obstacles | P2@0.5 | pooled | recall | radar init + loss − stock | "
                     f"gap {entry['gap']:+.3f} ({entry['gap'] * 100:+.1f} pp) | {flag}")
    assert expected_line in (tmp_path / "section_numbers.md").read_text().splitlines()
