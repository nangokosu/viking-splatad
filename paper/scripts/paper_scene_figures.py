"""Redraw the paper's 3D scene figures with the paper's arm labels and copy them into paper/figures/.

Runs scripts/26_occupancy_figures.py per session with a temporary eval config (paper labels) and a temporary
output directory, so nothing under reports/ is overwritten. Run:
    uv run --project viz python paper/scripts/paper_scene_figures.py
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

SCRIPTS_DIRECTORY = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIRECTORY))
from paper_arm_labels import apply_paper_arm_labels  # noqa: E402

REPO_ROOT = SCRIPTS_DIRECTORY.parents[1]
EVAL_CONFIG_PATH = REPO_ROOT / "configs" / "eval.yaml"
FIGURE_SCRIPT_PATH = REPO_ROOT / "scripts" / "26_occupancy_figures.py"
PAPER_FIGURES_DIRECTORY = REPO_ROOT / "paper" / "figures"
SESSIONS = ("may_short_grass", "june_tall_grass")
FIGURE_NAMES = ("arms_scene_3d", "hit_difference_scene")


def main() -> int:
    """Draw and copy the scene figures of every session.

    Returns:
        Exit status: 0 on success, otherwise the first failing script-26 exit code.
    """
    # Step 1: eval config with the paper labels, written to a temporary directory together with the drawings.
    eval_config = apply_paper_arm_labels(yaml.safe_load(EVAL_CONFIG_PATH.read_text()))
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_config_path = Path(temporary_directory) / "eval_paper_labels.yaml"
        temporary_config_path.write_text(yaml.safe_dump(eval_config))
        for session in SESSIONS:
            session_output_directory = Path(temporary_directory) / session
            # Step 2: script 26 writes only into --output-dir.
            completed = subprocess.run([sys.executable, str(FIGURE_SCRIPT_PATH), "--session", session,
                                        "--eval-config", str(temporary_config_path),
                                        "--output-dir", str(session_output_directory)], cwd=REPO_ROOT)
            if completed.returncode != 0:
                return completed.returncode
            # Step 3: copy the two paper figures under their paper names.
            for figure_name in FIGURE_NAMES:
                shutil.copyfile(session_output_directory / f"{figure_name}.png",
                                PAPER_FIGURES_DIRECTORY / f"{session}_{figure_name}.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
