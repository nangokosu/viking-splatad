"""Paper-only arm display labels: one place that renames arms in the paper's tables and figures."""

import copy
from typing import Any, Dict

# Reviewers found "stock" unclear, so the paper shows it as "SplatAD baseline". Display text only:
# the arm keys in configs/eval.yaml and every script's logic stay unchanged.
PAPER_ARM_LABEL_OVERRIDES = {"stock": "SplatAD baseline"}


def apply_paper_arm_labels(eval_config: Dict[str, Any]) -> Dict[str, Any]:
    """Return a deep copy of a loaded eval config with the paper's arm labels applied.

    Args:
        eval_config: Parsed configs/eval.yaml (the dict holding the ``eval`` section).
    Returns:
        A copy whose ``eval.figures.arm_labels`` has PAPER_ARM_LABEL_OVERRIDES applied; the input is not modified.
    """
    # Step 1: copy, so the caller's config (and the committed file's meaning) stays untouched.
    overridden_config = copy.deepcopy(eval_config)
    # Step 2: overwrite only the labels named in the overrides.
    overridden_config["eval"]["figures"]["arm_labels"].update(PAPER_ARM_LABEL_OVERRIDES)
    return overridden_config
