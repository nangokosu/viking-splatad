"""Tests of the matplotlib figure renderers (tiny synthetic inputs, known-answer structure)."""

import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
import yaml
from matplotlib.collections import PolyCollection

from viking_splatad.viz import figures_mpl as mpl_figs
from viking_splatad.viz.figure_runs import load_figure_settings

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "eval.yaml"


@pytest.fixture(scope="module")
def settings():
    """FigureSettings loaded from the real configs/eval.yaml."""
    return load_figure_settings(yaml.safe_load(CONFIG_PATH.read_text())["eval"])


@pytest.fixture(autouse=True)
def close_figures():
    """Close every figure after each test."""
    yield
    plt.close("all")


def data_axes(figure):
    """Return the axes tagged as data panels (colourbars and legends excluded)."""
    return [axis for axis in figure.axes if axis.get_gid() == mpl_figs.DATA_AXES_GID]


def footer_present(figure, settings):
    """True when the footer note is a text of the figure."""
    return any(text.get_text() == settings.footer_note for text in figure.texts)


def png_bytes(figure):
    """Render to PNG and return the byte count."""
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png")
    return len(buffer.getvalue())


def curve_dict():
    """Synthetic threshold_curves-style dict."""
    thresholds = np.linspace(0, 1, 5)
    return {"thresholds": thresholds, "pooled_recall": thresholds[::-1], "pooled_precision": thresholds,
            "mean_recall": np.array([1, 0.8, np.nan, 0.2, 0.0]), "mean_precision": thresholds * 0.5}


def test_threshold_curves_one_row_bands_guides_and_xlim(settings):
    """C4: one row of 2 axes (recall, precision), x limited to the grid ends, bands, guides and a caption."""
    curves = {arm: curve_dict() for arm in settings.arm_order}
    thresholds = np.linspace(settings.threshold_curve_min, settings.threshold_curve_max, 5)
    for arm_curves in curves.values():
        arm_curves["thresholds"] = thresholds
    campaign = {arm: {curve_key: (thresholds, thresholds * 0.5, thresholds)
                      for curve_key in ("pooled_recall", "mean_recall", "pooled_precision", "mean_precision")}
                for arm in settings.arm_order}
    p2_thresholds = (0.5, 0.8)
    figure = mpl_figs.threshold_curves_figure(curves, settings, p2_thresholds=p2_thresholds,
                                              campaign_bands=campaign, title="curves")
    axes = data_axes(figure)
    assert len(axes) == 2
    for axis in axes:
        assert axis.get_xlim() == (settings.threshold_curve_min, settings.threshold_curve_max)
        # one band behind the pooled line and one behind the mean line, per arm
        assert sum(isinstance(item, PolyCollection) for item in axis.collections) == 2 * len(settings.arm_order)
        # curves (2 per arm) + guide lines (one per P2 threshold)
        assert len(axis.lines) == 2 * len(settings.arm_order) + len(p2_thresholds)
    # The caption is wrapped to the figure width, so compare its lines joined back (the longer caption wraps).
    assert any(" ".join(text.get_text().split("\n")) == mpl_figs.CURVES_CAPTION for text in figure.texts)
    assert "its min\u2013max" in mpl_figs.CURVES_CAPTION
    assert footer_present(figure, settings)
    assert png_bytes(figure) > 0


def test_threshold_bands_pooled_stronger_than_mean_and_absent_without_repeats(settings):
    """Per arm and panel: a pooled band (stronger alpha) then a mean band; an arm without bands draws none."""
    thresholds = np.linspace(0, 1, 5)
    curves = {arm: dict(curve_dict(), thresholds=thresholds) for arm in settings.arm_order}
    banded_arm = settings.arm_order[0]
    campaign = {banded_arm: {curve_key: (thresholds, thresholds * 0.5, thresholds)
                             for curve_key in ("pooled_recall", "mean_recall", "pooled_precision",
                                               "mean_precision")}}
    figure = mpl_figs.threshold_curves_figure(curves, settings, p2_thresholds=(0.5,), campaign_bands=campaign,
                                              title="curves")
    for axis in data_axes(figure):
        bands = [item for item in axis.collections if isinstance(item, PolyCollection)]
        # only the banded arm draws bands: 2 of them, pooled first (drawn order), with the stronger alpha
        assert len(bands) == 2
        assert bands[0].get_alpha() == mpl_figs.POOLED_BAND_ALPHA
        assert bands[1].get_alpha() == mpl_figs.MEAN_BAND_ALPHA
        assert bands[0].get_alpha() > bands[1].get_alpha()
