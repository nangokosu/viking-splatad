"""Write the run's own render config: a copy of config.yml with point painting off.

The run's ns-render step (scripts/run/splatad_run.sh) loads this copy. ``output_dir``,
``experiment_name``, ``method_name`` and ``timestamp`` still point at the run's train folder, so the
run's latest checkpoint is the one loaded and the split is untouched (ns-render renders the run's own
test frames).

Point painting off: SplatAD's FullImageLidarDatamanager calls ``paint_points()`` in its constructor
when ``paint_points`` is set. That loads every training image and sweep into RAM (``cached_train``,
``cached_lidar_train``) to colour the seed points. ``ns-render dataset`` builds the data manager
twice (once in ``eval_setup``, once per rendered split; render.py:935, 954-962), and its
``_disable_datamanager_setup`` stubs only setup_train/setup_eval, not the constructor, so the
training set was held twice and job 222994 (May Scene A) was OOM-killed. Rendering does not need
the colours: they only seed the Gaussians, and the checkpoint replaces every Gaussian parameter
(SplatADModel.load_state_dict resizes to the checkpoint's count, then loads), so the model rendered
is the same.

Usage (inside the reference image, which can unpickle nerfstudio configs):
    python scripts/12_prepare_rerender.py write-run-config --train-config <run>/train/<session>/splatad/<run_id>/config.yml \
        --output <run>/render_config/config.yml
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import yaml


def disable_point_painting(trainer_config: Any) -> Any:
    """Turn off the data manager's point painting for a render (module docstring).

    Args:
        trainer_config: A loaded config.yml (nerfstudio TrainerConfig or any object with
            ``pipeline.datamanager``).

    Returns:
        The same config object, with ``paint_points`` False when the data manager has the field
        (data managers without it never paint, so nothing changes for them).
    """
    datamanager_config = trainer_config.pipeline.datamanager
    if hasattr(datamanager_config, "paint_points"):
        datamanager_config.paint_points = False
    return trainer_config


def write_run_render_config(train_config_path: Path, output_path: Path) -> None:
    """Copy a run's config.yml with point painting off, for the run's own ns-render step.

    Loads and dumps the way nerfstudio does (eval_setup: ``yaml.load(..., Loader=yaml.Loader)``;
    save_config: ``yaml.dump(config)``), so ns-render reads the copy like the original.

    Args:
        train_config_path: The run's config.yml.
        output_path: Where to write the copy (its folder is created if missing).
    """
    # yaml.Loader (not safe_load) is required: config.yml stores nerfstudio dataclasses as python/object tags.
    trainer_config = disable_point_painting(yaml.load(train_config_path.read_text(), Loader=yaml.Loader))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(yaml.dump(trainer_config), "utf8")


def main(argument_list: Optional[Sequence[str]] = None) -> int:
    """CLI entry point.

    Args:
        argument_list: Argument list (default sys.argv[1:]).

    Returns:
        0.
    """
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_config_parser = subparsers.add_parser("write-run-config",
                                              help="copy the run's config.yml with point painting off")
    run_config_parser.add_argument("--train-config", type=Path, required=True, help="the run's config.yml")
    run_config_parser.add_argument("--output", type=Path, required=True, help="config.yml to write")
    arguments = parser.parse_args(argument_list)
    write_run_render_config(arguments.train_config, arguments.output)
    print(f"wrote {arguments.output} (paint_points = False)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
