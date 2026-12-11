"""Helper shared by the radar method registrations: copy a stock model config into a subclass."""

import copy
from dataclasses import fields


def extend_stock_model_config(stock_model_config, radar_config_type):
    """Copy every stock model field into the extension, preserving nested config values.

    Args:
        stock_model_config: Actual model instance from the pinned stock trainer.
        radar_config_type: Dataclass subclass adding radar-only settings/target.

    Returns:
        Independent extension config with every stock setting except _target unchanged.
    """
    # asdict would recursively turn nested config dataclasses into dictionaries.
    settings = {spec.name: copy.deepcopy(getattr(stock_model_config, spec.name))
                for spec in fields(stock_model_config) if spec.init and spec.name != "_target"}
    return radar_config_type(**settings)
