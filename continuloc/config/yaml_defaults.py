"""Merge project-relative YAML defaults used by training and batch launchers."""
from pathlib import Path

import yaml

from continuloc.config.data import FILTER_ORDER_KEYS

ROOT = Path(__file__).resolve().parents[2]


def merge_configs(base, overrides):
    order = FILTER_ORDER_KEYS & overrides.get("data_setting", {}).keys()
    if order:
        for alias in FILTER_ORDER_KEYS - order:
            base.get("data_setting", {}).pop(alias, None)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            merge_configs(base[key], value)
        else:
            base[key] = value
    return base


def with_base_defaults(config, parents=()):
    """Expand explicit top-level p_yaml links; saved exp_setting.p_yaml is provenance."""
    if not config.get('p_yaml'):
        return config
    path = (ROOT / config['p_yaml']).resolve()
    if path in parents:
        raise ValueError(f'Circular p_yaml reference: {path}')
    base = with_base_defaults(yaml.safe_load(path.read_text()), (*parents, path))
    return merge_configs(base, {k: v for k, v in config.items() if k != 'p_yaml'})
