"""Resolve the Stage 1 settings inherited by Stage 2."""

import copy
from pathlib import Path

import yaml

from continuloc.config.data import FILTER_ORDER_KEYS
from continuloc.config.yaml_defaults import with_base_defaults


INHERITANCE_PRIORITIES = ("stage2", "stage1")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCOPE_SECTIONS = {
    "network": "network_setting",
    "data": "data_setting",
    "hardware": "hardware_setting",
    "scenes": "scenes_setting",
}
VISUAL_ENCODER_NETWORK_KEYS = {
    "backbone",
    "backbone_config",
    "freeze_backbone",
    "aggregator_type",
    "aggregator_config",
    "adapter_config",
}
INHERITED_DATA_KEYS = {
    "enable_edge_filter",
    "scale_filter_mode",
    *FILTER_ORDER_KEYS,
    "pad_mode",
    "imgsize2net",
    "satimgsize2crop",
    "n_rand2sample_per_pos",
    "split_train_ratio",
    "split_val_ratio",
    "split_source",
    "split_profile",
    "split_mode",
}


def _yaml_path(value):
    return (PROJECT_ROOT / Path(str(value).strip()).expanduser()).resolve()


def _read_yaml(path):
    if path.is_file():
        with path.open(encoding="utf-8") as stream:
            config = yaml.safe_load(stream)
        if isinstance(config, dict):
            return config
    return {}


def _collect_local_keys(yaml_path):
    """Find explicit settings for callers that supply options directly to the trainer."""
    keys = {}
    seen = set()
    while yaml_path:
        path = _yaml_path(yaml_path)
        if path in seen:
            break
        seen.add(path)
        config = _read_yaml(path)
        for section in SCOPE_SECTIONS.values():
            if isinstance(config.get(section), dict):
                keys.setdefault(section, set()).update(config[section])
        yaml_path = config.get("p_yaml") or config.get("exp_setting", {}).get("p_yaml")
    return keys


def apply_stage1_inheritance(opt, *, local_keys=None, cli_keys=(), resolved_keys=None):
    """Apply inherited fields before Stage 2 validates its split and resolves scene paths."""
    priority = getattr(opt, "inherit_stage1_priority", "stage2")
    if priority not in INHERITANCE_PRIORITIES:
        raise ValueError("inherit_stage1_priority must be stage2 or stage1.")

    inherit_yaml = getattr(opt, "inherit_stage1_yaml", "")
    if not inherit_yaml:
        return
    stage1_config = _read_yaml(_yaml_path(inherit_yaml))
    if not stage1_config:
        raise FileNotFoundError(f"inherit_stage1_yaml not found or empty: {inherit_yaml}")
    stage1_config = with_base_defaults(stage1_config)

    if local_keys is None:
        local_keys = _collect_local_keys(getattr(opt, "p_yaml", ""))
    protected_keys = (local_keys if priority == "stage2" else resolved_keys) or {}
    local_network = local_keys.get("network_setting", ())
    scopes = str(getattr(opt, "inherit_stage1_scope", "") or "network,data").split(",")
    inherited = []
    for scope in scopes:
        section = SCOPE_SECTIONS.get(scope.strip())
        settings = stage1_config.get(section)
        if not isinstance(settings, dict):
            continue
        if section == "scenes_setting":
            if settings and section not in protected_keys:
                opt.scenes_setting = copy.deepcopy(settings)
                inherited.append(section)
            continue
        protected = protected_keys.get(section, ())
        for key, value in settings.items():
            if section == "data_setting" and key not in INHERITED_DATA_KEYS:
                continue
            if section == "data_setting" and key in FILTER_ORDER_KEYS:
                if FILTER_ORDER_KEYS.intersection(protected) or FILTER_ORDER_KEYS.intersection(cli_keys):
                    continue
                if key == "percentile_before_edge_filter" and "filter_scale_before_edge" in settings:
                    continue
                for alias in FILTER_ORDER_KEYS - {key}:
                    vars(opt).pop(alias, None)
            # Stage 1 opts can contain neural field defaults from the shared parser.
            if section == "network_setting" and key in local_network and key not in VISUAL_ENCODER_NETWORK_KEYS:
                continue
            if key not in protected and key not in cli_keys:
                setattr(opt, key, value)
                inherited.append(key)
    if "split_profile" in inherited and opt.split_profile is not None and "scenes_setting" not in inherited:
        source_scenes = stage1_config.get("scenes_setting", {})
        if "split_dir" not in protected_keys.get("scenes_setting", ()):
            opt.scenes_setting = dict(opt.scenes_setting, split_dir=source_scenes.get("split_dir", "splits"))
    if inherited:
        print(f"Stage2 inherited from Stage1 YAML ({priority} priority): {', '.join(inherited)}")
