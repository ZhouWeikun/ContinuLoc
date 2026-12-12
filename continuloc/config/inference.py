"""Resolve checkpoint identity and model structure independently of saved data paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def checkpoint_scene_name(stage2):
    settings = stage2.get('scenes_setting') or {}
    name = settings.get('selected_scene_name')
    if not name:
        selected = settings.get('selected_scene_names')
        if selected is not None:
            if len(selected) != 1:
                raise ValueError('Stage 3 requires a single-scene Stage 2 opts.yaml')
            name = selected[0]
        else:
            scenes = settings.get('scenes') or []
            if len(scenes) != 1:
                raise ValueError('Stage 3 requires a single-scene Stage 2 opts.yaml')
            name = scenes[0]['name']
    name = str(name).strip()
    if not name:
        raise ValueError('Stage 2 scene name is empty')
    return f'visloc_{int(name):02d}' if name.isdigit() else name


def checkpoint_grid_path(stage2, explicit=None):
    grid = explicit or stage2.get('network_setting', {}).get('p_grid_config_yaml')
    if not grid:
        raise ValueError('Set network_setting.p_grid_config_yaml or record it in Stage 2 opts')
    return resolve_grid_path(grid)


def resolve_grid_path(grid):
    path = (ROOT / Path(grid).expanduser()).resolve()
    legacy_names = {
        'nerf_hash_visloc.yaml': 'neural_field_hash_grid19.yaml',
        'neural_field_hash_grid_visloc.yaml': 'neural_field_hash_grid19.yaml',
        'neural_field_hash_grid_continuscenes.yaml': 'neural_field_hash_grid19.yaml',
        'nerf_hash_wingtra.yaml': 'neural_field_hash_grid18.yaml',
        'neural_field_hash_grid_wingtra.yaml': 'neural_field_hash_grid18.yaml',
    }
    if not path.is_file() and path.name in legacy_names:
        path = ROOT / 'configs' / legacy_names[path.name]
    if not path.is_file():
        raise FileNotFoundError(
            f"Grid configuration not found: {path}. Set network_setting.p_grid_config_yaml "
            "to the grid configuration matching this checkpoint, or use its reproduction bundle."
        )
    return path


def resolve_search_settings(settings, scene):
    """Select scene values before validation, archiving or direct CLI inference."""
    for key, value in settings.items():
        if key.startswith('hds_') and isinstance(value, dict):
            if scene not in value and 'default' not in value:
                raise ValueError(f'Missing {key} for {scene} and no default configured')
            settings[key] = value.get(scene, value.get('default'))
    chunk = settings['hds_score_chunk_size']
    if type(chunk) is not int or chunk <= 0:
        raise ValueError(f'Expected a positive hds_score_chunk_size for {scene}')
