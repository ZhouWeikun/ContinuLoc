# Configuration guide

ContinuLoc uses one ContinuScenes interface for all scenes. Choose scenes by name; data layout and coordinate metadata are resolved through the dataset manifest.

## Supplied-model evaluation

The [reproduction entrypoint](../README.md#reproduce-inference-with-the-supplied-models) takes the network, data settings, weights, grid and frozen splits from the model bundle. Both published and locally trained models use `pose_inference.yaml` for search and `pose_inference_recall_thresholds.yaml` for evaluation. Each run archives the resolved configuration.

All scenes use the Wingtra Table 3 search settings. Scale spacing is linear, scale selection is per anchor, the two contraction radius coefficients are 1.05 and 0.50, and the CMA step size factor is 0.125. Only the scoring chunk size varies by scene for memory usage. Recall thresholds remain scene-specific.

## Shared examples

| File | Purpose |
|---|---|
| `visual_encoder_continuscenes.yaml` | Visual encoder training across selected scenes |
| `visual_encoder_wingtra_oldVersion_CSform.yaml` | Stage 1 training on the reconstructed April Table 3 split |
| `neural_field_continuscenes.yaml` | Neural-field training for one selected scene |
| `neural_field_hash_grid19.yaml` | Default 19-bit hash grid |
| `neural_field_hash_grid18.yaml` | 18-bit hash grid used for Zurich and Zuchwil in Table 3 |
| `pose_inference.yaml` | Shared search settings for published and locally trained fields |
| `pose_inference_recall_thresholds.yaml` | Named evaluation thresholds and scene mappings |

Zurich and VisLoc experiments have used 18-bit and 19-bit grids. Restore each checkpoint with its matching structure. The reproduction bundle supplies the correct grid for each model.

Each directory in `experiments/` has one disabled batch example. Entries inherit the relevant shared configuration and override only experiment-specific values. Use a unique `name`, fill required paths, and set `enabled: true` when ready.

## Dataset location and scene selection

Download [ContinuScenes on Hugging Face](https://huggingface.co/datasets/wk666/ContinuScenes) and set its local directory in your training or custom inference YAML:

```yaml
scenes_setting:
  manifest_dir: /path/to/ContinuScenes
```

Keep `dataset_manifest.json`, the scene directories, and any `splits/<scene>.json` files together as distributed. Standard training protocols use the dataset's split files. Supplied-model evaluation uses the reproduction bundle's frozen splits and sets `manifest_dir` directly in `run.yaml`.

For visual encoder training, choose a list with `--selected_scene_names visloc_03 zurich`. Neural-field training uses one scene, for example `--selected_scene_name zurich`. Inference must use the scene associated with the selected field checkpoint.

## Fixed training and evaluation protocols

ContinuLoc reads fixed JSON splits by default. The shared visual encoder configuration uses:

```yaml
data_setting:
  split_source: json
  split_mode: segment
  split_profile: null
  split_val_ratio: 0
  enable_edge_filter: true
  scale_filter_mode: mad
```

`split_mode` selects `segment` or `interval`. Training/test proportions are recorded in each scene's fixed JSON; changing `split_train_ratio` does not regenerate these assignments. The standard scene protocols use 80/20 for VisLoc scenes and 90/10 for Zurich/Zuchwil, with no validation split.

| `enable_edge_filter` | `scale_filter_mode` | Stored profile |
|---|---|---|
| `false` | `none` | quality |
| `true` | `none` | quality + edge |
| `true` | `mad` | quality + edge + scale |

Each profile has its own filtered members and assignments. Runtime switches select the stored profile, without recomputing filters or train/test membership. MAD with edge filtering disabled has no corresponding profile. Match data settings between a visual encoder and the field trained from it.

For supplied-model evaluation, the bundle supplies frozen splits by default. The Table 3 entry below overrides them explicitly.

Custom experiments can use `split_source: generated` to generate assignments with explicit train/validation proportions. Such experiments do not reproduce the supplied frozen protocol merely by using the same scene names.

For generated splits, `filter_scale_before_edge: true` applies scale filtering before the satellite margin. Older configurations can still use `percentile_before_edge_filter`.

## Reconstructed April Table 3 splits

The Stage 1 `oldVersion_CSform` preset requires the matching `splits_wingtra_oldVersion/{zurich,zuchwil}.json` files alongside the dataset manifest. Set `split_dir` to the directory containing those JSONs if you keep them elsewhere. These files must contain `april_2026_scale120m` and match the local scene metadata and CSV checksums.

Stage 2 inherits the historical interval assignments from the saved Stage 1 options. Select the 18-bit grid explicitly for each field. Stage 3 inherits the field's options and resolves the scoring chunk size per scene (16384 for Zuchwil and 32768 otherwise). A positive integer in `hds_score_chunk_size` overrides the entire mapping.

For published weights, set both `split_dir` and `split_profile` in the bundle entry. See the [Table 3 commands](../README.md#reproduce-table-3-on-zurich-and-zuchwil).

### Train on the historical split

The shared YAML files assume `../dataset_ContinuScenes` when launched from the repository root. For a different location, set `scenes_setting.manifest_dir` in the three shared files for encoder training, field training and inference.

Train one encoder across both scenes. The historical run used a 100-epoch schedule and selected the checkpoint labeled `epoch004`. Keep its saved `opts.yaml`.

```bash
python experiments/train_visual_encoder/run.py \
  --p_yaml configs/visual_encoder_wingtra_oldVersion_CSform.yaml
```

Set the two paths below to the saved encoder files. Train one 18-bit field per scene using the shared Stage 2 configuration. It inherits the encoder and split settings.

```bash
encoder=/path/to/stage1/epoch004.pth
options=/path/to/stage1/opts.yaml
for scene in zurich zuchwil; do
  python experiments/train_neural_field/run.py \
    --p_yaml configs/neural_field_continuscenes.yaml \
    --selected_scene_name "$scene" --exp_name_override "table3_$scene" \
    --p_grid_config_yaml configs/neural_field_hash_grid18.yaml \
    --load_stage1_ckpt "$encoder" --inherit_stage1_yaml "$options"
done
```

For each trained scene, point `field` to its checkpoint directory. The shared Stage 3 configuration inherits the scene, split and model structure from the field's saved options.

```bash
field=/path/to/stage2/scene
python -m continuloc.cli.eval_pose_inference \
  --stage3_yaml configs/pose_inference.yaml \
  --inherit_stage2_yaml "$field/opts.yaml" --load_stage2_ckpt "$field/epoch999.pth"
```

## Paths and outputs

Training checkpoints and logs default to `gen_fm_exps/ckpts/` and `gen_fm_exps/logs/`. Relative values for `dir2save_ckpt` and `dir2save_log` resolve against the repository root.

For batch files, relative `base_yaml` paths also resolve against the repository root. For a reproduction bundle entry, relative paths resolve against the entry file's directory; resource paths in `bundle.yaml` resolve against that bundle file, and model paths resolve against `model_dir`.

## Manifest path rules

The released schema-v2 manifest resolves scene resources relative to the
downloaded ContinuScenes directory. To relocate the dataset, move the directory
as a unit and update `manifest_dir`. Preserve satellite source order, geometry,
and normalization statistics. Satellite rasters live in each scene's
`sattifs_multisource_aligned/` directory.

Known legacy grid filenames resolve to the corresponding 18-bit or 19-bit configuration when the recorded path is unavailable. For other missing files, set `network_setting.p_grid_config_yaml` to the matching grid YAML.
