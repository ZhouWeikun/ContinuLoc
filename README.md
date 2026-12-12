
<h1 align="center">ContinuLoc</h1>

<p align="center">
  <strong>Continuous Pose Inference over Neural Fields for UAV Geo-Localization</strong>
</p>

<p align="center">
  <a href="https://neurips.cc/virtual/2026/poster/149317"><img src="https://img.shields.io/badge/Paper-NeurIPS%202026-7C3AED" alt="Paper: NeurIPS 2026"></a>
  <a href="https://arxiv.org/abs/2611.29276"><img src="https://img.shields.io/badge/arXiv-2611.29276-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv: 2611.29276"></a>
  <a href="https://huggingface.co/datasets/wk666/ContinuScenes"><img src="https://img.shields.io/badge/Dataset-ContinuScenes-E9A820?logo=huggingface&amp;logoColor=white" alt="Dataset: ContinuScenes"></a>
  <a href="https://huggingface.co/wk666/ContinuLoc"><img src="https://img.shields.io/badge/Models-ContinuLoc-2563EB?logo=huggingface&amp;logoColor=white" alt="Pretrained ContinuLoc models"></a>
  <a href="#reproduce-inference-with-the-supplied-models"><img src="https://img.shields.io/badge/Guide-Reproduce%20Inference-0D9488" alt="Reproduce inference"></a>
</p>

<p align="center">
  <img src="./assets/images/ContinuLoc.png" alt="Overview of the ContinuLoc method" width="100%">
</p>

## 🧭 Overview

ContinuLoc estimates a UAV image's continuous 4DoF pose by searching a query–map compatibility landscape. This repository provides training and inference code for the three components in Sections 4.2–4.4 of the paper.

| Paper component | Experiment entry |
|---|---|
| Learning Pose-Sensitive Visual Representations (§4.2) | [Visual encoder](experiments/train_visual_encoder/README.md) |
| Neural Compression of Pose-conditioned Semantic Fields (§4.3) | [Neural field](experiments/train_neural_field/README.md) |
| Hierarchical Search over the Compatibility Landscape (§4.4) | [Pose inference](experiments/eval_pose_inference/README.md) |

To evaluate the supplied pretrained models, start with the reproduction workflow below. Retraining the visual encoder or neural field is not required.

## ⚙️ Environment

The reference environment uses Linux x86-64 (glibc 2.31 or later), Python 3.11, and an NVIDIA GPU with a driver that supports CUDA 12.1. Each stage includes the requirements of the previous stage. To add a later stage, install its requirements in the same environment.

| Stage | Requirements file | Adds |
|---|---|---|
| Train the visual encoder | [train_visual_encoder.txt](requirements/train_visual_encoder.txt) | PyTorch 2.1.0, torchvision 0.16.0, and data and training dependencies |
| Train the neural field | [train_neural_field.txt](requirements/train_neural_field.txt) | Kaolin 0.17.0 and dependencies for Kaolin Wisp |
| Evaluate pose inference | [eval_pose_inference.txt](requirements/eval_pose_inference.txt) | EvoTorch for CMA-ES pose refinement |

Neural field training and pose inference require the CUDA 12.1 Toolkit (`nvcc`), a compatible C++ compiler such as GCC 11, and the `libX11` runtime library used by Wisp's dependencies. Set `CUDA_HOME` to the toolkit directory if it is outside the default location.

To set up paper inference, run these commands from the repository root:

```bash
conda env create -f environment.yml
conda activate continuloc
python -m pip install -r requirements/eval_pose_inference.txt
python -m pip install --no-build-isolation -e .
```

For visual encoder training, substitute `requirements/train_visual_encoder.txt` and proceed to the [training instructions](experiments/train_visual_encoder/README.md). For neural field training, substitute `requirements/train_neural_field.txt`. Both neural field training and pose inference also require [Kaolin Wisp](https://kaolin-wisp.readthedocs.io/en/latest/pages/install.html).

The Wisp patch makes the NeRF configuration importable, supports Python 3.11, and provides the YAML parser used to load the supplied hash grid configurations. The patch is distributed under the [NVIDIA Source Code License](requirements/kaolin-wisp-LICENSE.txt). From the ContinuLoc root, choose a path for the Wisp checkout and run:

```bash
export KAOLIN_WISP_ROOT=/path/to/kaolin-wisp
git clone https://github.com/NVIDIAGameWorks/kaolin-wisp.git "$KAOLIN_WISP_ROOT"
git -C "$KAOLIN_WISP_ROOT" checkout 931707e50f1511fdb4af55eeb4aed4df23b7c2b1
git -C "$KAOLIN_WISP_ROOT" apply "$PWD/requirements/kaolin-wisp.patch"
python -m pip install --no-build-isolation -e "$KAOLIN_WISP_ROOT"
```

Keep `KAOLIN_WISP_ROOT` set when running neural field training or inference. Run the commands below from the ContinuLoc root.

<a name="reproduce-inference-with-the-supplied-models"></a>

## 🔍 Reproduce inference with the supplied models

### 1. Prepare the data and reproduction bundle

Download the data from [ContinuScenes on Hugging Face](https://huggingface.co/datasets/wk666/ContinuScenes). The example below uses scene 03, so you can download just the manifest and that scene. Install `huggingface_hub` for the `hf` command and run `hf auth login` if the repository requires authentication.

```bash
hf download wk666/ContinuScenes --repo-type dataset \
  --include 'dataset_manifest.json' '03/**' \
  --local-dir /path/to/ContinuScenes
```

Keep `dataset_manifest.json` and `03/` under the same ContinuScenes directory. The manifest resolves the UAV images, aligned satellite maps, pose CSV, and metadata within the downloaded layout.

Download the [published reproduction bundle](https://huggingface.co/wk666/ContinuLoc/tree/main/paper_reproduction_bundle) and the two checkpoints for VisLoc 03:

```bash
hf download wk666/ContinuLoc --repo-type model \
  --include 'paper_reproduction_bundle/**' \
    'visloc_interval_train80_mad/shared/visual_encoder_epoch021.pth' \
    'visloc_interval_train80_mad/visloc_03/neural_field_epoch999.pth' \
  --local-dir /path/to/ContinuLoc-models
```

Keep these directories next to each other so `run.yaml` can find the checkpoints:

```text
ContinuLoc-models/
├── paper_reproduction_bundle/
│   ├── run.yaml
│   ├── bundle.yaml
│   ├── configs/
│   ├── assets/
│   ├── splits/
│   └── contracts/
└── visloc_interval_train80_mad/
    ├── shared/visual_encoder_epoch021.pth
    └── visloc_03/neural_field_epoch999.pth
```

The bundle entrypoint fills in paths from `bundle.yaml` and pairs each configuration with its weights, hash grid, frozen split, and data checks.

### 2. Set local paths and choose an experiment

Edit the bundle's `run.yaml`. For example:

```yaml
bundle: bundle.yaml
model_dir: ..
manifest_dir: /path/to/ContinuScenes
output_dir: /path/to/ContinuLoc/gen_fm_exps/paper_reproduction
experiments:
  - visloc_interval_train80_mad
scenes: [visloc_03]
hardware:
  gpu_ids: '0'
  num_worker: 8
  satmaps_on_cpu: true
```

Set `manifest_dir` to the downloaded ContinuScenes directory containing `dataset_manifest.json`. Relative paths in `run.yaml` resolve against the directory containing that file. Set `model_dir` to the supplied model directory if you store the weights separately.

This example evaluates VisLoc 03 with the frozen 80/20 interval split and MAD scale filtering. The bundle also provides `visloc_interval_train80_mad` for VisLoc 04 and `wingtra_interval_train90_mad` for Zurich and Zuchwil. To evaluate another scene, download its data and matching weights, then set `experiments` and `scenes` accordingly.

### 3. Check the configuration and run inference

```bash
python experiments/eval_pose_inference/run.py \
  --config /path/to/ContinuLoc-models/paper_reproduction_bundle/run.yaml \
  --dry-run
```

The preflight checks model paths, scene metadata, frozen assignments, and evaluation settings, then writes resolved configurations. It does not load model weights or execute the search.

Remove `--dry-run` to evaluate every test image in the selected scenes.

```bash
python experiments/eval_pose_inference/run.py \
  --config /path/to/ContinuLoc-models/paper_reproduction_bundle/run.yaml
```

Published weights and locally trained fields use the same [search settings](configs/pose_inference.yaml) and [recall thresholds](configs/pose_inference_recall_thresholds.yaml). All scenes use the Wingtra Table 3 search settings. Recall thresholds are selected by scene. For reproducibility, record the code revision alongside the model revision. Older bundles may contain search and threshold settings that the launcher ignores.

With the shared search settings, the published MAD checkpoints achieved 93.96% (140/149) on VisLoc 03 and 87.59% (127/145) on VisLoc 04 at 100 m, 10° and 1.2×. Earlier VisLoc search settings gave 95.97% on VisLoc 03 and the same Top-1 recall on VisLoc 04.

## Reproduce Table 3 on Zurich and Zuchwil

The interval results use the [April 120 m split](https://huggingface.co/datasets/wk666/ContinuScenes/tree/main/splits_wingtra_oldVersion). The published Wingtra checkpoints and search settings are shared with MAD evaluation. The query sets differ.

| Scene | Train | Test | Final Top-1 recall at 50 m, 10°, 1.2× |
|---|---:|---:|---:|
| Zurich | 2147 | 238 | 70.59% (168/238) |
| Zuchwil | 2603 | 289 | 61.25% (177/289) |

### Evaluate the published weights

Run from the repository root. Skip the model download if you only want to train.

```bash
hf download wk666/ContinuScenes --repo-type dataset \
  --include 'dataset_manifest.json' 'Zurich/**' 'Zuchwil/**' 'splits_wingtra_oldVersion/**' \
  --local-dir ../dataset_ContinuScenes
hf download wk666/ContinuLoc --repo-type model \
  --include 'paper_reproduction_bundle/**' 'wingtra_interval_train90_mad/**' \
  --local-dir ../ContinuLoc-models
```

Set the following fields in `../ContinuLoc-models/paper_reproduction_bundle/run.yaml`. Use the absolute path to your dataset for `manifest_dir`. The two split fields select the historical assignments under that directory. Omit both to evaluate the bundle's MAD assignments.

```yaml
bundle: bundle.yaml
model_dir: ..
manifest_dir: /absolute/path/to/dataset_ContinuScenes
output_dir: outputs
experiments: [wingtra_interval_train90_mad]
scenes: [zurich, zuchwil]
split_dir: splits_wingtra_oldVersion
split_profile: april_2026_scale120m
```

```bash
python experiments/eval_pose_inference/run.py \
  --config ../ContinuLoc-models/paper_reproduction_bundle/run.yaml
```

Check `stage3_progressive_recall_report.json` in each output directory. Use the final stage and the joint distance, rotation and scale metric.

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

## 🧪 Train your own models

The training workflow follows the paper: learn a pose-sensitive visual encoder, compress its descriptors into a neural field for each scene, then perform hierarchical pose inference.

1. [Train the visual encoder (§4.2)](experiments/train_visual_encoder/README.md).
2. [Train a scene-specific neural field (§4.3)](experiments/train_neural_field/README.md).
3. [Evaluate continuous pose inference (§4.4)](experiments/eval_pose_inference/README.md).

Training uses shared ContinuScenes configurations and selects scenes by name. Each experiment directory includes one disabled batch example to customize. See the [configuration guide](configs/README.md) for data paths, frozen splits, and model compatibility.

## 🗺️ Example inference results

<p align="center">
  <img src="./assets/images/search_taizhou03.png" alt="ContinuLoc inference result on Taizhou" width="100%">
  <br><em>Taizhou scene.</em>
</p>

<p align="center">
  <img src="./assets/images/search_zurich.png" alt="ContinuLoc inference result on Zurich" width="100%">
  <br><em>Zurich scene.</em>
</p>

## 📚 Citation

If you use this code or the pretrained models in your research, please cite the [ContinuLoc paper](https://neurips.cc/virtual/2026/poster/149317).

```bibtex
@inproceedings{zhou2026continuloc,
  title     = {{ContinuLoc}: Continuous Pose Inference over Neural Fields for {UAV} Geo-Localization},
  author    = {Weikun Zhou and Jinliang Lin and Yu Zang and Lin Xie and Haiqing Fu
               and Sheng Ao and Shangshu Yu and Zhiming Luo and Cheng Wang},
  booktitle = {Conference on Neural Information Processing Systems (NeurIPS)},
  year      = {2026},
  url       = {https://neurips.cc/virtual/2026/poster/149317}
}
```
