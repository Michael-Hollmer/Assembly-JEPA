# Assembly-JEPA: Using World Models for Fine-Grained Industrial Image Verification

Official PyTorch implementation of the paper:

> **Assembly-JEPA: Using World Models for Fine-Grained Industrial Image Verification**  
> Michael Hollmer<sup>1,2</sup> and Andreas Fischer<sup>1</sup>  
> <sup>1</sup>Deggendorf Institute of Technology, Germany &nbsp;|&nbsp; <sup>2</sup>Zollner Elektronik AG, Germany

[![Paper](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](#citation)
[![Dataset](https://img.shields.io/badge/Datasets-Download_(TBD)-blue.svg)](#datasets--pretrained-checkpoints)
[![Checkpoints](https://img.shields.io/badge/Checkpoints-Download_(TBD)-green.svg)](#datasets--pretrained-checkpoints)

---

## Overview

Automated visual verification of industrial assembly processes (such as control cabinet manufacturing) faces substantial visual variability, localized and subtle state transitions, and scarce labeled defect data.

**Assembly-JEPA** formulates assembly step verification as a self-supervised, action-conditioned **world modeling** task operating on before-and-after image pairs $(\mathbf{x}_t, \mathbf{x}_{t+1})$ and discrete assembly actions $\mathbf{a}_t$. Unlike conventional JEPA-based computer vision approaches that discard the predictor after pretraining, Assembly-JEPA retains both the **encoder** and the **action-conditioned predictor** at inference time:

$$d = 1 - \cos\!\big(p(e(\mathbf{x}_t), \mathbf{a}_t),\, e(\mathbf{x}_{t+1})\big)$$

Valid assembly transitions yield predicted representations that closely match the observed post-action representation, whereas missing steps (*wrong state*) or mismatched operations (*wrong action*) produce high prediction error—without requiring explicit negative or defect examples during training.

### Contributions

Starting from [LeWorldModel](https://arxiv.org/abs/2603.19312), Assembly-JEPA introduces four targeted adaptations for fine-grained spatial verification:

1. **Patch-Based Visual Encoder (`models/encoder.py`):** Replaces the single global CLS token with a modified ResNet-18 backbone (`stride=1` in `layer4`), mapping $512 \times 512$ images to a $32 \times 32$ spatial grid of $D = 64$ dimensional patch embeddings.
2. **ROI Localization (`models/roi.py`):** Computes the spatial $L_2$ difference map $\Delta_{i,j} = \|\mathbf{e}_{t+1,i,j} - \mathbf{e}_{t,i,j}\|_2$ between pre- and post-action patch grids and extracts a clamped $5 \times 5$ token window centered on the peak change.
3. **Action-Conditioned AdaLN Predictor & Max-Pooled Targets (`models/predictor.py`):** An 8-block, 16-head Transformer conditioned on assembly actions via Adaptive Layer Normalization (AdaLN-Zero) with local relative positional embeddings. Appending a single query token trained to predict the max-pooled target $\mathbf{p}_{t+1} = \mathrm{MaxPool}(\mathbf{s}_{t+1}) \in \mathbb{R}^{64}$ prevents trivial identity shortcuts over unchanged background patches.
4. **Inverse Action Prediction & SIGReg (`models/action_predictor.py`):** Combines Sketched Isotropic Gaussian Regularization ($\mathcal{L}_{\text{sigreg}}$) with a single linear head ($\mathcal{L}_{\text{iap}}$) that predicts $\hat{\mathbf{a}}_t$ from $\mathbf{p}_{t+1} - \mathbf{p}_t$, encouraging linearly separable, action-sensitive latent representations:

$$\mathcal{L}_{\text{total}} = (1 - \lambda)\mathcal{L}_{\text{pred}} + \lambda\mathcal{L}_{\text{sigreg}} + \mathcal{L}_{\text{iap}}$$

---

## Repository Structure

```text
Assembly_JEPA/
├── models/
│   ├── __init__.py
│   ├── assembly_jepa.py      # EncoderPredictor container module
│   ├── encoder.py            # Patch-based ResNet-18 encoder (32x32x64 tokens)
│   ├── predictor.py          # Action-conditioned AdaLN-Zero Transformer predictor
│   ├── action_predictor.py   # Linear inverse action prediction head (L_iap)
│   ├── roi.py                # 5x5 peak latent-difference ROI extraction
│   └── sigreg.py             # Sketched Isotropic Gaussian Regularizer (L_sigreg)
├── data/
│   ├── __init__.py           # Dataset factory (control_cabinets & clevr_change)
│   ├── dataset.py            # MontageDataset loader & cabinet-level split verification
│   └── clevr_change.py       # ClevrChange fixed-viewpoint dataset loader
├── train.py                  # Training & evaluation script for Assembly-JEPA
├── baseline.py               # Faithful LeWorldModel (ViT-Tiny CLS) baseline
├── evaluate.py               # Shared evaluation protocol (AUROC, AP, Cluster Bootstrap CI, plots)
├── requirements.txt          # Python package dependencies
└── README.md
```

---

## Prerequisites & Installation

To reproduce our experiments (training or checkpoint evaluation), you need:

1. **Python 3.10+** and a CUDA-capable GPU supporting `bfloat16` mixed precision.
2. The corresponding dataset (**Control Cabinets** and/or **Modified CLEVR-Change**) downloaded and extracted locally — see [Datasets & Pretrained Checkpoints](#datasets--pretrained-checkpoints).

```bash
git clone https://github.com/Michael-Hollmer/Assembly_JEPA.git
cd Assembly_JEPA

python -m venv .venv
# Linux / macOS:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

---

## Datasets & Pretrained Checkpoints

> Downloading and extracting the respective dataset (**Control Cabinets** or **Modified CLEVR-Change**) is required before running `train.py`, `baseline.py`, or `evaluate.py`.

* **Control Cabinets Dataset** *(10 control cabinets, 7 assembly actions, 163 positions, 16,300 $512 \times 512$ image pairs)*: **[Download Dataset](<https://zenodo.org/records/24936413>)**
* **Modified CLEVR-Change Dataset** *(fixed-camera rendering, 12 actions, 20,000 image pairs)*: **[Download Dataset](<https://zenodo.org/records/24936413>)**
* **Pretrained Checkpoints** *(`Assembly-JEPA` & `LeWorldModel` baseline `.pt` weights)*: **[Download Checkpoints](<https://zenodo.org/records/24936413>)**

### Expected Directory Layouts

#### 1. Control Cabinets Dataset (`--dataset control_cabinets`)

`MontageDataset` expects before-and-after image pairs organized by action class and assembly position:

```text
<data_root>/
├── <Action_1>/
│   ├── Before/
│   │   ├── Schaltschrank1_<Position_A>/
│   │   │   ├── 0000.jpg
│   │   │   └── ...
│   │   ├── Schaltschrank9_<Position_B>/
│   │   └── Schaltschrank10_<Position_C>/
│   └── After/
│       ├── Schaltschrank1_<Position_A>/
│       │   ├── 0000.jpg
│       │   └── ...
│       ├── Schaltschrank9_<Position_B>/
│       └── Schaltschrank10_<Position_C>/
├── <Action_2>/
│   └── ...
```

To evaluate generalization to unseen assemblies without data leakage, the dataset splits at the control cabinet level using the position folder prefix before the first `_`:
* **Train:** `Schaltschrank1` – `Schaltschrank8`
* **Validation:** `Schaltschrank9`
* **Test:** `Schaltschrank10`

#### 2. Modified CLEVR-Change Dataset (`--dataset clevr_change`)

`ClevrChange` expects sorted pre-change images, post-change images, and scene metadata JSON files, partitioned deterministically into 80% train / 10% validation / 10% test:

```text
<data_root>/
├── images/          # Pre-change images
├── change_images/   # Post-change images
└── scenes/          # Scene transformation JSON metadata
```

---

## Usage

### 1. Train Assembly-JEPA

Trains Assembly-JEPA for 50 epochs (`batch_size=64`, `lr=1e-4`, $\lambda = 0.01$), tracks validation AUROC after each epoch, saves the best checkpoint, and automatically evaluates it on the held-out test split:

```bash
# Train on Control Cabinets (default)
python train.py --dataset control_cabinets --data-root datasets/ControlCabinets --seed 1

# Train on Modified CLEVR-Change
python train.py --dataset clevr_change --data-root datasets/ClevrChange --seed 1
```

Optional arguments:
* `--dataset`: `control_cabinets` (default) or `clevr_change`.
* `--seed`: Random seed for weight initialization and DataLoader shuffling (default: `1`).
* `--checkpoint`: Custom file path for saving the best `.pt` model checkpoint (defaults to `montage_jepa_seed_<seed>.pt` or `clevr_jepa_seed_<seed>.pt`).

### 2. Train the LeWorldModel Baseline

Trains the global-latent LeWorldModel baseline under the identical dataset split and evaluation protocol:

```bash
python baseline.py --dataset control_cabinets --data-root datasets/ControlCabinets --seed 1
```

### 3. Evaluate a Saved Checkpoint

To reproduce the test metrics (AUROC, Average Precision, 95% cluster-bootstrap confidence intervals, stratified AUROC per failure mode) and generate diagnostic ROC / Precision-Recall / score histogram plots (`eval_curves_*.png`) from a pretrained checkpoint:

```bash
# Evaluate Assembly-JEPA on Control Cabinets
python evaluate.py \
    --dataset control_cabinets \
    --data-root datasets/ControlCabinets \
    --checkpoint montage_jepa_seed_1.pt \
    --model-type assembly_jepa \
    --split test

# Evaluate Assembly-JEPA on Modified CLEVR-Change
python evaluate.py \
    --dataset clevr_change \
    --data-root datasets/ClevrChange \
    --checkpoint clevr_jepa_seed_1.pt \
    --model-type assembly_jepa \
    --split test

# Evaluate LeWorldModel baseline on Control Cabinets
python evaluate.py \
    --dataset control_cabinets \
    --data-root datasets/ControlCabinets \
    --checkpoint lewm_seed_1.pt \
    --model-type baseline \
    --split test
```

---

## Main Results

### Held-Out Test Set Performance (Fig. 5)

| Dataset | Actions | Image Pairs | Model | Test AUROC | Test AP |
| :--- | :---: | :---: | :--- | :---: | :---: |
| **Control Cabinets** (Unseen Cabinet 10) | 7 | 16,300 | **Assembly-JEPA** | **86.9%** | **0.805** |
| **Modified CLEVR-Change** | 12 | 20,000 | **Assembly-JEPA** | **99.5%** | **0.990** |

### Validation Ablation Study on Control Cabinets (Table I)

| Configuration | ROI Localization | Inverse Action Pred. ($\mathcal{L}_{\text{iap}}$) | Max Pooling | Eval Setting | Val AUROC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| LeWorldModel Baseline | ✗ | ✗ | ✗ | Standard | 50.0% |
| ROI Only | ✓ | ✗ | ✗ | Standard | 79.5% |
| ROI Only | ✓ | ✗ | ✗ | Hard wrong state | 59.9% |
| + Inverse Action Prediction | ✓ | ✓ | ✗ | Hard wrong state | 76.1% |
| + Max Pooling | ✓ | ✓ | ✓ | Hard wrong state | 81.3% |
| **Assembly-JEPA (Full)** | ✓ | ✓ | ✓ | **Standard** | **88.5%** |

---

## Citation

If you find this repository or our datasets useful in your research, please cite our paper:

```bibtex
@misc{hollmer2026assemblyjepausingworldmodels,
      title={Assembly-JEPA: Using World Models for Fine-Grained Industrial Image Verification}, 
      author={Michael Hollmer and Andreas Fischer},
      year={2026},
      eprint={2611.30530},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.30530}, 
}
```