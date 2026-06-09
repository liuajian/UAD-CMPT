# UAD-CMPT: Unified Face Attack Detection via Bidirectional Cross-Modal Prompt Tuning

UAD-CMPT is a CLIP-based framework for **Unified Face Attack Detection (UAD)**. It targets a single live/fake detector for both physical presentation attacks and digital face forgery attacks. The key idea is bidirectional cross-modal prompt transfer: text cues induce category-aware visual prompts, while visual evidence refines the text-side decision context.

![UAD-CMPT framework](figures/framework.png)

This repository contains the CMPT trainer, dataset wrappers, CLIP/Dassl integration, and runnable scripts for UAD and baseline experiments.

The framework consists of four core components:

| Component                                    | What it does                                                                                                                          | Where it lives                                                                                          |
| -------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| **CMPT** (Cross-Modal Prompt Tuning)         | Freezes the pretrained CLIP encoders and learns prompt modules for layer-wise vision-language interaction.                            | [`trainers/cmpt.py`](trainers/cmpt.py), [`clip/model.py`](clip/model.py)                                |
| **CPI** (Class-aware Prompt Induction)       | Uses class-conditioned live/fake text cues to query patch tokens and generate category-specific visual prompt residuals.              | [`trainers/cmpt.py`](trainers/cmpt.py) (`ClassAwarePromptInduction`, `SparseClassAwarePromptInduction`) |
| **Sparse patch filtering**                   | Scores visual patch tokens and keeps a compact top-k candidate pool before CPI cross-attention.                                       | [`trainers/cmpt.py`](trainers/cmpt.py) (`SparsePatchSelector`)                                          |
| **ECR** (Evidence-guided Context Refinement) | Extracts class-related visual evidence from patch features, pools it, and projects it back as instance-conditioned text context bias. | [`trainers/cmpt.py`](trainers/cmpt.py) (`EvidenceGuidedContextRefinement`, `MultiModalPromptLearner`)   |

---

## Repository Layout

```text
TPAMI2026_CMPT_paper/
|-- figures
    |-- framework.png           # CMPT framework figure
    `-- motivation.png          # Motivation figure
|-- train.py                    # Main training/evaluation entry point
|-- clip/                       # CLIP backbone with CMPT/IVLP/MaPLe prompt hooks
|   |-- clip.py
|   |-- model.py                # VisionTransformer_CMPT and ResidualAttentionBlock_CMPT
|   `-- simple_tokenizer.py
|-- configs/
|   |-- datasets/
|   |   |-- c_data.yaml         # Intra/UAD color-data loader
|   |   `-- dg_data.yaml        # Domain-generalization loader
|   `-- trainers/
|       |-- CMPT/
|       |   `-- vit_b1_l10_n2.yaml
|       `-- IVLP/
|           `-- vit_b1_l10_n2.yaml
|-- datasets/
|   |-- in_data.py              # C_DATA for intra/UAD protocols
|   |-- dg_data.py              # DG_DATA for cross-domain protocols
|   |-- wrapper.py              # FAS_RGB / FAS_RGB_VAL transforms and datasets
|   `-- samplers.py             # Domain sampler helpers
|-- scripts/
|   |-- start_uad_cmpt.sh       # CMPT UAD script example
|   |-- start_uni_p1.sh         # UniAttackData P1 CMPT script
|   |-- start_uni_p1.1.sh       # UniAttackData P1.1 CMPT script
|   `-- start_uad_ivlp_0.sh     # IVLP baseline script
|-- trainers/
|   |-- cmpt.py                 # CMPT trainer and prompt learner
|   |-- independentVL.py        # IVLP baseline trainer
|   |-- clip.py                 # CLIP baseline trainer
|   |-- maple.py
|   `-- trainer_fas.py          # Base FAS trainer, checkpointing, eval loop
|-- util/
|   |-- evaluator.py            # FAS metrics
|   |-- loss.py
|   `-- utils_FAS.py
`-- Dassl.pytorch/              # Local Dassl.pytorch copy
```

---

## Installation

The code is built on PyTorch, CLIP, and Dassl.pytorch. Use a CUDA/PyTorch version that matches your machine.

### 1. Create an environment

```bash
conda create -n cmpt python=3.10 -y
conda activate cmpt
```

### 2. Install PyTorch

```bash
# Example for CUDA 11.8. Adjust this command for your CUDA version.
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install Dassl and Python dependencies

This repository already includes a local `Dassl/` directory. You can either install it in develop mode:

```bash
git clone https://github.com/KaiyangZhou/Dassl.pytorch.git
cd Dassl.pytorch/
pip install -r requirements.txt
python setup.py develop
cd ..
```

or follow the provided scripts, which add both `Dassl/` and the repository root to `PYTHONPATH`.

Install the remaining common dependencies:

```bash
pip install ftfy regex tqdm yacs scikit-learn scipy tensorboard pillow numpy six PyYAML
```

### 4. CLIP checkpoint

The CLIP loader in [`clip/clip.py`](clip/clip.py) downloads the official CLIP checkpoint automatically on first use, usually into `~/.cache/clip/`. The default CMPT config uses `ViT-B/16`.

---

## Dataset

Labels follow the binary UAD convention:

| Label | Class name |
| ----- | ---------- |
| `0`   | `live`     |
| `1`   | `fake`     |

### C_DATA: intra/UAD protocols

`configs/datasets/c_data.yaml` registers `C_DATA`, implemented in [`datasets/in_data.py`](datasets/in_data.py). The protocol string is passed by `--protocol`, for example:

```bash
--protocol UniAttackData@p1
```

For image input (`--is_video 0`), organize protocol files as:

```text
DATA_ROOT/
|-- UniAttackData/
|   `-- protocol/
|       |-- UniAttackData@p1_image_train.txt
|       |-- UniAttackData@p1_image_dev.txt
|       `-- UniAttackData@p1_image_test.txt
`-- relative/path/to/images/...
```

Each image protocol file contains:

```text
relative/image/path.jpg 0
relative/image/path.jpg 1
```

For video input (`--is_video 1`), use:

```text
DATA_ROOT/
|-- UniAttackData/
|   `-- protocol/
|       |-- UniAttackData@p1_video_train.txt
|       |-- UniAttackData@p1_video_dev.txt
|       `-- UniAttackData@p1_video_test.txt
`-- relative/video/folder/
    `-- crop/                  # fallback order: crop -> color -> video folder
        |-- frame001.jpg
        `-- frame002.jpg
```

Each video protocol file contains:

```text
relative/video/folder 0
relative/video/folder 1
```

You can append a frame-sampling count to video protocols with `#`, for example `UniAttackData@p1#4`.

### DG_DATA: domain-generalization protocols

`configs/datasets/dg_data.yaml` registers `DG_DATA`, implemented in [`datasets/dg_data.py`](datasets/dg_data.py). It expects video-style protocol files under:

```text
DATA_ROOT/
`-- dg_protocol/
    |-- M_video_train.txt
    |-- M_video_dev.txt
    |-- M_video_test.txt
    |-- C_video_train.txt
    `-- ...
```

Use `@` to separate source and target domains, and `-` to combine domains:

```bash
# Train on M, C, I and evaluate on O
--protocol M-C-I@O

# Same protocol, sampling 4 frames per training video
--protocol 4@M-C-I@O
```

---

## Usage

All experiments are launched through [`train.py`](train.py). Ready-to-run examples live in [`scripts/`](scripts/). Before running a script, edit its `DATA`, `OUTPUT`, `GPUS`, `SEEDS`, `PROTOCOL`, and `IS_VIDEO` variables to match your machine.

### Train CMPT on a UAD protocol

```bash
bash scripts/start_uad_cmpt.sh
```

The current script is configured as a CMPT UAD example and should be edited for your target protocol. A typical CMPT invocation looks like:

```bash
python train.py \
    --gpu_ids 0 \
    --root /path/to/data \
    --protocol UniAttackData@p1 \
    --is_video 0 \
    --preprocess resize_crop_rotate_flip_ColorJitter \
    --seed 0 \
    --trainer CMPT \
    --dataset-config-file configs/datasets/c_data.yaml \
    --config-file configs/trainers/CMPT/vit_b1_l10_n2.yaml \
    --output-dir /path/to/output/CMPT/vit_b1_l10_n2/UniAttackData@p1/default_yaml/seed0
```

### UniAttackData examples

```bash
bash scripts/start_uni_p1.sh
bash scripts/start_uni_p1.1.sh
```

### IVLP baseline

```bash
bash scripts/start_uad_ivlp_0.sh
```

### Evaluation only

The current `train.py` evaluation path loads checkpoints from `--output-dir`. Point `--output-dir` to a finished run directory:

```bash
python train.py \
    --gpu_ids 0 \
    --root /path/to/data \
    --protocol UniAttackData@p1 \
    --is_video 0 \
    --trainer CMPT \
    --dataset-config-file configs/datasets/c_data.yaml \
    --config-file configs/trainers/CMPT/vit_b1_l10_n2.yaml \
    --output-dir /path/to/output/CMPT/vit_b1_l10_n2/UniAttackData@p1/default_yaml/seed0 \
    --eval-only
```

To load a specific epoch, add:

```bash
--load-epoch 20
```

---

## Important CLI Flags

| Flag                    | Description                                                                                                                        |
| ----------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| `--gpu_ids`             | GPU id list as a comma-separated string, e.g. `0` or `0,1`. CMPT uses the first id as `cuda:<id>`.                                 |
| `--root`                | Dataset root directory.                                                                                                            |
| `--protocol`            | Protocol name. For `C_DATA`, examples are `UniAttackData@p1` or `JFSFDB@p2`; for `DG_DATA`, examples are `M-C-I@O` or `4@M-C-I@O`. |
| `--is_video`            | `0` for image protocols, `1` for video protocols.                                                                                  |
| `--preprocess`          | Transform recipe parsed by `datasets/wrapper.py`, e.g. `resize_crop_rotate_flip_ColorJitter`.                                      |
| `--trainer`             | Trainer name, e.g. `CMPT`, `IVLP`, or `CLIP`.                                                                                      |
| `--dataset-config-file` | Dataset YAML, e.g. `configs/datasets/c_data.yaml` or `configs/datasets/dg_data.yaml`.                                              |
| `--config-file`         | Trainer YAML, e.g. `configs/trainers/CMPT/vit_b1_l10_n2.yaml`.                                                                     |
| `--output-dir`          | Directory for logs, TensorBoard files, and checkpoints. Also used as the checkpoint source for `--eval-only`.                      |
| `--resume`              | Resume training from an existing checkpoint directory.                                                                             |
| `--seed`                | Random seed.                                                                                                                       |
| `--eval-only`           | Skip training and evaluate val/test using the checkpoint in `--output-dir`.                                                        |
| `--load-epoch`          | Load `model.pth.tar-<epoch>` instead of `model-best.pth.tar` during evaluation.                                                    |
| `opts`                  | Extra yacs config overrides appended at the end of the command.                                                                    |

---

## CMPT Config

The default CMPT config is [`configs/trainers/CMPT/vit_b1_l10_n2.yaml`](configs/trainers/CMPT/vit_b1_l10_n2.yaml).

| Config key                             | Default in CMPT YAML | Description                                                                                    |
| -------------------------------------- | --------------------:| ---------------------------------------------------------------------------------------------- |
| `TRAINER.CMPT.N_CTX`                   | `2`                  | Number of learnable text context tokens.                                                       |
| `TRAINER.CMPT.N_VTOK`                  | `2`                  | Number of visual prompt tokens. CMPT expects this to match the two classes, `live` and `fake`. |
| `TRAINER.CMPT.CTX_INIT`                | `"a photo of a"`     | Text context initialization.                                                                   |
| `TRAINER.CMPT.PROMPT_DEPTH`            | `12`                 | Number of transformer layers with CMPT prompt interaction.                                     |
| `TRAINER.CMPT.USE_CPI`                 | `True`               | Enable Class-aware Prompt Induction.                                                           |
| `TRAINER.CMPT.USE_CPI_SPARSE_SELECTOR` | `True`               | Enable sparse patch candidate filtering before CPI attention.                                  |
| `TRAINER.CMPT.CPI_TOPK_RATIO`          | `0.5`                | Ratio of patch tokens retained for CPI.                                                        |
| `TRAINER.CMPT.CPI_ALPHA_INIT`          | `0.2`                | Residual scale for text-induced visual prompts.                                                |
| `TRAINER.CMPT.USE_CPI_SEPARATION`      | `True`               | Encourage live/fake visual prompts to be separated.                                            |
| `TRAINER.CMPT.CPI_SEPARATION_WEIGHT`   | `0.05`               | Weight of the CPI separation objective.                                                        |
| `TRAINER.CMPT.USE_ECR`                 | `True`               | Enable Evidence-guided Context Refinement.                                                     |
| `TRAINER.CMPT.ECR_ALPHA_INIT`          | `1`                  | Scale for text-side semantic bias from visual evidence.                                        |
| `TRAINER.CMPT.ECR_POOL`                | `"topk"`             | Evidence pooling mode: `topk`, `mean`, or `attn`.                                              |
| `TRAINER.CMPT.ECR_TOPK_RATIO`          | `0.1`                | Ratio for top-k ECR evidence pooling.                                                          |
| `TRAINER.CMPT.LABEL_SMOOTHING`         | `0.0`                | Label smoothing for the cross-entropy loss.                                                    |
| `TRAINER.CMPT.USE_MLP_ADAPTER`         | `False`              | Optional MLP adapters in selected CLIP layers.                                                 |

Example ablations can be run by appending yacs overrides:

```bash
# Disable CPI
python train.py ... TRAINER.CMPT.USE_CPI False

# Disable ECR
python train.py ... TRAINER.CMPT.USE_ECR False

# Disable sparse CPI filtering
python train.py ... TRAINER.CMPT.USE_CPI_SPARSE_SELECTOR False

# Change CPI candidate ratio and ECR pooling ratio
python train.py ... TRAINER.CMPT.CPI_TOPK_RATIO 0.25 TRAINER.CMPT.ECR_TOPK_RATIO 0.05
```

---

## Training and Evaluation Details

During training, CMPT updates the prompt learner parameters and optional adapter parameters, while the pretrained CLIP image and text encoders remain frozen. The training loop uses balanced live/fake pairs in the batch wrappers, computes live/fake cross-entropy, and optionally adds CPI prompt separation or CPI attention regularization.

During evaluation, validation scores are used to select a threshold, and the same threshold is applied to the test split. The evaluator in [`util/evaluator.py`](util/evaluator.py) reports:

```text
ACC, APCER, BPCER, ACER, HTER, AUC, EER, TPR, Threshold
```

Lower `ACER`, `EER`, and `HTER` are better; higher `ACC`, `AUC`, and `TPR` are better.

---

## Outputs

Each run writes logs, TensorBoard events, and checkpoints to `OUTPUT_DIR`:

```text
OUTPUT_DIR/
|-- log.txt
|-- tensorboard/
`-- MultiModalPromptLearner/
    |-- model-best.pth.tar
    `-- model.pth.tar-<epoch>
```

For IVLP, the checkpoint subdirectory is `VLPromptLearner/`; for CLIP, it is named according to the CLIP variant, such as `CLIP@VL/`.

---

## Acknowledgements

This codebase builds on [CLIP](https://github.com/openai/CLIP), [Dassl.pytorch](https://github.com/KaiyangZhou/Dassl.pytorch), and prompt-learning codebases such as CoOp, CoCoOp, MaPLe, and IVLP. We thank the authors for releasing their code.
