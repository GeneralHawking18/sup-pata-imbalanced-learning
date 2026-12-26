# PATA and Sup-PATA: few-shot prototypes for imbalanced image classification

[Tiếng Việt](README.vi.md)

This repository holds the classification code of my bachelor thesis, *Handling
imbalancing problem in real-world image dataset* (Hanoi University of Science and
Technology, School of Information and Communications Technology, 2024). I did the work
at the BKAI lab, supervised by Dr. Dang Tuan Linh.

The thesis proposes two ways to train an image classifier on long-tailed data:

- **PATA** (ProtoNet with ATtention and Aligner)
- **Sup-PATA** (Supervised ProtoNet with Perceiver ATtention & Aligner)

The code was written in a single Kaggle notebook, which is kept unchanged (outputs
cleared) in [`notebooks/longtail-learning-new.ipynb`](notebooks/longtail-learning-new.ipynb).
`src/sup_pata` is that notebook split into modules. I copied the cells and only changed
what was needed to run outside Kaggle. Every module lists its changes at the top.
[What changed in the port](#what-changed-in-the-port) explains where the code and the
thesis disagree. Please read that section before comparing numbers.

## Problem

In a long-tailed dataset a few classes have most of the images. A classifier trained
the usual way does well on those head classes and badly on the rare ones. The thesis
used a motorbike dataset from traffic cameras. Two of its five classes make up less
than 2% of the training set each: 714 and 69 images, against about 10,000 for each of
the large classes. Reweighting the loss is the standard fix, but it does not fit a
prototypical network, whose logits come from distances. Both methods below therefore
train with **class-balanced few-shot episodes**: each step samples N classes and K
support plus Q query images per class, whatever the class sizes are. Then they add
three things on top:

1. **Attention instead of a plain mean** when building class prototypes from the
   support set.
2. A **linear aligner**: a linear layer on the encoder features, trained with
   cross-entropy on the global class ids. It acts as a second, ordinary classification
   head next to the prototype head (multi-task learning).
3. **VICReg self-supervision** on two augmented views of every image (without the
   expander), plus **label smoothing** on the prototype loss.

The training loss is

```math
\mathcal{L} = \lambda\,\mathcal{L}_{\mathrm{proto}} + \phi\,\mathcal{L}_{\mathrm{VICReg}} + \sigma\,\mathcal{L}_{\mathrm{align}}
```

$`\mathcal{L}_{\mathrm{proto}}`$ is cross-entropy with label smoothing on the prototype logits,
$`\mathcal{L}_{\mathrm{VICReg}}`$ is the self-supervised loss, and $`\mathcal{L}_{\mathrm{align}}`$ is
cross-entropy on the aligner logits.

The thesis pipeline as a whole (data collection, annotation, and a backbone with a
detachable imbalance-handling module):

![Thesis pipeline](docs/figures/overview-flow.png)

## Methods

### PATA: in-task attention over the support set

![PATA attention](docs/figures/pata-attention.png)

For each class k in the episode, the query feature attends to the K support features of
that class, giving one prototype per (query, class) pair:

```math
\begin{aligned}
\mathbf{Q} &= \mathbf{z}_{q}\,\mathbf{W}_Q^{\top} + \mathbf{b}_Q, \qquad
\mathbf{K}^{(k)} = \mathbf{z}_{sp}^{(k)}\,\mathbf{W}_K^{\top}, \qquad
\mathbf{V}^{(k)} = \mathbf{z}_{sp}^{(k)}\,\mathbf{W}_V^{\top} \\[6pt]
\mathbf{A}^{(k)} &= \mathrm{softmax}\!\left(\mathbf{Q}\,{\mathbf{K}^{(k)}}^{\top}\right), \qquad
\mathbf{P}^{(k)} = \frac{\mathbf{A}^{(k)}\,\mathbf{V}^{(k)}}{\sqrt{d}} \\[6pt]
\mathrm{logit}_{i,k} &= -\left\lVert \mathbf{Q}_i - \mathbf{P}^{(k)}_i \right\rVert_2
\end{aligned}
```

Here $`\mathbf{z}_q`$ holds the query features (one row per query image), $`\mathbf{z}_{sp}^{(k)}`$ the
support features of class $`k`$, and $`d`$ the feature dimension. $`\mathbf{A}^{(k)}`$ has one row per query
and one column per support image. $`\mathbf{P}^{(k)}_i`$ is the prototype of class $`k`$ for query $`i`$.
In the code the key and value layers also have a bias term, which the thesis leaves out.

Code: `sup_pata.models.pata` (`CrossAttention`, `PATA`). At inference the thesis keeps the
attention module and uses a small support set.

### Sup-PATA: learned class prototypes via a Perceiver resampler

![Sup-PATA attention](docs/figures/sup-pata-attention.png)

PATA needs a support set at test time, and its answer depends on which support images
are picked. Sup-PATA keeps one learned latent vector per class
(`latent_sp_features`, shape `num_classes x d`). In every episode a Perceiver resampler
(as in Flamingo) lets these class latents attend to the episode's support features and
to each other. Its output replaces the stored latents, and queries are classified by
distance to them. In the thesis version a support-label mask limits each class latent to
the support samples of its own class.

![Sup-PATA inference](docs/figures/sup-pata-inference.png)

At inference only the encoder and the stored class latents are needed. The Perceiver,
aligner and VICReg parts can be dropped.

In the code, though, the shipped configs evaluate with the aligner head, as the
notebook's validation step did. `eval_head: proto` gives the distance-to-latents
prediction shown in the figure. See also the notes on the Perceiver gradient below.

Code: `sup_pata.models.protonet.PrototypicalNetworks` (also exported as `SupPATA`) and
`sup_pata.models.attention`.

### Shared parts

| Part | Code |
| --- | --- |
| Episodic N-way K-shot sampler | `sup_pata.data.sampler.TaskSampler` (adapted from easyfsl) |
| Double augmentation for VICReg | `sup_pata.data.transforms` (`VICreg_LowTransform` is the thesis table, `VICreg_MediumTransform` was used for CIFAR) |
| VICReg loss (no expander) | `sup_pata.losses.VICregLoss` |
| Baseline (encoder + MLP head, plain mini-batches) | `sup_pata.models.typical.TypicalModel` |
| Metrics (accuracy, macro-F1, balanced accuracy, G-Mean, head/mid/tail) | `sup_pata.metrics.evaluate` |
| Encoders | ResNet-32 for CIFAR (with LDAM's `NormedLinear`), torchvision ResNet-18 and ConvNeXt-T, timm ConvNeXt-V2 and CLIP ViT-B/32 |

## Layout

```
configs/                 one YAML file per experiment (keys mirror the notebook's configs dict)
docs/figures/            method figures from the thesis
notebooks/               the original Kaggle notebook, outputs cleared
scripts/strip_notebook.py
src/sup_pata/
  data/                  datasets (CIFAR-LT, Motorbike, NAVER, ImageNet-LT), transforms, sampler, data modules
  models/                encoders, attention, pata.py, protonet.py (Sup-PATA), typical.py (baseline)
  losses.py metrics.py scheduler.py config.py
  train.py evaluate.py   command-line entry points
tests/                   CPU tests, no downloads
```

## Install

Requires Python 3.10 or 3.11 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                 # core dependencies
uv sync --extra hf      # optional: Hugging Face CLIP encoder and the HF copy of CIFAR-10-LT
```

## Run

```bash
# Sup-PATA on CIFAR-10-LT (imbalance ratio 0.01); CIFAR-10 is downloaded to ./data
uv run python -m sup_pata.train --config configs/cifar10_lt_sup_pata.yaml

# override any value from the command line
uv run python -m sup_pata.train --config configs/cifar10_lt_pata.yaml \
    --set trainer.max_epochs=3 --set trainer.accelerator=mps

# evaluate a checkpoint on the test split
uv run python -m sup_pata.evaluate --config configs/cifar10_lt_sup_pata.yaml \
    --ckpt checkpoints/cifar10_lt_sup_pata/last.ckpt
```

Configs:

| File | What |
| --- | --- |
| `cifar10_lt_sup_pata.yaml` | Sup-PATA, values from the notebook's last run (cell 42) |
| `cifar10_lt_pata.yaml` | PATA with the same settings, except `lambda_supervised: 1` (with 0 the attention gets no gradient) |
| `cifar10_lt_baseline.yaml` | ResNet-32 + MLP, plain training (not a thesis experiment) |
| `motorbike_sup_pata.yaml`, `motorbike_pata.yaml` | Thesis hyperparameter table: ResNet-18, 224 px, 4-way 5-shot 10-query, 500 episodes, Adam 1e-4, lambda 1, phi 0.5, sigma 1, label smoothing 0.15 |
| `motorbike_baseline.yaml` | ResNet-18 + MLP baseline |

TensorBoard logs go to `logs/`, checkpoints to `checkpoints/`. After training, the test
metrics are written to `logs/<name>/version_*/test_metrics.json`. On Apple silicon, set
`PYTORCH_ENABLE_MPS_FALLBACK=1` in case an operator is missing on MPS.

Pretrained CIFAR encoder: the notebook's last run loaded an LDAM-DRW ResNet-32 checkpoint
from a private Kaggle model and froze it. That file is not included. If you have one,
set `encoder.weights: path/to/best_model.pth` and `encoder.freeze: true`.

## Tests

```bash
uv run pytest
```

The tests run on CPU in a few seconds. They cover Perceiver and cross-attention shapes and
masking, the task sampler (N-way K-shot plus query episodes, and that episode labels map
back to dataset labels, with and without VICReg views), `evaluate` against scikit-learn,
a two-step training run of PATA, Sup-PATA and the baseline on random tensors, loading
every config, and a full `train` plus `evaluate` run of each Motorbike config on a tiny
fake dataset in the Motorbike folder layout.

## Data

**CIFAR-10-LT / CIFAR-100-LT.** These are built from torchvision CIFAR with the usual
exponential profile (Cao et al., 2019). With ratio 0.01, CIFAR-10-LT keeps
[5000, 2997, 1796, 1077, 645, 387, 232, 139, 83, 50] training images per class. The test
set stays balanced. They are downloaded automatically.

**Motorbike dataset (not included).** It was collected and labelled by another BKAI
team from surveillance and traffic cameras. It is not mine to publish. If you have
access, lay it out like this and set `data.root`:

```
motorbike/
  train/1/*.jpg ... train/5/*.jpg
  val/1/*.jpg   ... val/5/*.jpg
  test/1/*.jpg  ... test/5/*.jpg
```

The folder names are the classes 1 to 5: motorbikes with license plates, motorbike
types, electric motorbikes, large-displacement motorbikes, and others. They map to labels
0 to 4. Split sizes in the thesis:

| Split | 1 | 2 | 3 | 4 | 5 | Sum | "Total" in the thesis table |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 9071 | 9930 | 714 | 69 | 10411 | 30195 | 40725 |
| val | 2591 | 2837 | 204 | 19 | 2974 | 8625 | 9725 |
| test | 1297 | 1419 | 103 | 11 | 1488 | 4318 | 5318 |

The per-class counts match what the notebook printed for the labelled folders. The
thesis "Total" column is larger, and its percentages are computed against it.

**NAVER dataset (not included).** It is owned by NAVER Corporation and was shared for a
joint project with HUST. The notebook has a loader (`Naver2Dataset`) that rounds the mean
opinion score to a 0 to 4 class. Expected layout:

```
naver/
  annotations/distributions_sets.csv   # columns: image_name, MOS, set (train / val / test)
  images/<image_name>
```

**ImageNet-LT.** `ImageNetLTDataset` reads the standard `ImageNet_LT_{train,val,test}.txt`
split files (`dataset.kwargs.label_path`) and the ILSVRC2012 `CLS-LOC` image folder
(`data.root`).

## Results

### From the thesis (Motorbike classification, 224x224)

These numbers come from Chapter 5 of the thesis. They were produced on Kaggle (P100)
with earlier versions of the notebook. This repository does not reproduce them, because
the dataset is not public and the exact notebook state behind each row was not kept.

Experiment 1 (5-shot support set). The thesis caption says "PATA and Sup-PATA", but the
rows are ProtoNet and Sup-PATA:

| Model | Accuracy | Macro-F1 |
| --- | --- | --- |
| ProtoNet | 0.723 | 0.560 |
| Sup-PATA | **0.767** | **0.653** |

Experiment 2, compared with decoupling (Kang et al., 2020):

| Model | Accuracy | Macro-F1 | Bal-Acc |
| --- | --- | --- | --- |
| Decoupling + cRT | 0.773 | 0.651 | 0.641 |
| PATA | **0.781** | **0.684** | **0.683** |

Experiment 3, ablation of PATA. The baseline is ResNet-18 + MLP. FSL = few-shot
episodes, LS = label smoothing, SSL = VICReg. The thesis underlines the second-best
value; here it is in italics.

| Model | Accuracy | Macro-F1 | Bal-Acc | G-Mean |
| --- | --- | --- | --- | --- |
| Baseline | 0.764 | 0.592 | 0.583 | 0.0 |
| Decoupling cRT | 0.773 | 0.651 | 0.641 | 0.242 |
| FSL | 0.767 | 0.627 | 0.625 | 0.169 |
| FSL + LS | *0.780* | 0.643 | 0.651 | *0.251* |
| FSL + LS + SSL | 0.776 | *0.666* | 0.634 | 0.266 |
| FSL + LS + SSL + Aligner | **0.781** | **0.684** | **0.683** | **0.347** |

(The thesis marks 0.251 as second-best G-Mean although 0.266 is higher. The table is
copied as printed.)

### NAVER image quality regression (thesis only, code not in this repository)

The thesis also has a regression part: a CLIP image encoder with a residual MLP head,
LDS and FDS (Yang et al., 2021), on the NAVER dataset. That code is not in this notebook
and is not included here. The table is reported in the thesis (MAE, lower is better;
MAE3 and MAE4 are for the rare score levels 3 and 4):

| Model | MAE | MAE3 | MAE4 | MAE 3&4 |
| --- | --- | --- | --- | --- |
| NIMA | 0.44 | 0.95 | 1.75 | 0.96 |
| HyperIQA | 0.39 | 1.12 | 1.79 | 1.45 |
| GraphIQA | 0.48 | 1.01 | 1.69 | 1.02 |
| ConvNeXt | 0.38 | 0.63 | 1.18 | 0.64 |
| ConvNeXt x CLIP | **0.36** | 0.86 | 1.54 | 0.87 |
| CLIP | 0.37 | 1.01 | 1.45 | 1.02 |
| CLIP + LDS | 0.38 | 0.43 | 0.93 | 0.44 |
| CLIP + LDS + FDS | 0.38 | **0.34** | **0.59** | **0.35** |

### Last recorded run of the notebook (CIFAR-10-LT, ratio 0.01)

This is the output saved in the notebook (cell 44), Sup-PATA config of
`configs/cifar10_lt_sup_pata.yaml`, 20 epochs of 200 episodes on a Kaggle GPU:

| Epoch | Accuracy | Macro-F1 | Head / Mid / Tail acc. |
| --- | --- | --- | --- |
| 0 | 0.736 | | |
| best (13) | 0.754 | | |
| last (19) | 0.751 | 0.751 | 0.80 / 0.71 / 0.75 |

How to read it: the encoder was a pretrained LDAM-DRW ResNet-32 and was **frozen**, and
`lambda_supervised` was 0. Predictions come from the aligner head, and "validation" was
the CIFAR-10 test set, which was also used to pick checkpoints. So this number is mostly
a linear head trained on a strong pretrained long-tail backbone. It is not a clean
measure of Sup-PATA.

### Smoke run in this repository

A short check that the pipeline runs end to end on a laptop. It is **not a
reproduction** of anything above. Setup: CIFAR-10-LT (ratio 0.01, seed 0), ResNet-32
trained **from scratch** (no pretrained weights), **3 epochs**, Apple M1 Max (MPS),
otherwise the configs as shipped. One few-shot epoch (200 episodes) took about 35 to 40
seconds. Metrics are on the balanced CIFAR-10 test set, with the final weights.

| Config | Accuracy | Macro-F1 | Head / Mid / Tail acc. |
| --- | --- | --- | --- |
| `cifar10_lt_sup_pata.yaml` | 0.536 | 0.534 | 0.71 / 0.49 / 0.42 |
| `cifar10_lt_pata.yaml` | 0.512 | 0.501 | 0.72 / 0.45 / 0.39 |
| `cifar10_lt_baseline.yaml` | 0.280 | 0.164 | 0.83 / 0.08 / 0.00 |

Both few-shot rows are aligner-head predictions (`eval_head: aligner`). The gap to the
baseline therefore mostly reflects class-balanced episodic sampling plus the aligner,
not the attention modules. Three epochs is also far too short to rank the methods. The baseline also makes a different
number of updates (3 x 97 batches, against 3 x 200 episodes for the few-shot models).
`sup_pata.evaluate` on the saved `last.ckpt` gives the same Sup-PATA numbers.

Command:

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 uv run python -m sup_pata.train \
    --config configs/cifar10_lt_sup_pata.yaml \
    --set trainer.max_epochs=3 --set trainer.accelerator=mps \
    --set data.datamodule.train_num_workers=4
```

## What changed in the port

These changes were needed to run outside Kaggle. The module docstrings have the details.

- `'cuda'` hard-coded in several places now uses the module's device. The global `model`
  in `configure_optimizers` is now `self`. Notebook globals (`img_size`, the dataset
  class) are now arguments or config values.
- The data modules subclassed `LightningModule`; they are `LightningDataModule` now.
  Worker counts come from the config. `get_labels` is a dataset method instead of a
  lambda, so it pickles on macOS.
- `test_step` and `predict_step` of the Sup-PATA model and `test_step` of the baseline
  were broken (argmax on a tuple, undefined `yhat`). They now follow `validation_step`.
- `evaluate` can skip the CIFAR-only head/mid/tail split (`dataset_type: null`).
- The constructor argument `val_dataloader` is no longer stored on the model. It
  shadowed Lightning's hook of the same name.
- The two variants that sat in comments or docstrings in the notebook are now options:
  `eval_head` (`aligner`, which was the active line, `proto`, `mix`) and `label_mask`
  (the support-label mask drawn in the thesis figure).
- Not ported: the `VICreg_Dataset` and `MotorVICreg_Dataset` classes (broken as written
  and unused, because the two views come from the transform), the unused `weights_init`
  and `CLIPProcessor` import of the training cell, the duplicate `calculate_errors` and
  `IMBALANCECIFAR10.cal`, and scratch cells (pip installs, quick prints, `rm` of the
  Kaggle checkpoint folder, gradient-hook experiments).
- **PATA was reconstructed.** The notebook has only an unfinished `CrossAttention` cell
  that cannot run. `models/pata.py` completes it from the thesis algorithm. It is not the
  code that produced the PATA rows above.

Properties of the notebook code that are kept as they were, because changing them would
change the method:

- In Sup-PATA's `forward`, the Perceiver output is copied into `latent_sp_features.data`.
  The prototype loss therefore updates the stored latents but never reaches the Perceiver
  weights. A test (`test_perceiver_gets_no_gradient_from_proto_loss`) documents this. No
  other loss touches the Perceiver either, so it stays at its random initialisation.
- The live `make_mask` returns an all-ones mask. The support-label masking described in
  the thesis is the `label_mask: true` option.
- The aligner is trained with plain cross-entropy. The inverse-frequency weights are
  computed but not passed in, although the thesis describes a weighted CE.
- Adaptive gradient clipping is defined but `on_after_backward` does nothing. The
  `cum_alpha` schedule only matters with `label_mask: true`.
- The hard-coded optimizer is SGD (lr 0.1, warm-up), and it ignores `model.lr`. The
  thesis table says Adam with lr 1e-4. The CIFAR configs keep SGD and the Motorbike
  configs use Adam.
- G-Mean is `sqrt(prod(per-class recall))`. The thesis defines it differently, but its
  G-Mean column looks like it came from this formula.

## Citation

```bibtex
@thesis{chung2024imbalanced,
  author = {Hoàng Anh Chung},
  title  = {Handling imbalancing problem in real-world image dataset},
  type   = {Bachelor's thesis},
  school = {Hanoi University of Science and Technology},
  year   = {2024},
  note   = {Supervisor: Dr. Dang Tuan Linh. Code: PATA and Sup-PATA}
}
```

## Acknowledgements

- Dr. Dang Tuan Linh for supervising the thesis, and the BKAI lab at HUST.
- NAVER Corporation for the NAVER image data (joint project with HUST), and the BKAI
  team that collected the Motorbike dataset.
- Code this project builds on: easyfsl's `TaskSampler`, Yerlan Idelbayev's CIFAR ResNet,
  LDAM-DRW's `NormedLinear` and long-tailed CIFAR, lucidrains' Flamingo perceiver
  resampler, and VICReg (Bardes et al., 2022).

## License

MIT, see [LICENSE](LICENSE).

Third-party code included here, under its own license:

| Code | Source | License |
| --- | --- | --- |
| `TaskSampler` (`data/sampler.py`) | easyfsl, Copyright (c) 2021 Sicara | MIT |
| CIFAR ResNet (`models/resnet_cifar.py`) | pytorch_resnet_cifar10, Copyright (c) 2018 Yerlan Idelbayev | BSD-2-Clause |
| `NormedLinear`, long-tailed CIFAR (`models/resnet_cifar.py`, `data/cifar.py`) | LDAM-DRW, Copyright (c) 2019 Kaidi Cao | MIT |
| Perceiver resampler (`models/attention.py`) | flamingo-pytorch, Copyright (c) 2022 Phil Wang | MIT |
 The figures in `docs/figures` come from the thesis. The
datasets are not covered by this license.
