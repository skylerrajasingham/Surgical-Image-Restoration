# All-in-One Endoscopic Image Restoration under Misaligned Supervision

Course project code. It builds on the official code of
"[**Benchmarking Endoscopic Surgical Image Restoration and Beyond**](https://arxiv.org/abs/2505.19161)"
(Pei et al., CVPR 2026, [upstream repo](https://github.com/PJLallen/Surgical-Image-Restoration)) and its
**SurgClean** dataset. The upstream code is a fork of [BasicSR](https://github.com/XPixelGroup/BasicSR) v1.4.2.

The SurgClean paper trains one network per degradation. In this project, **one** network (ConvIR) restores all three
degradations: smoke, fog and splashes. We also show that the benchmark's training loss and evaluation protocol can be
gamed when labels are not pixel-aligned, and we fix both. The report is in [`report/main.pdf`](report/main.pdf).

![SIR](assets/Teaser.png)

## Contents

- [What this project adds](#what-this-project-adds)
- [Headline results](#headline-results)
- [Installation](#installation)
- [Data](#data)
- [Quick start: evaluate the released models](#quick-start-evaluate-the-released-models)
- [Reproducing the report](#reproducing-the-report)
- [Where every number in the report comes from](#where-every-number-in-the-report-comes-from)
- [Repository structure](#repository-structure)
- [Key config options](#key-config-options)
- [SurgClean dataset and the original benchmark](#surgclean-dataset-and-the-original-benchmark)
- [Citation](#citation)

## What this project adds

SurgClean labels are *adjacent clean frames*, so input and ground truth (GT) are not pixel-aligned. The upstream
`SRModel` warps the GT onto the network output with PWC-Net and computes a masked L1 loss and the masked metrics.

1. **All-in-one data:** `scripts/data_preparation/make_surgclean_allinone.py` builds a combined
   train/val/test split from the official SurgClean split.
   - `align_mismatched_pairs.py` recovers the 706 pairs whose GT and input sizes differ. It crops both images to
     the same content and never resizes them.
2. **The authors' loss can be gamed:** the flow is estimated from the output with gradients on, so the net can lower
   the loss by making its output easier to warp.
   - The **v2 loss** fixes the target: it warps the GT onto the *input* (`train.align_mode: input`), normalises by
     the valid-pixel count (`train.mask_norm`) and adds a small VGG perceptual term.
   - Code: `basicsr/models/sr_model.py`.
3. **The evaluation can be gamed:** broken outputs with near-empty alignment masks used to score 35–57 dB.
   - Images whose mask falls below `val.min_mask_frac` now get the input's score (`align_fail` penalty).
   - The fixed-target protocol (`scripts/analysis/aligned_eval.py`) scores every method against the same target.
4. **Task imbalance:** `TaskBalancedSampler` (`basicsr/data/data_sampler.py`, p_task ∝ n_task^α) handles it during
   training, and checkpoints are selected on the *macro* (per-task-mean) val PSNR
   (`scripts/analysis/select_checkpoint.py`).
5. **BatchNorm/EMA fix:** BasicSR's EMA averages parameters but not BN buffers. The released checkpoints use EMA
   params with the raw BN buffers (`scripts/analysis/bn_diagnostics.py derive`).
6. **Analyses:**
   - capacity vs. loss (ConvIR is loss-limited, not capacity-limited);
   - severity breakdown;
   - downstream monocular depth (Depth Anything 3);
   - training stability.

## Headline results

Filtered SurgClean test set (489 images), authors' protocol with the align-fail penalty, clean subset. *Macro* is
the unweighted mean over Defog, Desmoke and Desplash. The full table is report Tab. 1, and the source is
`report/results/analysis_convir/v2_imbalance.md`.

| Model | Defog | Desmoke | Desplash | Macro PSNR ↑ | Macro SSIM ↑ | Macro LPIPS ↓ |
|---|---|---|---|---|---|---|
| Input (no restoration) | 18.29 | 17.70 | 20.94 | 18.98 | 0.645 | 0.352 |
| ConvIR, authors' loss, 70k | 19.73 | 19.24 | 21.00 | 19.99 | **0.681** | 0.367 |
| **ConvIR, v2 loss, 70k (ours)** | **20.02** | **19.65** | **21.15** | **20.27** | 0.679 | **0.341** |

The v2 model gains +0.33 dB macro [95% CI 0.22, 0.43] over the authors' loss. It is the only model whose LPIPS beats
the input. The fixed-target protocol gives the same gain (+0.32 dB).

## Installation

Tested on Linux with Python 3.10, PyTorch 2.14 (CUDA 13) and NVIDIA RTX A4500/A6000/4090 GPUs.
**A CUDA GPU is required for training and testing**: the PWC-Net cost volume (`basicsr/archs/correlation.py`) is a
cupy CUDA kernel. The analysis scripts and the report figures run on CPU.

```bash
git clone <this repo> && cd <repo>
python3.10 -m venv .venv && source .venv/bin/activate      # or conda / uv

# 1. PyTorch: pick the build that matches your CUDA driver (https://pytorch.org)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 2. BasicSR deps + this project's extras (edit the cupy line in requirements-project.txt to match your CUDA)
pip install -r requirements.txt -r requirements-project.txt
pip install -e .            # registers the basicsr package (CUDA extensions are not needed)

# 3. Pretrained weights: PWC-Net, VGG19 and our released checkpoints -> experiments/pretrained_models/
bash scripts/download_weights.sh

# 4. Keep model caches inside the repo (or anywhere with space). LPIPS downloads AlexNet weights here.
export TORCH_HOME=$PWD/.cache/torch HF_HOME=$PWD/.cache/huggingface PYTHONPATH=$PWD

# 5. GPU sanity check: torch/torchvision CUDA ops, the cupy correlation kernel, PWC-Net on a real pair
python scripts/check_pwcnet_gpu.py
```

Notes:
- **Our checkpoints** are hosted at **[Google Drive (zip, 358 MB)](https://drive.google.com/file/d/1l-ns9ysJ8DKYr1b9PJZgy_y6LADmLqWA/view?usp=sharing)**.
  `download_weights.sh` reads the URL from `CKPT_URL`. You can also unzip the archive into
  `experiments/pretrained_models/surgclean_allinone/` yourself. The script checks SHA-256 sums either way.
- **Optional: downstream depth (`scripts/depth/`):** install Depth Anything 3 as described at the bottom of
  `requirements-project.txt`. Its weights (`depth-anything/DA3MONO-LARGE`) download to `$HF_HOME` on first use.
- `basicsr/archs/__init__.py` imports every `*_arch.py`, and these imports are guarded. Benchmark archs whose optional
  dependencies are missing (e.g. `mamba_ssm`, `natten`, `timm`) are skipped with a warning. They only fail if a
  config requests them. This project only needs `ConvIR` and `Identity`.
- **Slurm:** `scripts/slurm/*.sbatch` wrap every GPU step. Submit them from the repo root. They use the venv in
  `.venv/` and write logs to `logs/`. Their `#SBATCH` partition/constraint lines are for our cluster, so adapt them.

## Data

1. Request SurgClean through the [Google Form](https://docs.google.com/forms/d/e/1FAIpQLSfexg3fqqGzi2pGl7wxQXRVe1AWSksvMyExN-ELQBi8tg_qDw/viewform?usp=dialog)
   (CC BY-NC-ND 4.0, so we cannot redistribute it). Extract it to `datasets/SurgClean/`, which should then contain
   `{Defog,Desmoke,Desplash}/{train,test}/{gt,input}`, `levels/` and `SiteB_split/` (see
   [below](#surgclean-dataset-and-the-original-benchmark)). `datasets/` may be a symlink to a larger disk.
2. Build the all-in-one splits. The images are symlinked, not copied. The first command is CPU-only, and the
   remaining steps need a GPU only where noted:

```bash
# filtered split used in the report: 1725 train / 193 val / 489 test (size-mismatched pairs excluded)
python scripts/data_preparation/make_surgclean_allinone.py --src datasets/SurgClean --out datasets/SurgClean_AllInOne

# train-subset folders for the fit curves and the 16-pair memorisation test
python scripts/data_preparation/make_train_eval_subset.py
python scripts/data_preparation/make_train_eval_subset.py --per_task 6 6 4 --out overfit16

# (optional) recover the size-mismatched pairs -> full split 2235 / 252 / 625 (= the official test set)
python scripts/data_preparation/align_mismatched_pairs.py crop
python basicsr/test.py -opt options/test/allinone/qc_identity_aligned.yml            # GPU: PWC-Net QC mask
python scripts/data_preparation/align_mismatched_pairs.py reject --min-mask 0.5
python scripts/data_preparation/make_surgclean_allinone.py --mismatch-mode align --out datasets/SurgClean_AllInOne_full
```

The result is `datasets/SurgClean_AllInOne/{train,val,test}/{gt,input}` (task-prefixed filenames such as
`desmoke_xxx.jpg`), plus per-task `val/<Task>/` and `test/<Task>/` folders and `splits/*.txt`.

## Quick start: evaluate the released models

After `download_weights.sh` and the data step, run these on a GPU. Each writes `results/<name>/` with the log, a
per-image `metrics_<set>.csv` and the restored images, for the combined test set and for each task.

```bash
python basicsr/test.py -opt options/test/allinone/test_identity_allinone.yml   # input baseline
python basicsr/test.py -opt options/test/allinone/test_convir_allinone.yml     # ConvIR, authors' loss, 70k
python basicsr/test.py -opt options/test/allinone/test_convir_v2_allinone.yml  # ConvIR, v2 loss, 70k (final)

# any other released checkpoint, e.g. the task-balanced v2 runs (Tab. 4) or the broken 140k model (Tab. 2):
python basicsr/test.py -opt options/test/allinone/test_convir_v2_allinone.yml --force_yml name=test_allinone_v2a000_40000 \
    path:pretrain_network_g=experiments/pretrained_models/surgclean_allinone/convir_v2_a000_40k.pth

# summary table (CPU): per task, pooled and macro, clean subset, with paired gains vs the first run
python scripts/analysis/compare_runs.py Input=test_allinone_identity \
    "ConvIR 70k"=test_allinone_convir_selected_70000 "v2 70k"=test_allinone_v2a100_70000
```

On Slurm: `sbatch scripts/slurm/test_allinone.sbatch test_convir_v2_allinone [--force_yml ...]`.
PWC-Net/cupy is not bit-deterministic. Per-image PSNR differs between runs by ~0.001 dB (median), so means can
differ from the report in the last digit.

## Reproducing the report

Every step below wrote the files in [`report/results/`](report/results/), so you can check each number there
without re-running anything. The GPU steps are listed with their Slurm wrapper. Without Slurm, run the `python`
command inside the wrapper directly. Rough cost: ConvIR training takes ~0.22 s/iter on an A6000 (100k iters ≈ 7 h),
and full-size validation needs a GPU with at least 24 GB.

### 1. Train (GPU)

| Run | Config | Report |
|---|---|---|
| ConvIR, authors' loss, 200k | `options/train/allinone/train_convir_allinone.yml` | Tab. 1/2, Fig. 3–5, 7 |
| ConvIR, v2 loss, α = 1 / 0.5 / 0, 100k | `train_convir_v2_allinone.yml`, `train_convir_v2_bal05_allinone.yml`, `train_convir_v2_bal00_allinone.yml` | Tab. 1/2/4, Fig. 8 |
| Capacity / loss diagnostics, 40k (S, B, Lwide, detach/input/norm ablations, perceptual, 16-pair overfit) | `train_convir_diag_*_allinone.yml` (generated by `scripts/analysis/make_diag_configs.py`) | Fig. 4, Sec. 4.3 |

```bash
python basicsr/train.py -opt options/train/allinone/train_convir_v2_allinone.yml --auto_resume
sbatch scripts/slurm/train_allinone.sbatch convir_v2        # same thing on Slurm (arg = config stem)
```

Outputs go to `experiments/<name>/` (checkpoints every 10k, a training log, `tb_logger/`). An experiment name that
contains `debug` turns off the loggers, e.g. for a quick smoke run:
`--force_yml name=debug_x train:total_iter=200`.

### 2. Derive checkpoints, sweep validation, select (GPU, then CPU)

```bash
# EMA params + raw BN buffers for every saved iteration -> experiments/<exp>/derived/ema_rawbn_<it>.pth  (CPU)
python scripts/analysis/bn_diagnostics.py --exp allinone_convir_v2 derive --iters 10000 20000 ... 100000
# score them on the 193-image val set -> results/val_sweep_v2a100_<it>/                                  (GPU)
python basicsr/test.py -opt options/test/allinone/val_identity_allinone.yml
sbatch scripts/slurm/val_sweep.sbatch allinone_convir_v2 val_sweep_v2a100
# macro rule: highest per-task-mean clean PSNR among checkpoints with 0 broken outputs                   (CPU)
python scripts/analysis/select_checkpoint.py --prefix val_sweep_v2a100 --name ckpt_selection_v2a100
```

The baseline uses `--prefix val_sweep_convir --name ckpt_selection_macro` (selected: 70k). For v2, α = 1/0.5/0
select 70k/60k/40k.

### 3. Test with both protocols (GPU)

```bash
sbatch scripts/slurm/test_allinone.sbatch test_identity_allinone
sbatch scripts/slurm/test_allinone.sbatch test_convir_v2_allinone      # authors' protocol + align-fail penalty
sbatch scripts/slurm/aligned_eval.sbatch scripts/slurm/specs/aligned_eval_v2_test.spec   # fixed-target protocol
```

`scripts/slurm/specs/*.spec` hold the exact `aligned_eval.py` arguments for every run in the report (one line per
checkpoint). This covers the capacity/loss study (`aligned_eval_{cap,diag,ablate,percep,ovf,lwide*}.spec`), the
baseline and the v2 test.

### 4. Downstream depth (GPU, optional)

```bash
sbatch scripts/slurm/depth_eval.sbatch --run test_allinone_v2a100_70000   # Depth Anything 3 on input / restored / GT
python scripts/depth/summarize_depth.py --run test_allinone_v2a100_70000 --label "v2 70k"
```

### 5. Analyses and figures (CPU)

```bash
python scripts/analysis/analyze_test_results.py     # protocol / gaming summary (Tab. 2, Fig. 3)
python scripts/analysis/capacity_vs_loss.py         # capacity vs loss (Fig. 4)
python scripts/analysis/plot_fit_curves.py          # train vs val fit (needs scripts/slurm/fit_sweep.sbatch)
python scripts/analysis/fine_grained.py Identity=test_allinone_identity "ConvIR 70k"=test_allinone_convir_selected_70000 \
    --depth_run test_allinone_convir_selected_70000  # severity levels (Fig. 5)
python scripts/analysis/v2_analysis.py              # v2 + task balancing (Tab. 4)
python scripts/analysis/train_stability.py --name train_stability_v2 "alpha=1"=experiments/allinone_convir_v2/train_*.log ...
python scripts/report/make_report_figures.py        # all report figures -> report/figures/
cd report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Analysis outputs go to `results/analysis_convir/`. Each script's docstring describes its inputs, subsets and
statistics. The "clean" subset is the same everywhere: output not broken (mean |out − in| ≤ 60) and mask ≥ 0.9.

## Where every number in the report comes from

| Report item | Results (committed copy in `report/results/`) | Script |
|---|---|---|
| Fig. 1 teaser, Fig. 7 failures | `results/test_allinone_*/` (images + `metrics_test_all.csv`) | `basicsr/test.py`, `make_report_figures.py` |
| Fig. 2 loss diagram | drawn in TikZ (`report/sec/3_method.tex`); implemented in `basicsr/models/sr_model.py` (`align_mode`, `mask_norm`) | – |
| Sec. 3 data statistics | `datasets/SurgClean_AllInOne{,_full}/splits/` | `make_surgclean_allinone.py`, `align_mismatched_pairs.py` |
| Tab. 1 main results | `analysis_convir/selected_test.md`, `v2_imbalance.md`, `test_allinone_*/` | `compare_runs.py`, `v2_analysis.py` |
| Tab. 2, Fig. 3 protocol / gaming | `test_allinone_convir_140k_penalised/`, `analysis_convir/summary.md` | `analyze_test_results.py`, `make_report_figures.py` |
| Fig. 4, Sec. 4.3 capacity vs. loss | `aligned_eval/val_*.csv` → `analysis_convir/capacity_vs_loss.md` | `aligned_eval.py`, `capacity_vs_loss.py` |
| Fit / memorisation / alignment floor | `analysis_convir/{fit_curves,capacity_vs_loss}.md`, `aligned_eval/{train,ovf}_*.csv` | `plot_fit_curves.py`, `aligned_eval.py --floor` |
| Checkpoint selection | `analysis_convir/ckpt_selection_{macro,v2a100,v2a050,v2a000}.md` | `select_checkpoint.py` |
| Fig. 5 severity | `analysis_convir/fine_grained.{csv,md}` | `fine_grained.py` |
| Tab. 3, Fig. 6 depth (+ v2 depth) | `depth_da3/summary_convir70k.md`, `summary_v2a100.md`, `metrics_*.csv` | `scripts/depth/` |
| Tab. 4 v2 / task balancing | `analysis_convir/v2_imbalance.md`, `aligned_eval/test_*.csv` | `v2_analysis.py` |
| Fig. 8 stability | `train_logs/*.log`, `analysis_convir/train_stability_v2.md` | `train_stability.py`, `make_report_figures.py` |

## Repository structure

Files marked ★ are new or changed in this project. Everything else is upstream (BasicSR + the SurgClean benchmark
code) and was kept unchanged, so the original single-task benchmark still runs.

```
basicsr/
  train.py, test.py           entry points (-opt <yml>); ★ train.py builds TaskBalancedSampler when task_sampling is set
  models/sr_model.py          ★ PWC-Net-aligned masked loss: align_mode, mask_norm, perceptual on the aligned target,
                                align-fail penalty and per-image CSVs at test time, reflect padding, training diagnostics
  data/data_sampler.py        ★ TaskBalancedSampler (p_task ∝ n_task^α)
  archs/
    convir_arch.py            ★ ConvIR (base_channel arg added); the network used throughout
    identity_arch.py          ★ "do nothing" network: scores the degraded input
    pwcnet.py, correlation.py PWC-Net aligner (sniklaus/pytorch-pwc) + cupy cost volume (★ weights load on CPU first)
    __init__.py               ★ arch imports guarded (archs with missing optional deps are skipped)
    *_arch.py                 the authors' 15 benchmark architectures (Restormer, MambaIR, ...)
  metrics/                    ★ calculate_l1 (val loss), LPIPS net built once instead of per image; PSNR/SSIM/NIQE/PIQE upstream
options/
  train/allinone/, test/allinone/   ★ every config used in the report (see "Reproducing the report")
  train/<model>/, test/<model>/     upstream single-task configs (they hardcode the authors' data paths)
scripts/
  data_preparation/           ★ make_surgclean_allinone.py, align_mismatched_pairs.py, make_train_eval_subset.py
  analysis/                   ★ evaluation protocols, checkpoint selection, statistics, diagnostics (one file per study)
  depth/                      ★ Depth Anything 3 downstream evaluation
  report/                     ★ make_report_figures.py
  slurm/                      ★ sbatch wrappers for every GPU step + specs/ (aligned_eval arguments)
  check_pwcnet_gpu.py         ★ environment / PWC-Net GPU check
  download_weights.sh         ★ PWC-Net, VGG19 and our checkpoints
report/                       ★ LaTeX source, figures, main.pdf, results/ (committed result summaries)
requirements.txt              upstream BasicSR deps;  ★ requirements-project.txt: this project's extras
datasets/ experiments/ results/ tb_logger/   created at run time (gitignored; may be symlinks to a larger disk)
```

`options/train/allinone/train_restormer_allinone.yml` and `train_convir_v2_full_allinone.yml` (full 625-image split)
are set up but are not part of the report.

## Key config options

| YAML key | Values | Meaning |
|---|---|---|
| `train.align_mode` | `output` (default, authors'), `output_detach`, `input` | Where the GT is warped to: the output with gradient (gameable), the output without gradient, or the input (fixed target, v2) |
| `train.mask_norm` | `false` (default) / `true` | Divide the masked L1 by the valid-pixel count instead of counting masked-out pixels as zero error |
| `train.perceptual_opt` | VGG19 `PerceptualLoss`, v2 weight 0.01 | Computed against the same aligned, masked target. Needs `pixel_opt` |
| `datasets.train.task_sampling.alpha` | 1 = natural mix, 0 = equal per task | Enables `TaskBalancedSampler`. The task comes from the filename prefix |
| `val.min_mask_frac` | default 0.5 | Below this alignment-mask coverage, an image counts as `align_fail` and gets the input's score |
| `val.pad_multiple` | e.g. 8 | Reflect-pad test inputs to a multiple of N (Restormer). ConvIR pads itself |
| `path.pretrain_network_align` | default `experiments/pretrained_models/pwcnet/network-default.pytorch` | PWC-Net weights |

With the defaults, the loss is bit-for-bit the authors' loss (checked by `scripts/analysis/smoke_align_modes.py`).

## SurgClean dataset and the original benchmark

![SurgClean](assets/Dataset.png)

| | Link | Description |
| :--- | :--: | ---- |
| SurgClean | [request form](https://docs.google.com/forms/d/e/1FAIpQLSfexg3fqqGzi2pGl7wxQXRVe1AWSksvMyExN-ELQBi8tg_qDw/viewform?usp=dialog) | Multi-type image restoration: desmoking, defogging and desplashing. 3,113 endoscopic images from two medical sites, with varying degradation types and adjacent clean frames as unaligned paired labels. |

**License:** the SurgClean dataset is released under CC BY-NC-ND 4.0. Commercial use, redistribution and public
release of modified or derivative versions of the dataset are prohibited without prior written permission.

Layout of the released archive (pairs train/test: Defog 679/170, Desmoke 1700/427, Desplash 109/28):

```
SurgClean/
├── Defog/{train,test}/{gt,input}/
├── Desmoke/{train,test}/{gt,input}/
├── Desplash/{train,test}/{gt,input}/
├── levels/                                   fine-grained test split (same files, regrouped)
│   ├── Defog/test/{gt,input}/Level-{1..4}/
│   ├── Desmoke/test/{gt,input}/Level-{1..4}/
│   └── Desplash/test/{gt,input}/{bile,blood,fat,tissue fluid}/
└── SiteB_split/siteB_{task}_{train,test}.txt  images from medical site B
```

**Original single-task benchmark.** The authors' configs for 12 architectures × 3 tasks are in
`options/{train,test}/<model>/`. Edit their `dataroot_*` and `pretrain_network_g` paths, then run
`python basicsr/train.py -opt <yml>` / `python basicsr/test.py -opt <yml>`. The authors' results are below.
Their pretrained weights are on OneDrive.

![Result](assets/main_results.png)

<details>
<summary>Authors' pretrained single-task models (OneDrive)</summary>

| Desmoking      | Link | Defogging      | Link | Desplashing    | Link |
|----------------|------|----------------|------|----------------|------|
| Restormer      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDf-Zhd7YJUTKhlIAarYU5TAcMQYNwoGStEwKrPy7oX2Ls?e=EZ5l8t) | Restormer      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQARCPw3X2AIQ5xdg6XDEffQAbusw9dPxuDA16tCbdw8P0o?e=DqV5v9) | Restormer      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQAP01MMf_U9QLVzKIlE6NHJAahEGtq5tcxGljvIsV5YuUQ?e=QveCu1) |
| FocalNet       | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDbi9w0TefBQ5JS16j60ByoAVEeFXeH4qYUYd8Km8b2Zfo?e=3qVybc) | FocalNet       | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDJyA6iIOOGRqSmdKGJQ_BCAbRpvQnMyo0bO5px8QOEhLo?e=a2MIqy) | FocalNet       | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDox9W4WAVaQ46DH6pa5NZkAXh8L1buJQpD7LT5A8p1mdA?e=uluCt6) |
| ConvIR         | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQBSWmmG6zVgQaYRAbi-A6-aAXhc_G_Xr8t1YQ6qhL6KMxA?e=tnZDpr) | ConvIR         | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDXduiM4cc1SZydK60c1tuaAc_r1Z2_kdZEI_ciU5qOadI?e=AiajAg) | ConvIR         | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQCUdj5Dh0DIQZKJt3ZcAPeSAXW7MH7nxLLoDoY2jyX55rM?e=9D8JLd) |
| Fourmer        | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQCF9HYmMYBlRIKuDDrFohvZAcpTKUmacvnzrZ5pLTUzTX4?e=CWAa4y) | Fourmer        | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQCUuRpUKZaKR7nWMR7JgFFwAX17BdRZb_394ioaqXW2U2o?e=RB90Ax) | Fourmer        | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQAFvfRHGpo7RaFe5L6F4tkvAYX5ZEPrgp59wn0rjZb5FVI?e=VxeUE2) |
| MambaIR        | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQBv_wGRrQUgTrd5GgHSdMssAXmGtWOR0eyaGn6JvmAYIbE?e=admvIJ) | MambaIR        | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQBV3wONCW6uSJHTM_dKlPU8ASA-AiK2bp1-_JCWBF8WMcc?e=WC5nLG) | MambaIR        | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQA1-c_kq5SXSYKII6zy4rPGAd3ArUulKeXOeTWRd5VvioU?e=QJbpNq) |
| Histoformer    | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQBllFeJrqcpTJcvsYuLINSnAYJNl3W0MxrOW9kvZ2umdL4?e=9ipyg9) | Histoformer    | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDp9p4VcMUzRI2RgoqipgmvAX-uaZGg-ZagyaHY6RhsbnM?e=PqB1Yp) | Histoformer    | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQAva9YevMllQr7qoWbxhpFIAeYyJ8kEMbe6Q6NpIX4c3rQ?e=oHo295) |
| RAMiT          | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQA0pWcEn69PRJQ01rBNXEz-Aes7_Xruwtghb0mtYWFwYME?e=Nvhbi5) | RAMiT          | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQAx1QDsnAi_Qa7i8-HYILNYAeJiuuAd1FwVIhceSS46wYw?e=1wQFWi) | RAMiT          | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDDnqc4C02WT7GN9vKgjPLnAafu_nBObahjGzqxin0oZ9c?e=edpmGJ) |
| AMIR           | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQB1hQFp9O_tSpy1gmati2PcAUqcgWAkgsz_9493S6YoZqE?e=1Xg7tk) | AMIR           | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQD2Fgf5RyL_TJ_UnnjVEJ84AaYujYTDss2FaGSbrxZ1R_0?e=hcTsdl) | AMIR           | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDZglueP6a8TplISIyC7gl-AYnyMCV2eDImLNLpXx1Qkfo?e=5dK2Ta) |
| AST            | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQCY8Eu4WX8GRY3uh_EDyRcQAdpGC4EWT65iFywmKeT6RRI?e=0fqvxS) | AST            | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQBOHvHTw14NS7-CM05W3-emAWDOXEmbFDcIz4xHVgz6vbU?e=awrD3m) | AST            | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQA8nLTZXPtwRY-kMlNjOIaBAVX_NdtKxVYklAnVveRZRk0?e=ZKuwId) |
| X-Restormer    | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/EdnGkPQ3jkFHt8dBQhbfAxIBVU3rjEBqkF8QXm31FJjg6w?e=S5mW9n) | X-Restormer    | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/EYl5A7QMOEtNqMW8dCENh1cBGYmij_YxT0A89ZoMLTwmXA?e=oJn39S) | X-Restormer    | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/ERDpZMQb4otLgybV53bCTr4BFLPBYPpF4vQCqOTos2FP_w?e=l6k3F4) |
| SFHformer      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQCS5vlgM4c_RqJqlQvC7M1YASuiI8XToJ6sCRT0pD5Uvjk?e=ON5u6C) | SFHformer      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQDLJX69X9FSQaDS2so1MVbVARd3rDXY1QrkuyXYsQSoEhk?e=MyKpPT) | SFHformer      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQCPgTFKRT3VRaVpOPEbfVLbAcun2ruyltVCRMskgoUFvsQ?e=2TGmbD) |
| MambaIRv2      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQCmHrFXLyo3SIj4y5y58A4kAU1B_LNV_-_Sj2fV_JTwMpc?e=8coc5a) | MambaIRv2      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQAZuBfVa_eST6eeB6sp1lgVASy--wc9Wisvj4bs-USL73A?e=NWwH3O) | MambaIRv2      | [link](https://mycuhk-my.sharepoint.com/:u:/g/personal/1155229775_link_cuhk_edu_hk/IQAMnGKxiBoXRJemlI2TVS22ARsCCB6ZJlK4eP6xW-vSufg?e=AJoUYt) |

</details>

## Citation

This project builds on the SurgClean benchmark. Please cite the original work:

```bibtex
@inproceedings{pei2026benchmarking,
  title={Benchmarking Endoscopic Surgical Image Restoration and Beyond},
  author={Pei, Jialun and Guo, Diandian and Yang, Donghui and Li, Zhixi and Feng, Yuxin and Ma, Long and Du, Bo and Heng, Pheng-Ann},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  pages={37413--37422},
  year={2026}
}
```

Code is MIT-licensed (see `LICENSE`), following upstream. The SurgClean data is CC BY-NC-ND 4.0.
