# HDTViT — Complete 23-result VS Code project

This project accompanies the 13-page IEEE TETCI HDTViT research draft. It distinguishes **existing synthetic diagnostic results** from **future agricultural benchmark results**. All original prediction arrays, tabulated scores, figure PDFs and the exact generated dataset are preserved. There are 13 figures (one input illustration + 12 analysis figures), not 13 independently collected experiments. The local CNN baseline outperformed the proposed fusion model on mean macro-F1 in the archived synthetic task. The synthetic evidence does not establish agricultural accuracy.

## Quick start: all 23 results in one workflow

**Current package:** R01–R13 are genuine previously executed **synthetic** figures, supplied in PDF/PNG/SVG. R14–R23 are specified real **PlantVillage RGB** benchmark analyses; their complete training and reporting code is included. Their values and final graphics are NOT supplied before actual execution. Do not substitute synthetic or fabricated results for real plant disease benchmark evidence.

Extract the archive, open the project folder in VS Code, and run in a PowerShell terminal:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe run_project.py all-23
```

The final command verifies the existing original figures, downloads and audits PlantVillage if no audited manifest exists, trains eight models at three seeds, calculates the ten additional figures, and collects all **23 PDF, 23 PNG, and 23 SVG files** (69 graphics), with canonical R01–R23 names, under `figures/all_23/`. It can take considerable time and disk space; use a CUDA-enabled PyTorch installation and sufficient GPU memory. See https://pytorch.org/get-started/locally/ for suitable PyTorch installation instructions. CPU execution is supported but potentially very slow.

### Run in stages (recommended for a long experiment)

```powershell
.\.venv\Scripts\python.exe run_project.py status
.\.venv\Scripts\python.exe run_project.py prepare-actual
.\.venv\Scripts\python.exe run_project.py train-actual
.\.venv\Scripts\python.exe run_project.py report-actual
```

The trainer reports every epoch and writes metrics after each completed run. With the exact same configuration, rerunning `train-actual` resumes completed model/seed runs; interrupted individual runs restart. It refuses to mix a different manifest, hardware/device, Python/PyTorch environment, model code, or training hyperparameters in the same result directory. To run with a different configuration, use another `--runs` directory (and pass the same directory to `report-actual`). Latency is measured on the selected device excluding input I/O. Do not compare timings measured on different hardware. Use validation-only tuning for any changes; keep the test set locked.

A strict reporting gate requires all 24 training runs, identical test samples and their true leaf groups, valid probability vectors, and the exact manifest fingerprint. No placeholder real benchmark figures are created. If the publisher metadata audit stops, review `data/unresolved_leaf_ids.csv` and resolve verifiably or explicitly exclude unresolvable IDs with `prepare-actual --exclude-unresolved`; disclose exclusions. Avoid claiming a full PlantVillage benchmark if a subset was used. Do not invent leaf IDs, split near-duplicates or bypass audits.

### Default experimental settings

- Dataset: PlantVillage RGB, author-hosted official train/test lists with validation separated from training leaf groups; record actual image and class counts after audit.
- Models: ResNet-50, EfficientNetV2-S, ViT-B/16, Swin-T, Local CNN, Global ViT, Fixed fusion, HDTViT adaptive fusion.
- Three seeds: 11, 22, 33; 24 model training runs; all trained from scratch.
- Resolution: 128×128; batch: 32; epochs: 30; AdamW learning rate 0.0003; validation macro-F1 model selection.
- Reported metrics: mean ± sample standard deviation across three seeds; micro ROC/PR and reliability curves use predeclared seed 11; uncertainty from paired physical-leaf bootstrap across the same three trained seeds, conditional on those trained models, with Bonferroni-adjusted intervals across seven comparisons. Superiority is an empirical question, not guaranteed. Fair comparison also requires comparable tuning effort for each baseline.
- To customize batch/device: e.g. `run_project.py all-23 --batch 16 --device cuda --runs runs/plantvillage_batch16`. Use a distinct report folder with `--report` if retaining multiple experimental reports.

## 1. Windows / VS Code installation

1. Extract the ZIP; open the `HDTViT_VSCode` folder using **File → Open Folder**.
2. Install Python 3.12 (or 3.11), VS Code and its Microsoft Python extension, and Git for Windows (for PlantDoc download only).
3. Open **Terminal → New Terminal** (PowerShell) and enter:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If you installed Python 3.11, substitute `py -3.11`. Use Ctrl+Shift+P → Python: Select Interpreter → choose the project's .venv. No activation or PowerShell execution-policy change is necessary. On macOS/Linux use `python3 -m venv .venv` and replace `.\.venv\Scripts\python.exe` with `.venv/bin/python`.

VS Code: Ctrl+Shift+P → **Tasks: Run Task** → choose an HDTViT task. Use the terminal commands below if a task cannot find the selected interpreter.

## 2. Export the exact figures (no model training)

```powershell
.\.venv\Scripts\python.exe run_project.py verify
.\.venv\Scripts\python.exe run_project.py export
```

Outputs: `figures/original/R01.pdf` through `R13.pdf`, matching 600-dpi PNGs and SVGs. PDFs are byte-for-byte copies of the manuscript graphics. SVGs convert text to paths to preserve visual appearance; PNGs are high-resolution renderings. The included `figures/original/` folder already contains these exported files. `figure_index.csv` records labels and dimensions.

To regenerate the charts entirely from the archived predictions and CSV observations, run:

```powershell
.\.venv\Scripts\python.exe run_project.py replot
```

Outputs: `figures/replotted/`. This is a real Matplotlib replot of original held-out predictions, features, run-level scores and calibration statistics. It does not require PyTorch, and makes no new accuracy claim. Matplotlib/font version differences may change spacing and tick formatting. To change chart aesthetics, edit `replot_figures.py`.

## 3. Full training and numerical reproduction

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe run_project.py reproduce
```

The launcher loads the exact `data/synthetic_dataset.npz` after checking its SHA-256 and array integrity. It runs local CNN, global ViT, fixed fusion, and adaptive HDTViT, each with seeds 11, 22, 33 and 5 epochs, with original learning rates, batch sizes, and CPU settings. `runs/synthetic/<timestamp>/` receives the 13 PDF/PNG/SVG figures, predictions, CSV metrics and LaTeX numbers. The original result folder is never overwritten.

Exact archived runtime environment: Python 3.13.5, torch 2.10.0+cpu, CPU with 3 threads. For nearest replication use the original versions where available from official PyTorch installers: https://pytorch.org/get-started/locally/. Results can vary by library versions, machine, and numerical implementation; measured latency always depends on the host. The 5-epoch test was executed in the original project; in this repackaging the no-training export and replot workflows were verified, not the model retraining. PyTorch installation and training require more resources than plotting.

## 4. Dataset actually used

`data/synthetic_dataset.npz` is included — no separate download is necessary. Independent direct Library download: https://chatgpt.com/api/library/files/libfile_7274324ce4248191b2266a73d223dc6a/download

| Split | Count | Image tensor | Labels |
|---|---:|---|---|
| Train | 256 | train_x | train_y |
| Validation | 80 | val_x | val_y |
| Original test | 120 | test_x | test_y |
| Shifted test | 120 | shift_x | shift_y |

RGB 64×64 float32 arrays in [N,C,H,W] format; labels int64 0–3 (horizontal/vertical shape, small/large spot). SHA-256: 5c62ff594f38801779c6f467501add1bcd0e87e0ef78fadc7040d99d468d2516. These are generated shapes, not crop photographs. Original procedural generator is in diagnostic_experiments.py.

## 5. Download real agriculture benchmarks (new experiments, not yet run)

The following links are the official author repositories (download access, licenses and schemas should be checked before reuse).

- PlantVillage authors: https://github.com/spMohanty/PlantVillage-Dataset
- PlantVillage author-hosted release: https://huggingface.co/datasets/mohanty/PlantVillage
- PlantVillage archive: https://huggingface.co/datasets/mohanty/PlantVillage/resolve/main/data.zip (large; contains multiple image variants)
- Cropped PlantDoc: https://github.com/pratikkayal/PlantDoc-Dataset
- Detection variant: https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset
- India district-level crop statistics: https://data.gov.in/catalog/district-wise-season-wise-crop-production-statistics-0
- DES district crop reporting: https://data.desagri.gov.in/website/crops-report-district-level-web

```powershell
.\.venv\Scripts\python.exe run_project.py download plantvillage
.\.venv\Scripts\python.exe run_project.py download plantdoc
.\.venv\Scripts\python.exe run_project.py download plantdoc-detection
```

Only download the datasets you plan to use. PlantVillage acquisition uses the publisher's Hugging Face archive, leaf grouping and official color train/test path lists at one recorded commit; extracts the RGB subset. Allow several GB of disk space for the cached complete archive and extracted color images. PlantDoc uses Git clones at recorded commits. Downloads need Internet access. The network-dependent downloads were not run in this repackaging.

### PlantVillage: real classification scores and plots

The unified launcher described at the top prepares the author leaf-group catalog, audits the manifest, trains all eight architectures on identical partitions and exports the additional ten figures. For manual reporting, use:

```powershell
.\.venv\Scripts\python.exe compare_10.py --runs runs/plantvillage_comparison --out figures/plantvillage_comparison --bootstrap 4000
```

Prefer `run_project.py report-actual` to create the provenance marker and collect all 23 canonical figures. The former script by itself is a numerical report generator and does not establish the dataset identity.

### PlantDoc: external validation; yield and other tasks

There is no valid one-to-one mapping across all classes, nor guaranteed cropped parent IDs. Manually verify shared disease labels, parent-photo groups and independent sampling. Prepare `data/external.csv` from templates/external_template.csv (`path,label,group`), with paths relative to that CSV; use source model class names from `runs/plantvillage_comparison/class_mapping.json` and only appropriate shared labels. Then:

```powershell
.\.venv\Scripts\python.exe external_lime.py --checkpoint runs/plantvillage_comparison/adaptive_11/checkpoint.pt --source-manifest data/plantvillage_manifest.csv --target data/external.csv --out reports/plantdoc
```

Optional LIME, GAN/diffusion, detector and yield scripts and schema examples are included. Install requirements-optional.txt for Prophet and LIME. Run each script with --help for exact arguments. PlantVillage/PlantDoc do not include field-linked crop yield measurements; the joint image-to-yield model requires truly paired observations, not artificial pairings. See dataset_links.md for other research sources. The real-data analyses have not been executed; only report measured results after completion. Check data provenance, licensing, near-duplicate leakage and consistent hardware before publication.

## 6. Figure index

| File stem | Content |
|---|---|
| R01 | Synthetic example images, original and shifted |
| R02 | Accuracy and macro-F1 |
| R03 | Validation learning curves |
| R04 | Confusion matrices |
| R05 | Gaussian noise robustness |
| R06 | Synthetic domain-shift generalization |
| R07 | Reliability/calibration |
| R08 | Micro-average ROC |
| R09 | PCA embedding visualization |
| R10 | Parameter count and CPU latency |
| R11 | Adaptive fusion gate |
| R12 | Parameter/F1 trade-off |
| R13 | Class-wise recall |
| R14 | Accuracy, macro precision, recall, F1 |
| R15 | Class-wise F1 |
| R16 | Normalized confusion matrices |
| R17 | Micro ROC and AUC |
| R18 | Micro precision-recall and average precision |
| R19 | Reliability and ECE |
| R20 | Training loss and validation convergence |
| R21 | Model parameters and inference latency |
| R22 | Crop-wise classification accuracy |
| R23 | Paired leaf-group bootstrap, adjusted confidence intervals |

For Overleaf, use the exact PDF files with the existing main.tex figure references; if using new runs, change the manuscript numerical tables, text, captions and LaTeX numbers consistently. Do not overwrite the evidence for an existing manuscript with results from different datasets.

## Project directory

```text
HDTViT_23_Results/
  .vscode/                       VS Code tasks and launch config
  data/synthetic_dataset.npz      Exact dataset used in paper
  reference_results/              Frozen PDFs, observations, predictions, provenance
  figures/original/               Ready-to-use PDF, SVG, PNG exports
  run_project.py                  Simple entry point
  export_figures.py               Exact PDF conversion
  replot_figures.py               Replot from recorded observations
  diagnostic_experiments.py       Original model training experiment
  extra_diagnostics.py            Class-wise recall
  dataset_tools.py                Verify, download and catalog datasets
  train_hdtvit.py                 Agricultural model training and evaluation
  prepare_manifest.py             Independent-group and exact-duplicate audit
  compare_10.py                   New R14–R23 benchmark result generator
  benchmark_report.py             Earlier general report generator
  figures/plantvillage_comparison/ Created on actual training/report completion
  figures/all_23/                  Collected 23 figures in 3 formats after completion
  runs/plantvillage_comparison/   Created by the actual trainer
  templates/                      Input CSV schemas
  requirements*.txt               Environment dependency lists
```

## Deliver to the manuscript author after completion

Share `figures/all_23/` (contains all 69 formatted graphics, figure_index.csv and key evidence), all CSV files in `figures/plantvillage_comparison/`, the audited `data/plantvillage_manifest.csv`, `data/PlantVillage/download_provenance.json`, and `runs/plantvillage_comparison/config.json`. Retain per-run predictions/checkpoints and the original source archive. For manuscript citations, cite the actual publisher dataset release and disclose exact split/class counts. Never use temporary testing fixtures as research evidence.

## Verification scope

The existing R01–R13 graphics and synthetic archive are supplied and verified. The numerical reporting code was exercised using temporary test fixtures to verify figure generation, not to establish agricultural performance. This package was not trained on PlantVillage in the delivery environment (no PyTorch/GPU available), and no unmeasured R14–R23 charts are included. The new launcher and resume logic are syntax-checked, with the collection workflow checked separately; real-data acquisition and full training must be executed on the user's machine.
