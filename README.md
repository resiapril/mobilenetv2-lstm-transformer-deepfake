# MobileNetV2 + LSTM / Transformer for Deepfake Video Detection

Partial fine-tuning of an ImageNet-pretrained MobileNetV2 with an interchangeable temporal module (LSTM or Transformer). Models are trained on FaceForensics++ (c23) and evaluated in-dataset and cross-dataset on data prepared by [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench).

> This repository contains source code only. Datasets, trained checkpoints, and prediction files are **not** included.

---

## 1. Overview

A video is represented by short clips of 10 face frames. Each frame is encoded by MobileNetV2 (`features`, 19 modules, global average pooling). The sequence of frame vectors is processed by an LSTM or a small Transformer encoder (CLS token, learned positional embedding), and a small classification head outputs one logit, where fake is the positive class. The first `n` MobileNetV2 modules are frozen (`--n-frozen`); the remaining modules are fine-tuned.

At test time, each video is represented by 3 clips. The video logit is the mean of the clip logits, and a video is predicted as fake when the logit is ≥ 0 (probability ≥ 0.5). The decision threshold is never tuned on target datasets.

| Item | Setting |
|---|---|
| Training data | FaceForensics++ c23 (train split) |
| Model selection | Highest video-level AUC on the FF++ validation split |
| In-dataset test | FF++ test split |
| Cross-dataset test | Celeb-DF v2 and DFDCP (main); Celeb-DF v1, DFDC, and UADFV (additional) |
| Primary metric | Video-level AUC |

---

## 2. Repository Structure

| File | Description |
|---|---|
| `train_dfb.py` | Training entry point |
| `eval_dfb.py` | Evaluation entry point; writes `pred_<dataset>_<split>.csv` |
| `models.py` | MobileNetV2 backbone, LSTM and Transformer temporal modules, classification head |
| `dfb_data.py` | DeepfakeBench data loader, clip selection, and cropping |
| `augment.py` | Clip-consistent augmentation (imported by `dfb_data.py`; disabled by default) |
| `metrics_table.py` | Metric computation (AUC, accuracy, balanced accuracy, F1, and others) |
| `eval_all.py` | Evaluates all runs on all datasets and skips existing predictions |
| `rekap_eksperimen.py`, `cek_log.py` | Summaries of runs and training logs |
| `bootstrap_selisih_auc.py` | Video-level bootstrap confidence intervals for AUC differences (Transformer minus LSTM) |
| `analisis_tambahan.py` | Additional metrics from saved logits: AP, MCC, TPR@FPR, FPR/FNR, per-seed AUC drop, logit distributions |
| `profil_efisiensi.py` | Parameter count, FLOPs, and inference latency |
| `hitung_video_ffpp.py` | Counts FF++ videos per split and class from the DeepfakeBench JSON |

Keep all scripts in the same folder, because several of them import `models.py` or call `eval_dfb.py`.

---

## 3. Requirements

- Python 3.10 or newer
- An NVIDIA GPU with CUDA (the scripts use `cuda`; CPU-only training is not supported)
- PyTorch and torchvision built for your CUDA version

```bash
pip install -r requirements.txt
# Install PyTorch separately for your CUDA version: https://pytorch.org/get-started/locally/
# Example for CUDA 12.8:
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"   # must print True
```

Reference environment of the reported experiments: NVIDIA GeForce RTX 5060 (8 GB), Python 3.10.11, PyTorch 2.11.0 (CUDA 12.8), Windows. ImageNet weights are downloaded by torchvision on first use, so an internet connection is required once.

---

## 4. Data Preparation

The code does not preprocess raw videos. It uses the face-cropped frames and the JSON files produced by DeepfakeBench. Follow the DeepfakeBench instructions to download the datasets and to run its preprocessing for the datasets you need (FaceForensics++, Celeb-DF-v2, DFDCP, and optionally Celeb-DF-v1, DFDC, and UADFV). Then point the environment variables below to them. Frame paths in the JSON files are resolved against `DFB_ROOT`. Obtain every dataset from its official source and comply with its license.

Expected layout:

```
<DFB_ROOT>/
├── dataset_json/
│   ├── FaceForensics++.json   Celeb-DF-v2.json   DFDCP.json
│   └── Celeb-DF-v1.json       DFDC.json          UADFV.json      (optional)
├── FaceForensics++/ ...       (face frames)
├── Celeb-DF-v2/ ...
└── DFDCP/ ...
```

Environment variables (the defaults are Windows paths of the original setup):

| Variable | Purpose | Default |
|---|---|---|
| `DFB_ROOT` | DeepfakeBench data root | `D:\Deepfakebench` |
| `DFB_JSON_DIR` | Folder containing the JSON files | `<DFB_ROOT>/dataset_json` |
| `DFB_RUNS` | Output folder for runs (checkpoints, logs, predictions) | `D:\FFPP_Output\runs_dfb` |
| `DFB_FIGS` | Output folder for figures | `D:\FFPP_Output\figures` |
| `TORCH_HOME` | Cache for torchvision weights | `D:\FFPP_Output\torch_cache` |

Set them before running, for example:

```powershell
# Windows PowerShell
$env:DFB_ROOT = "E:\data\deepfakebench"; $env:DFB_RUNS = "E:\runs"; $env:TORCH_HOME = "E:\torch_cache"
```
```bash
# Linux / macOS
export DFB_ROOT=/data/deepfakebench DFB_RUNS=/data/runs TORCH_HOME=/data/torch_cache
```

Check that the data can be found:

```bash
python dfb_data.py
```

---

## 5. Usage

### 5.1 Training

```bash
# MobileNetV2 + LSTM, first 16 modules frozen, seed 42
python train_dfb.py --run-name lstm_n16_s42 --temporal lstm --n-frozen 16 --seed 42

# MobileNetV2 + Transformer, first 12 modules frozen, seed 1
python train_dfb.py --run-name tf_n12_s1 --temporal transformer --n-frozen 12 --seed 1
```

A run name that already contains results is rejected. Use a new `--run-name` for every run.

| Option | Default | Description |
|---|---|---|
| `--temporal` | `lstm` | `lstm` or `transformer` (`mean`, per-frame logit averaging, is experimental) |
| `--n-frozen` | `16` | Number of frozen MobileNetV2 modules (0 to 19) |
| `--seed` | `42` | Random seed |
| `--epochs` | `30` | Maximum number of epochs |
| `--batch-size` | `8` | Clips per batch (10 frames each); lower it if GPU memory is insufficient |
| `--lr-backbone`, `--lr-head` | `1e-4`, `1e-3` | Learning rates for the fine-tuned backbone modules, and for the temporal module and head |
| `--wd` | `1e-2` | AdamW weight decay |
| `--patience` | `6` | Early-stopping patience in epochs |
| `--workers` | `6` | Number of data-loader workers |
| `--aug` | `none` | `clip` enables clip-consistent augmentation |

Fixed in the code: AdamW optimizer; `BCEWithLogitsLoss`; class-balanced `WeightedRandomSampler` (about 50:50 per epoch); `ReduceLROnPlateau` on validation AUC (factor 0.5, patience 2); gradient clipping at 1.0; bfloat16 autocast for the CNN and fp32 for the temporal module and head; random crop (training) and center crop (evaluation) of 224×224 from 256×256 frames.

Each run writes to `<DFB_RUNS>/<run-name>/`: `config.json`, `history.csv`, and `best.pt` (the checkpoint with the highest validation AUC).

### 5.2 Evaluation

```bash
python eval_dfb.py --run lstm_n16_s42             # FF++, Celeb-DF v2, DFDCP (test splits)
python eval_dfb.py --run lstm_n16_s42 --extra     # Celeb-DF v1, DFDC, UADFV
python eval_all.py --dry-run                      # list pending evaluations
python eval_all.py                                # evaluate all runs on all datasets
```

Output: `pred_<dataset>_test.csv` in the run folder (columns `video`, `source`, `label`, `logit`), and metrics printed to the console. Run the evaluation once for each finished run, and do not select models based on test results.

Other options: `--ckpt` (choose a checkpoint), `--tag` (suffix for output files), `--tta` (horizontal-flip averaging, off by default), and `--limit-per-class N` (balanced subsample for large additional datasets).

### 5.3 Analysis

All analysis scripts only read saved predictions and logs. They need no GPU and no retraining.

```bash
python rekap_eksperimen.py                 # per-run and per-configuration summary tables
python cek_log.py --gabung                 # merge all history.csv files into one CSV
python bootstrap_selisih_auc.py            # bootstrap confidence intervals for AUC differences
python analisis_tambahan.py                # AP, MCC, TPR@FPR, FPR/FNR, AUC drop, logit histograms -> analisis_out/
python profil_efisiensi.py                 # parameters, FLOPs, latency -> profil_efisiensi.csv
python hitung_video_ffpp.py --json "<DFB_ROOT>/dataset_json/FaceForensics++.json"
```

**Note.** `bootstrap_selisih_auc.py`, `analisis_tambahan.py`, and `cek_log.py` map each configuration to run names through a dictionary at the top of the file. If you name your runs differently, edit that dictionary.

---

## 6. Reproducing the Reported Experiments

Six configurations × three seeds (42, 1, 2) give 18 runs.

| Code | Temporal module | `--n-frozen` | Trained MobileNetV2 modules | Run names (seeds 42, 1, 2) |
|---|---|---|---|---|
| L16 | LSTM | 16 | 17–19 | `dfb_A`, `dfb_A_s1`, `dfb_A_s2` |
| T16 | Transformer | 16 | 17–19 | `dfb_T1`, `dfb_T1_s1`, `dfb_T1_s2` |
| L12 | LSTM | 12 | 13–19 | `dfb_D12`, `dfb_D12_s1`, `dfb_D12_s2` |
| T12 | Transformer | 12 | 13–19 | `dfb_TD12_s42`, `dfb_TD12_s1`, `dfb_TD12_s2` |
| L8 | LSTM | 8 | 9–19 | `dfb_D8`, `dfb_D8_s1`, `dfb_D8_s2` |
| T8 | Transformer | 8 | 9–19 | `dfb_TD8_s42`, `dfb_TD8_s1`, `dfb_TD8_s2` |

Example for one configuration:

```bash
for s in 42 1 2; do
  python train_dfb.py --run-name tf_n8_s$s --temporal transformer --n-frozen 8 --seed $s
  python eval_dfb.py  --run tf_n8_s$s
  python eval_dfb.py  --run tf_n8_s$s --extra
done
```

Results may differ slightly across hardware, drivers, and library versions because some GPU operations are non-deterministic.

---

## 7. Limitations

- Only face-cropped DeepfakeBench frames are supported; there is no raw-video pipeline.
- Training requires a CUDA GPU.
- Several default paths are Windows paths and must be overridden with environment variables on other systems.
- Threshold-dependent metrics (accuracy, precision, recall, F1) are computed at logit 0. They are not directly comparable across datasets with different class proportions. AUC is the primary metric.

---

## 8. Acknowledgements and References

- Z. Yan, Y. Zhang, X. Yuan, S. Lyu, B. Wu. *DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection.* NeurIPS 2023 (Datasets and Benchmarks Track).
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
- A. Rössler et al. *FaceForensics++: Learning to Detect Manipulated Facial Images.* ICCV 2019.
- Y. Li et al. *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics.* CVPR 2020.
- B. Dolhansky et al. *The Deepfake Detection Challenge (DFDC) Preview Dataset* (2019) and *The DeepFake Detection Challenge (DFDC) Dataset* (2020).
- X. Yang, Y. Li, S. Lyu. *Exposing Deep Fakes Using Inconsistent Head Poses.* ICASSP 2019 (UADFV).

## 9. Citation

If you use this code, please cite the associated thesis or paper.

```bibtex
@misc{<key>,
  author = {<Author>},
  title  = {<Title of the thesis or paper>},
  year   = {<Year>},
  note   = {Source code: https://github.com/<user>/<repository>}
}
```

## 10. License and Intended Use

The code is released under the license in `LICENSE`. It is intended for research and education on deepfake **detection**. The datasets are governed by their own licenses and terms of use.
