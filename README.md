# MobileNetV2 + LSTM / Transformer for Deepfake Video Detection
# MobileNetV2 + LSTM / Transformer untuk Deteksi Video Deepfake

Partial fine-tuning of an ImageNet-pretrained MobileNetV2 with an interchangeable temporal module (LSTM or Transformer), trained on FaceForensics++ (c23) and evaluated in-dataset and cross-dataset on data prepared by [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench).

*Fine-tuning parsial MobileNetV2 pralatih ImageNet dengan modul temporal yang dapat dipertukarkan (LSTM atau Transformer), dilatih pada FaceForensics++ (c23) dan diuji secara in-dataset maupun cross-dataset pada data hasil prapemrosesan [DeepfakeBench](https://github.com/SCLBD/DeepfakeBench).*

> This repository contains source code only. Datasets, trained checkpoints, and prediction files are **not** included.
> *Repositori ini hanya berisi kode sumber. Dataset, checkpoint hasil pelatihan, dan berkas prediksi **tidak** disertakan.*

---

## 1. Overview / Gambaran Umum

**EN.** A video is represented by short clips of 10 face frames. Each frame is encoded by MobileNetV2 (`features`, 19 modules, global average pooling), the sequence of frame vectors is processed by an LSTM or a small Transformer encoder (CLS token, learned positional embedding), and a small classification head outputs one logit (fake = positive class). The first `n` MobileNetV2 modules are frozen (`--n-frozen`); the remaining modules are fine-tuned. At test time, each video is represented by 3 clips; the video logit is the mean of the clip logits, and a video is predicted fake when the logit is ≥ 0 (probability ≥ 0.5). The decision threshold is never tuned on target datasets.

**ID.** Sebuah video diwakili oleh klip pendek berisi 10 *frame* wajah. Setiap *frame* dikodekan oleh MobileNetV2 (`features`, 19 modul, *global average pooling*), urutan vektor *frame* diproses oleh LSTM atau *encoder* Transformer kecil (token CLS, *positional embedding* yang dipelajari), dan kepala klasifikasi menghasilkan satu *logit* (palsu = kelas positif). `n` modul MobileNetV2 pertama dibekukan (`--n-frozen`), sedangkan modul sisanya di-*fine-tune*. Pada pengujian, setiap video diwakili 3 klip; *logit* video adalah rata-rata *logit* klip, dan video diprediksi palsu bila *logit* ≥ 0 (probabilitas ≥ 0,5). Ambang keputusan tidak disetel pada dataset target.

**Protocol / Protokol**

| | EN | ID |
|---|---|---|
| Training data | FaceForensics++ c23 (train split) | FaceForensics++ c23 (split latih) |
| Model selection | Best video-level AUC on the FF++ validation split | AUC tingkat video terbaik pada split validasi FF++ |
| In-dataset test | FF++ test split | Split uji FF++ |
| Cross-dataset test | Celeb-DF v2, DFDCP (main); Celeb-DF v1, DFDC, UADFV (additional) | Celeb-DF v2, DFDCP (utama); Celeb-DF v1, DFDC, UADFV (tambahan) |
| Primary metric | Video-level AUC | AUC tingkat video |

---

## 2. Repository Structure / Struktur Repositori

| File | EN | ID |
|---|---|---|
| `train_dfb.py` | Training entry point | Titik masuk pelatihan |
| `eval_dfb.py` | Evaluation entry point; writes `pred_<dataset>_<split>.csv` | Titik masuk evaluasi; menulis `pred_<dataset>_<split>.csv` |
| `models.py` | MobileNetV2 backbone, LSTM / Transformer temporal modules, classification head | *Backbone* MobileNetV2, modul temporal LSTM / Transformer, kepala klasifikasi |
| `dfb_data.py` | DeepfakeBench data loader, clip selection, cropping | Pemuat data DeepfakeBench, pemilihan klip, pemotongan |
| `augment.py` | Clip-consistent augmentation (imported by `dfb_data.py`; off by default) | Augmentasi konsisten per klip (diimpor `dfb_data.py`; nonaktif secara bawaan) |
| `metrics_table.py` | Metric computation (AUC, accuracy, balanced accuracy, F1, …) | Perhitungan metrik (AUC, akurasi, akurasi seimbang, F1, …) |
| `eval_all.py` | Evaluates all runs on all datasets (skips existing predictions) | Mengevaluasi semua *run* pada semua dataset (melewati prediksi yang sudah ada) |
| `rekap_eksperimen.py`, `cek_log.py` | Summaries of runs and training logs | Rekap *run* dan log pelatihan |
| `bootstrap_selisih_auc.py` | Video-level bootstrap confidence intervals for AUC differences (Transformer − LSTM) | Selang kepercayaan *bootstrap* tingkat video untuk selisih AUC (Transformer − LSTM) |
| `analisis_tambahan.py` | Extra metrics from saved logits: AP, MCC, TPR@FPR, FPR/FNR, per-seed AUC drop, logit distribution | Metrik tambahan dari *logit* tersimpan: AP, MCC, TPR@FPR, FPR/FNR, penurunan AUC per *seed*, distribusi *logit* |
| `profil_efisiensi.py` | Parameter count, FLOPs, and inference latency | Jumlah parameter, FLOPs, dan latensi inferensi |
| `hitung_video_ffpp.py` | Counts FF++ videos per split and class from the DeepfakeBench JSON | Menghitung jumlah video FF++ per *split* dan kelas dari JSON DeepfakeBench |

---

## 3. Requirements / Prasyarat

- Python 3.10 or newer / Python 3.10 atau lebih baru
- An NVIDIA GPU with CUDA (the scripts use `cuda`; CPU-only training is not supported) / GPU NVIDIA dengan CUDA (skrip memakai `cuda`; pelatihan hanya dengan CPU tidak didukung)
- PyTorch and torchvision built for your CUDA version / PyTorch dan torchvision sesuai versi CUDA Anda

```bash
pip install -r requirements.txt
# Install PyTorch separately for your CUDA version, see https://pytorch.org/get-started/locally/
# Pasang PyTorch secara terpisah sesuai versi CUDA Anda. Contoh (CUDA 12.8):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available())"   # must print True / harus True
```

Reference environment of the reported experiments / Lingkungan pada eksperimen yang dilaporkan: NVIDIA GeForce RTX 5060 (8 GB), Python 3.10.11, PyTorch 2.11.0 (CUDA 12.8), Windows. ImageNet weights are downloaded by torchvision on first use (internet required once). / Bobot ImageNet diunduh otomatis oleh torchvision pada penggunaan pertama (perlu internet satu kali).

---

## 4. Data Preparation / Persiapan Data

**EN.** The code does not preprocess raw videos. It uses the face-cropped frames and the JSON files produced by DeepfakeBench. Follow the DeepfakeBench instructions to download the datasets and run its preprocessing for the datasets you need (FaceForensics++, Celeb-DF-v2, DFDCP, and optionally Celeb-DF-v1, DFDC, UADFV), then point the environment variables below to them. Frame paths in the JSON files are resolved against `DFB_ROOT`. Obtain every dataset from its official source and follow its license.

**ID.** Kode ini tidak memproses video mentah. Kode memakai *frame* wajah hasil pemotongan dan berkas JSON yang dihasilkan DeepfakeBench. Ikuti petunjuk DeepfakeBench untuk mengunduh dataset dan menjalankan prapemrosesannya untuk dataset yang dibutuhkan (FaceForensics++, Celeb-DF-v2, DFDCP, dan opsional Celeb-DF-v1, DFDC, UADFV), lalu arahkan variabel lingkungan di bawah ke lokasinya. Jalur *frame* pada berkas JSON diselesaikan terhadap `DFB_ROOT`. Dapatkan setiap dataset dari sumber resminya dan patuhi lisensinya.

Expected layout / Susunan yang diharapkan:

```
<DFB_ROOT>/
├── dataset_json/
│   ├── FaceForensics++.json   Celeb-DF-v2.json   DFDCP.json
│   └── Celeb-DF-v1.json       DFDC.json          UADFV.json      (optional / opsional)
├── FaceForensics++/ ...       (face frames / frame wajah)
├── Celeb-DF-v2/ ...
└── DFDCP/ ...
```

Environment variables / Variabel lingkungan (default values are Windows paths of the original setup / nilai bawaan adalah jalur Windows pada pengaturan awal):

| Variable / Variabel | Purpose / Fungsi | Default |
|---|---|---|
| `DFB_ROOT` | DeepfakeBench data root / Akar data DeepfakeBench | `D:\Deepfakebench` |
| `DFB_JSON_DIR` | Folder of the JSON files / Folder berkas JSON | `<DFB_ROOT>/dataset_json` |
| `DFB_RUNS` | Output folder for runs (checkpoints, logs, predictions) / Folder keluaran *run* | `D:\FFPP_Output\runs_dfb` |
| `DFB_FIGS` | Output folder for figures (`viz_results.py`) / Folder keluaran gambar | `D:\FFPP_Output\figures` |
| `TORCH_HOME` | Cache of torchvision weights / *Cache* bobot torchvision | `D:\FFPP_Output\torch_cache` |

Set them before running, for example / Atur sebelum menjalankan, misalnya:

```powershell
# Windows PowerShell
$env:DFB_ROOT = "E:\data\deepfakebench"; $env:DFB_RUNS = "E:\runs"; $env:TORCH_HOME = "E:\torch_cache"
```
```bash
# Linux / macOS
export DFB_ROOT=/data/deepfakebench DFB_RUNS=/data/runs TORCH_HOME=/data/torch_cache
```

Check that the data are found / Periksa bahwa data terbaca: `python dfb_data.py`

---

## 5. Usage / Penggunaan

### 5.1 Training / Pelatihan

```bash
# MobileNetV2 + LSTM, first 16 modules frozen, seed 42
python train_dfb.py --run-name lstm_n16_s42 --temporal lstm --n-frozen 16 --seed 42

# MobileNetV2 + Transformer, first 12 modules frozen, seed 1
python train_dfb.py --run-name tf_n12_s1 --temporal transformer --n-frozen 12 --seed 1
```

A run name that already contains results is refused; use a new `--run-name`. / *Run* dengan nama yang sudah berisi hasil akan ditolak; gunakan `--run-name` baru.

| Option / Opsi | Default | EN | ID |
|---|---|---|---|
| `--temporal` | `lstm` | `lstm` or `transformer` (`mean` = per-frame logit averaging, experimental) | `lstm` atau `transformer` (`mean` = rata-rata *logit* per *frame*, eksperimental) |
| `--n-frozen` | `16` | Number of frozen MobileNetV2 modules (0–19) | Jumlah modul MobileNetV2 yang dibekukan (0–19) |
| `--seed` | `42` | Random seed | *Seed* acak |
| `--epochs` | `30` | Maximum epochs | Jumlah *epoch* maksimum |
| `--batch-size` | `8` | Clips per batch (10 frames each); lower it on out-of-memory | Klip per *batch* (masing-masing 10 *frame*); turunkan bila memori tidak cukup |
| `--lr-backbone` / `--lr-head` | `1e-4` / `1e-3` | Learning rates (fine-tuned backbone modules / temporal module and head) | *Learning rate* (modul *backbone* yang dilatih / modul temporal dan kepala) |
| `--wd` | `1e-2` | AdamW weight decay | *Weight decay* AdamW |
| `--patience` | `6` | Early-stopping patience (epochs) | Kesabaran *early stopping* (*epoch*) |
| `--workers` | `6` | Data-loader workers | Jumlah pekerja pemuat data |
| `--aug` | `none` | `clip` enables clip-consistent augmentation | `clip` mengaktifkan augmentasi konsisten per klip |

Fixed in the code / Tetap di dalam kode: AdamW; `BCEWithLogitsLoss`; class-balanced `WeightedRandomSampler` (about 50:50 per epoch); `ReduceLROnPlateau` on validation AUC (factor 0.5, patience 2); gradient clipping 1.0; bfloat16 autocast for the CNN and fp32 for the temporal module and head; 224×224 random crop (training) and center crop (evaluation) from 256×256 frames.

Each run writes to `<DFB_RUNS>/<run-name>/` / Setiap *run* menulis ke folder tersebut: `config.json`, `history.csv`, `best.pt` (checkpoint with the highest validation AUC / *checkpoint* dengan AUC validasi tertinggi).

### 5.2 Evaluation / Evaluasi

```bash
python eval_dfb.py --run lstm_n16_s42                    # FF++, Celeb-DF v2, DFDCP (test splits)
python eval_dfb.py --run lstm_n16_s42 --extra            # Celeb-DF v1, DFDC, UADFV
python eval_all.py --dry-run                             # list pending evaluations / daftar evaluasi tertunda
python eval_all.py                                       # evaluate all runs on all datasets / evaluasi semua
```

Output: `pred_<dataset>_test.csv` in the run folder (columns `video, source, label, logit`) and metrics printed to the console. Evaluation should be run once per finished run; do not select models by test results. / Keluaran: `pred_<dataset>_test.csv` di folder *run* (kolom `video, source, label, logit`) dan metrik di layar. Evaluasi dijalankan sekali untuk setiap *run* yang selesai; jangan memilih model berdasarkan hasil uji.

Other useful options / Opsi lain: `--ckpt` (choose checkpoint), `--tag` (suffix of output files), `--tta` (horizontal-flip averaging, off by default), `--limit-per-class N` (balanced subsample for large extra datasets).

### 5.3 Analysis / Analisis

All analysis scripts only read the saved predictions and logs (no GPU, no retraining). / Semua skrip analisis hanya membaca prediksi dan log yang tersimpan (tanpa GPU, tanpa pelatihan ulang).

```bash
python rekap_eksperimen.py                 # per-run and per-configuration summary tables
python cek_log.py --gabung                 # merge all history.csv into one CSV
python bootstrap_selisih_auc.py            # bootstrap CI for AUC differences
python analisis_tambahan.py                # AP, MCC, TPR@FPR, FPR/FNR, AUC drop, logit histograms -> analisis_out/
python profil_efisiensi.py                 # parameters, FLOPs, latency -> profil_efisiensi.csv
python hitung_video_ffpp.py --json "<DFB_ROOT>/dataset_json/FaceForensics++.json"
```

**Note / Catatan.** `bootstrap_selisih_auc.py`, `analisis_tambahan.py`, and `cek_log.py` map each configuration to run names in a dictionary at the top of the file. If you name your runs differently, edit that dictionary. / Skrip-skrip tersebut memetakan konfigurasi ke nama *run* melalui kamus di bagian atas berkas. Jika nama *run* Anda berbeda, ubah kamus tersebut.

---

## 6. Reproducing the Reported Experiments / Mereproduksi Eksperimen yang Dilaporkan

Six configurations × three seeds (42, 1, 2) = 18 runs. / Enam konfigurasi × tiga *seed* (42, 1, 2) = 18 *run*.

| Code / Kode | Temporal module | `--n-frozen` | Trained MobileNetV2 modules / Modul dilatih | Run names (seed 42, 1, 2) |
|---|---|---|---|---|
| L16 | LSTM | 16 | 17–19 | `dfb_A`, `dfb_A_s1`, `dfb_A_s2` |
| T16 | Transformer | 16 | 17–19 | `dfb_T1`, `dfb_T1_s1`, `dfb_T1_s2` |
| L12 | LSTM | 12 | 13–19 | `dfb_D12`, `dfb_D12_s1`, `dfb_D12_s2` |
| T12 | Transformer | 12 | 13–19 | `dfb_TD12_s42`, `dfb_TD12_s1`, `dfb_TD12_s2` |
| L8 | LSTM | 8 | 9–19 | `dfb_D8`, `dfb_D8_s1`, `dfb_D8_s2` |
| T8 | Transformer | 8 | 9–19 | `dfb_TD8_s42`, `dfb_TD8_s1`, `dfb_TD8_s2` |

Example for one configuration / Contoh untuk satu konfigurasi:

```bash
for s in 42 1 2; do
  python train_dfb.py --run-name tf_n8_s$s --temporal transformer --n-frozen 8 --seed $s
  python eval_dfb.py  --run tf_n8_s$s
  python eval_dfb.py  --run tf_n8_s$s --extra
done
```

Results can differ slightly between hardware, driver, and library versions because of non-deterministic GPU operations. / Hasil dapat sedikit berbeda antar perangkat keras, *driver*, dan versi pustaka karena operasi GPU yang tidak deterministik.

---

## 7. Limitations / Keterbatasan

- **EN.** Only face-cropped DeepfakeBench frames are supported; there is no raw-video pipeline. Training requires a CUDA GPU. Several default paths are Windows paths and must be overridden with environment variables on other systems. Metrics that depend on a threshold (accuracy, precision, recall, F1) are computed at logit 0 and are not comparable across datasets with different class proportions; AUC is the primary metric.
- **ID.** Hanya *frame* wajah hasil DeepfakeBench yang didukung; tidak ada alur untuk video mentah. Pelatihan membutuhkan GPU CUDA. Beberapa jalur bawaan adalah jalur Windows dan perlu diganti melalui variabel lingkungan pada sistem lain. Metrik yang bergantung ambang (akurasi, presisi, *recall*, F1) dihitung pada *logit* 0 dan tidak dapat dibandingkan langsung antar dataset dengan proporsi kelas berbeda; AUC adalah metrik utama.

---

## 8. Acknowledgements and References / Ucapan Terima Kasih dan Rujukan

- Z. Yan, Y. Zhang, X. Yuan, S. Lyu, B. Wu. *DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection.* NeurIPS 2023 (Datasets and Benchmarks Track).
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov, L.-C. Chen. *MobileNetV2: Inverted Residuals and Linear Bottlenecks.* CVPR 2018.
- A. Rössler et al. *FaceForensics++: Learning to Detect Manipulated Facial Images.* ICCV 2019.
- Y. Li et al. *Celeb-DF: A Large-scale Challenging Dataset for DeepFake Forensics.* CVPR 2020.
- B. Dolhansky et al. *The Deepfake Detection Challenge (DFDC) Preview Dataset* (2019) and *The DeepFake Detection Challenge (DFDC) Dataset* (2020).
- X. Yang, Y. Li, S. Lyu. *Exposing Deep Fakes Using Inconsistent Head Poses.* ICASSP 2019 (UADFV).

## 9. Citation / Sitasi

If you use this code, please cite the associated thesis or paper. / Jika Anda memakai kode ini, mohon kutip skripsi atau makalah terkait.

```bibtex
@misc{<key>,
  author = {<Author>},
  title  = {<Title of the thesis or paper>},
  year   = {<Year>},
  note   = {Source code: https://github.com/<user>/<repository>}
}
```

## 10. License and Intended Use / Lisensi dan Penggunaan

The code is released under the license in `LICENSE`. It is intended for research and education on deepfake **detection**. The datasets are governed by their own licenses and terms of use. / Kode dirilis di bawah lisensi pada berkas `LICENSE`. Kode ditujukan untuk penelitian dan pendidikan pada **deteksi** *deepfake*. Dataset tunduk pada lisensi dan ketentuan penggunaannya masing-masing.
