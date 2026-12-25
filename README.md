# Pipeline FF++ C23 → R0 / P1 / P2 → MobileNetV2+LSTM (PyTorch, GPU)

> **Versi ini menambah mode seleksi frame/wajah berbasis kualitas dan augmentasi klip-konsisten — baca `CHANGES.md` dulu.**
> Default sekarang `FFPP_SELECTION=quality` (folder output terpisah); perilaku lama = `FFPP_SELECTION=legacy`.
> Bagian "Keputusan desain" di bawah (butir 1, 2, 5) menggambarkan mode legacy.

Semua path ada di `config.py` (atau environment variable `FFPP_*`). Semua yang dihasilkan pipeline ditaruh di
**satu folder di drive D:** (`OUT_BASE`), supaya C: tidak terisi:

```
D:\FFPP_Output\
├── FFPP_Preprocessing\   manifests, detection, R0_full_128, P1_crop_128, P2_crop_224, reports
├── runs\                 checkpoint, history, hasil evaluasi tiap training
├── models\               taruh face_detection_yunet_2023mar.onnx di sini
├── torch_cache\          bobot ImageNet torchvision (TORCH_HOME diarahkan ke sini)
└── selftest_tmp\         data sementara selftest (dihapus otomatis)
```

| Apa | Path default |
|---|---|
| Sumber FF++ C23 (read-only) | `D:\Dataset\FaceForensics++_C23` (folder `original`, `Deepfakes`, `Face2Face`, `FaceSwap`, `NeuralTextures`) |
| Split resmi | `D:\Dataset\FaceForensics++_C23\Splits` (`train.json`, `val.json`, `test.json`) |
| Model YuNet | `D:\FFPP_Output\models\face_detection_yunet_2023mar.onnx` (unduh dari repo `opencv_zoo`, folder `models/face_detection_yunet`); folder `models\` di dalam proyek juga dikenali |

Ganti lokasi cukup dengan `OUT_BASE` di `config.py`. Folder sumber tidak pernah diubah. DFDC dan Celeb-DF tidak dipakai.

## Instalasi

```
pip install -r requirements.txt
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability())"   # harus True (12, 0)
```
RTX 5060 (Blackwell) butuh PyTorch build CUDA 12.8 atau lebih baru. Bobot ImageNet torchvision diunduh otomatis saat pertama kali model dibuat (perlu internet sekali).

## Urutan menjalankan

```
python selftest.py            # uji pipeline pada data sintetis (tidak menyentuh datamu)
python 00_inspect_dataset.py  # WAJIB baca hasilnya: nama folder, format split, jumlah video
python 01_build_manifest.py   # manifest + audit split/duplikasi; cek 'semua cek error lolos: True'
python 02_detect_faces.py     # YuNet; cek detection_summary.csv (tingkat deteksi per manipulasi)
python 03_extract_variants.py # tulis R0 / P1 / P2 sebagai PNG; cek dataset_counts.csv & crop_visual_check/
python train.py --variant R0_full_128 --config tuned --seed 42
python train.py --variant P1_crop_128 --config tuned --seed 42
python train.py --variant P2_crop_224 --config tuned --seed 42
python evaluate.py --run R0_full_128_tuned_seed42 --split val
```
`02` dan `03` bisa dilanjutkan (`02 --resume`; `03` otomatis melewati video yang sudah selesai).
Jangan pakai `02 --limit` untuk run final (hanya uji cepat).

## Struktur output

```
FFPP_Preprocessing/
├── manifests/  ffpp_manifest_all.csv, ffpp_manifest_selected.csv, split_audit.json
├── detection/  face_boxes.json, detection_quality.csv, detection_summary.csv
├── R0_full_128/ P1_crop_128/ P2_crop_224/   <split>/<video_id>/frame_00..09.png + _meta.json
└── reports/    dataset_counts.csv, failed_videos.csv, duplicate_audit.csv, crop_visual_check/
```

## Keputusan desain (baca; ubah di `config.py` bila tidak setuju)

1. **Subset seimbang berpasangan.** Untuk tiap video real (valid) di sebuah split dipilih tepat satu video fake dengan
   `target_id` yang sama (mis. real `071` ↔ fake `Deepfakes_071_054`). Metode dibagi rata (round-robin, urutan acak
   ber-seed 42) → 720/140/140 real + 720/140/140 fake = 1440/280/280 bila datamu lengkap. Aturan ini adalah
   **rekonstruksiku** dari angka di dokumenmu; jika dokumen sebelumnya memakai aturan pemilihan lain, subset bisa
   berbeda walau jumlahnya sama.
2. **Pembacaan frame sekuensial** (`grab/retrieve`), bukan `cap.set(POS_FRAMES)` seperti repo lama, agar indeks
   `np.linspace(0, total-1, 10, dtype=int32)` eksak. Setiap frame diberi signature CRC; tahap 3 memverifikasi
   bahwa frame yang di-crop sama dengan frame yang dideteksi.
3. **Interpolasi** semua varian = `INTER_LINEAR` (default `cv2.resize` repo asli), supaya R0 vs P1 hanya berbeda
   pada cropping. Ubah `INTERPOLATION` bila ingin `area`/`cubic`.
4. **Crop**: persegi, sisi = 1,3 × sisi terpanjang box, di luar frame diisi hitam (zero padding). Jumlah crop yang
   di-pad dan yang berupa upscaling (sisi < 128 / < 224) tercatat di `detection_quality.csv`.
5. **Fallback deteksi**: frame tanpa deteksi memakai box dari frame terdeteksi terdekat (dicatat). Frame tak terbaca
   atau video tanpa satu pun deteksi → `needs_review`, tidak ditulis ke varian mana pun (R0 = P1 = P2 identik).
6. **Normalisasi PyTorch**: RGB + mean/std ImageNet untuk semua varian (bukan BGR/255). Ini deviasi dari rencana
   awal karena bobot torchvision ≠ bobot Keras. Catat di laporan.
7. **Deviasi model**: `recurrent_dropout` tidak ada di PyTorch; "20 layer terakhir" Keras ≈ `features[16:]`.
8. **Test tidak disentuh** `train.py`. Pilih varian/konfigurasi dengan val; jalankan `evaluate.py --split test` sekali di akhir.

## Yang sudah dan belum diuji

- `selftest.py` menguji langkah 0–3, audit manifest, fallback, padding, resume, filter tabel — pada video sintetis
  dengan detektor tiruan.
- **Belum diuji**: YuNet asli (butuh file model), seluruh kode PyTorch (`ffpp_dataset.py`, `models.py`, `train.py`,
  `evaluate.py` hanya dicek sintaksnya), dan struktur disk FF++ milikmu. Jalankan `00_inspect_dataset.py` dulu dan
  kirim keluarannya bila ada yang tidak cocok.
