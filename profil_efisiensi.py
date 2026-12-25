"""Profil efisiensi: parameter total dan terlatih, FLOPs, dan latensi inferensi. TIDAK melatih dan TIDAK mengubah kode lain.

Letakkan di folder kode (sejajar dengan models.py), lalu jalankan dari folder itu:
    python profil_efisiensi.py                       # 6 konfigurasi utama, GPU bila ada, plus CPU
    python profil_efisiensi.py --device cuda --reps 200
    python profil_efisiensi.py --extra-backbone efficientnet_b0    # opsional: backbone pembanding yang hanya diprofilkan

Yang diukur (satu klip = 10 frame 224x224, batch 1, bobot acak karena nilai bobot tidak memengaruhi kecepatan):
  - parameter total dan parameter terlatih (n_frozen menentukan parameter terlatih; FLOPs dan latensi inferensi tidak bergantung n_frozen)
  - FLOPs backbone dihitung oleh torch.utils.flop_counter pada konvolusi dan perkalian matriks (1 perkalian-tambah = 2 FLOPs)
  - FLOPs modul temporal dan kepala dihitung analitik (nilainya sangat kecil dibanding backbone)
  - latensi: pemanasan, lalu rata-rata dan median banyak pengulangan, dengan cuda.synchronize pada GPU
Keluaran: profil_efisiensi.csv dan ringkasan di layar. Laporkan juga spesifikasi perangkat (GPU, CPU, versi PyTorch dan CUDA) yang dicetak skrip.
"""
import argparse
import platform
import statistics
import time

import pandas as pd
import torch
from torch.utils.flop_counter import FlopCounterMode

from models import build_model

T, H, W = 10, 224, 224
KONFIG = [("L16", "lstm", 16), ("T16", "transformer", 16), ("L12", "lstm", 12),
          ("T12", "transformer", 12), ("L8", "lstm", 8), ("T8", "transformer", 8)]


def flops_backbone(model):
    model.eval()
    x = torch.zeros(T, 3, H, W)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model.cnn(x)
    return fc.get_total_flops()


def flops_temporal(temporal, feat_dim, d_model=128, n_layers=2, hidden=64, dense=128, ff=256):
    """FLOPs analitik (1 perkalian-tambah = 2 FLOPs) untuk modul temporal + kepala; hanya suku bermatriks."""
    if temporal == "lstm":
        mac = T * 4 * hidden * (feat_dim + hidden)
        feat = hidden
    elif temporal == "transformer":
        L = T + 1
        mac = T * feat_dim * d_model                                    # proyeksi linear
        per_layer = L * (4 * d_model * d_model) + 2 * L * L * d_model + L * (2 * d_model * ff)   # QKV+out, QK^T dan AV, FFN
        mac += n_layers * per_layer
        feat = d_model
    else:
        mac = T * feat_dim * hidden
        feat = hidden
    mac += feat * dense + dense * 1                                      # kepala klasifikasi
    return 2 * mac


@torch.no_grad()
def latensi(model, device, reps, warmup, amp):
    model.eval().to(device)
    x = torch.randint(0, 256, (1, T, H, W, 3), dtype=torch.uint8, device=device)
    waktu = []
    for i in range(warmup + reps):
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if amp and device == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                model(x)
        else:
            model(x)
        if device == "cuda":
            torch.cuda.synchronize()
        if i >= warmup:
            waktu.append((time.perf_counter() - t0) * 1000)
    return statistics.mean(waktu), statistics.median(waktu), statistics.stdev(waktu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu", "both"],
                    help="auto/both: GPU bila ada, lalu CPU")
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--amp", action="store_true", help="bfloat16 autocast pada GPU (seperti evaluasi di eval_dfb.py)")
    ap.add_argument("--threads", type=int, default=0, help="jumlah thread CPU (0 = bawaan PyTorch)")
    ap.add_argument("--extra-backbone", nargs="*", default=[], help="mis. efficientnet_b0 (hanya diprofilkan, tanpa bobot)")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)

    devices = ["cpu"]
    if torch.cuda.is_available() and a.device in ("auto", "cuda", "both"):
        devices = ["cuda", "cpu"] if a.device in ("auto", "both") else ["cuda"]
    if a.device == "cpu":
        devices = ["cpu"]

    print(f"Python {platform.python_version()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | {platform.platform()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        print(f"GPU: {p.name} | memori {p.total_memory / 2**30:.1f} GiB | capability {p.major}.{p.minor}")
    print(f"CPU: {platform.processor() or 'tidak terbaca'} | thread PyTorch: {torch.get_num_threads()}")

    daftar = [(n, t, k, "mobilenet_v2") for n, t, k in KONFIG]
    for b in a.extra_backbone:
        n_frozen = 6 if b.startswith("efficientnet") else 16
        daftar += [(f"{b}-L", "lstm", n_frozen, b), (f"{b}-T", "transformer", n_frozen, b)]

    baris = []
    for nama, temporal, n_frozen, backbone in daftar:
        model = build_model("tuned", pretrained=False, n_frozen=n_frozen, temporal=temporal, backbone=backbone)
        total = sum(p.numel() for p in model.parameters())
        terlatih = sum(p.numel() for p in model.parameters() if p.requires_grad)
        if backbone == "mobilenet_v2":
            acuan = {"lstm": 2576897, "transformer": 2676609}[temporal]     # total parameter pada Bab III
            print(f"    cek total parameter terhadap Bab III ({acuan:,}): {'COCOK' if total == acuan else 'BEDA -> periksa'}")
        fb = flops_backbone(model)
        ft = flops_temporal(temporal, model.feat_dim)
        r = {"konfigurasi": nama, "backbone": backbone, "temporal": temporal, "n_frozen": n_frozen,
             "param_total": total, "param_terlatih": terlatih,
             "GFLOPs_backbone": fb / 1e9, "GFLOPs_temporal_kepala": ft / 1e9, "GFLOPs_total": (fb + ft) / 1e9}
        for dev in devices:
            m, med, sd = latensi(model, dev, a.reps, a.warmup, a.amp)
            r[f"latensi_{dev}_rerata_ms"], r[f"latensi_{dev}_median_ms"], r[f"latensi_{dev}_sd_ms"] = m, med, sd
        baris.append(r)
        print(f"{nama:>16}: param {total:,} (terlatih {terlatih:,}) | {r['GFLOPs_total']:.3f} GFLOPs | "
              + " | ".join(f"{d} {r[f'latensi_{d}_median_ms']:.1f} ms" for d in devices))
        del model

    df = pd.DataFrame(baris)
    df.to_csv("profil_efisiensi.csv", index=False)
    print("\nDisimpan: profil_efisiensi.csv")
    print("Catatan: 1 klip = 10 frame; latensi per video pada pengujian = 3 klip, jadi sekitar 3x angka di atas.")


if __name__ == "__main__":
    main()
