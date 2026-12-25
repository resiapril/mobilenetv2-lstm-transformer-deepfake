"""Rekap log eksperimen 6 konfigurasi x 3 seed dari berkas yang SUDAH ada (tanpa training ulang):
  * val_loss_bce : BCE-with-logits pada pred_ffpp_val.csv, yaitu val loss pada EPOCH TERBAIK saja (bukan per epoch)
  * accuracy dan balanced accuracy pengujian pada setiap dataset (pred_<dataset>_test.csv)
  * epoch terbaik, train_loss pada epoch itu, val AUC dari history.csv

  python rekap_eksperimen.py                      # cetak tabel + tulis CSV
  python rekap_eksperimen.py --thr src            # ambang Youden dari validasi FF++ (bawaan: logit 0)
  python rekap_eksperimen.py --tampil ffpp_acc celebdf_bal_acc

Keluaran (folder induk folder run): rekap_per_run.csv (18 baris), rekap_per_konfigurasi.csv (rata-rata dan sd antar-seed).
Catatan: val loss per epoch TIDAK bisa dipulihkan dari berkas ini; history.csv hanya mencatat train_loss dan val_auc.
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

import viz_results as VR      # rates (acc, bal_acc), youden, fast_auc, DATASETS dipakai ulang tanpa perubahan

CONFIGS = {"L16": "dfb_A", "T16": "dfb_T1", "L12": "dfb_D12", "T12": "dfb_TD12", "L8": "dfb_D8", "T8": "dfb_TD8"}
SEEDS = {42: ["{g}", "{g}_s42"], 1: ["{g}_s1"], 2: ["{g}_s2"]}          # seed 42: dfb_A atau dfb_TD12_s42


def find_run(root, g, pats):
    return next((root / p.format(g=g) for p in pats if (root / p.format(g=g)).is_dir()), None)


def read_pred(rd, d, split):
    for suf in ("", "_best"):
        f = rd / f"pred_{d}_{split}{suf}.csv"
        if f.is_file():
            df = pd.read_csv(f)
            return df["label"].to_numpy(int), df["logit"].to_numpy(float)
    return None


def bce_logits(y, s):
    """Rata-rata binary cross-entropy dari logit (stabil secara numerik), setara F.binary_cross_entropy_with_logits."""
    return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))


def rekap_run(code, seed, rd, thr_mode):
    row = {"konfigurasi": code, "seed": seed, "run": rd.name}
    hf = rd / "history.csv"
    if hf.is_file():
        h = pd.read_csv(hf)
        row["n_epoch"] = len(h)
        if "val_auc" in h.columns and h["val_auc"].notna().any():
            b = int(np.nanargmax(h["val_auc"].to_numpy(float)))
            row["epoch_terbaik"] = int(h["epoch"].iloc[b]) if "epoch" in h.columns else b + 1
            row["val_auc_history"] = float(h["val_auc"].iloc[b])
            if "train_loss" in h.columns:
                row["train_loss_epoch_terbaik"] = float(h["train_loss"].iloc[b])
    t, v = 0.0, read_pred(rd, "ffpp", "val")
    if v is not None:
        y, s = v
        row["val_loss_bce"] = bce_logits(y, s)
        row["val_auc_pred"] = VR.fast_auc(y, s)
        if "val_auc_history" in row:                                    # pemeriksaan: berkas validasi memang berasal dari epoch terbaik
            row["val_pred_cocok_history"] = bool(abs(row["val_auc_pred"] - row["val_auc_history"]) < 0.005)
        if thr_mode == "src":
            t = VR.youden(y, s)
    row["ambang_logit"] = t
    for d in VR.DATASETS:
        p = read_pred(rd, d, "test")
        if p is None:
            continue
        q = VR.rates(*p, t)
        row[f"{d}_acc"], row[f"{d}_bal_acc"] = q["acc"], q["bal_acc"]
        row[f"{d}_auc"], row[f"{d}_n"] = VR.fast_auc(*p), len(p[0])
    return row


def cetak(df, kol):
    print(f"\n== {kol} ==")
    print(f"{'':5s}{'seed 42':>10s}{'seed 1':>10s}{'seed 2':>10s}{'rata2 +- sd':>20s}")
    for code in CONFIGS:
        sub = df[df["konfigurasi"] == code]
        if kol not in sub.columns:
            print(f"{code:5s}  (kolom tidak ada)")
            continue
        val = {int(r.seed): r[kol] for _, r in sub.iterrows()}
        cells = "".join(f"{val[s]:10.4f}" if s in val and pd.notna(val[s]) else f"{'--':>10s}" for s in SEEDS)
        m, sd, n = VR.mean_sd(list(val.values()))
        print(f"{code:5s}{cells}" + (f"{m:12.4f} +- {sd:.4f}" if n else f"{'--':>20s}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=os.environ.get("DFB_RUNS", r"D:\FFPP_Output\runs_dfb"))
    ap.add_argument("--thr", choices=["0", "src"], default="0", help="ambang keputusan: logit 0 atau Youden dari validasi FF++")
    ap.add_argument("--tampil", nargs="+", default=["val_loss_bce", "ffpp_acc", "ffpp_bal_acc"], help="kolom yang dicetak sebagai tabel")
    a = ap.parse_args()
    root, rows = Path(a.runs), []
    for code, g in CONFIGS.items():
        for seed, pats in SEEDS.items():
            rd = find_run(root, g, pats)
            if rd is None:
                print(f"[tidak ada] {code} seed {seed}")
                continue
            rows.append(rekap_run(code, seed, rd, a.thr))
    if not rows:
        raise SystemExit(f"tidak ada run di {root}")
    df = pd.DataFrame(rows)
    print(f"{len(df)} dari 18 run ditemukan; ambang = {'validasi FF++ (Youden)' if a.thr == 'src' else 'logit 0'}")
    for kol in a.tampil:
        cetak(df, kol)
    if "val_pred_cocok_history" in df.columns:
        bad = df[df["val_pred_cocok_history"] == False]["run"].tolist()           # noqa: E712
        print("\nPemeriksaan pred_ffpp_val vs history (AUC beda < 0,005):", "semua cocok" if not bad else f"TIDAK COCOK pada {bad}")
        if bad:
            print("  -> val_loss_bce run tersebut bukan dari epoch terbaik; jangan dilaporkan sebagai val loss epoch terbaik.")
    df.to_csv(root.parent / "rekap_per_run.csv", index=False)
    num = [c for c in df.columns if c not in ("konfigurasi", "seed", "run", "val_pred_cocok_history") and pd.api.types.is_numeric_dtype(df[c])]
    agg = df.groupby("konfigurasi", sort=False)[num].agg(["mean", "std"])
    agg.columns = [f"{c}_{s}" for c, s in agg.columns]
    agg.insert(0, "n_seed", df.groupby("konfigurasi", sort=False).size())
    agg.reindex([c for c in CONFIGS if c in agg.index]).to_csv(root.parent / "rekap_per_konfigurasi.csv")
    print(f"\nditulis: {root.parent / 'rekap_per_run.csv'}\n         {root.parent / 'rekap_per_konfigurasi.csv'}")


if __name__ == "__main__":
    main()
