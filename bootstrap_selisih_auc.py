"""Selisih rerata AUC (Transformer dikurangi LSTM) pada n-frozen yang sama, beserta selang kepercayaan 95% bootstrap tingkat video.
HANYA MEMBACA berkas prediksi; tidak mengubah apa pun, tanpa GPU. Sesuai Subbab 3.1.7 dan Tujuan 2(a): 2.000 resampel, percentil 2,5 dan 97,5.

Cara: pada setiap resampel, video diambil ulang dengan pengembalian (indeks yang SAMA untuk keenam model agar berpasangan);
AUC dihitung untuk masing-masing seed, dirata-ratakan per konfigurasi, lalu dikurangkan (Transformer - LSTM).
Selang ini hanya menggambarkan ketidakpastian akibat pengambilan sampel video, bukan variasi akibat proses pelatihan.

Jalankan:   python bootstrap_selisih_auc.py
Opsional: set DFB_RUNS ke folder runs_dfb (default D:\\FFPP_Output\\runs_dfb).
Keluaran: folder 'verifikasi_out': selisih_auc_bootstrap.csv dan selisih_auc_bootstrap.txt (kirim yang .txt).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

RUNS = Path(os.environ.get("DFB_RUNS", r"D:\FFPP_Output\runs_dfb"))
OUT = Path("verifikasi_out")
OUT.mkdir(exist_ok=True)
N_BOOT = 2000
PAIRS = {
    16: (["dfb_A", "dfb_A_s1", "dfb_A_s2"], ["dfb_T1", "dfb_T1_s1", "dfb_T1_s2"]),
    12: (["dfb_D12", "dfb_D12_s1", "dfb_D12_s2"], ["dfb_TD12_s42", "dfb_TD12_s1", "dfb_TD12_s2"]),
    8: (["dfb_D8", "dfb_D8_s1", "dfb_D8_s2"], ["dfb_TD8_s42", "dfb_TD8_s1", "dfb_TD8_s2"]),
}
DATASETS = ["ffpp", "celebdf", "dfdcp", "celebdf1", "dfdc", "uadfv"]
NAMES = {"ffpp": "FF++", "celebdf": "Celeb-DF v2", "dfdcp": "DFDCP", "celebdf1": "Celeb-DF v1", "dfdc": "DFDC", "uadfv": "UADFV"}


def auc(y, s):
    y = y.astype(bool)
    n1, n0 = int(y.sum()), int((~y).sum())
    return (rankdata(s)[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def load(run, d):
    f = RUNS / run / f"pred_{d}_test.csv"
    df = pd.read_csv(f).sort_values("video").reset_index(drop=True)   # urutan video sama untuk semua model
    return df


rows = []
for d in DATASETS:
    for n, (l_runs, t_runs) in PAIRS.items():
        dfs = {r: load(r, d) for r in l_runs + t_runs}
        ref = dfs[l_runs[0]]
        for r, df in dfs.items():
            assert list(df["video"]) == list(ref["video"]), f"daftar video berbeda: {r} pada {d}"
            assert list(df["label"]) == list(ref["label"]), f"label berbeda: {r} pada {d}"
        y = ref["label"].to_numpy().astype(int)
        S_l = np.stack([dfs[r]["logit"].to_numpy(float) for r in l_runs])
        S_t = np.stack([dfs[r]["logit"].to_numpy(float) for r in t_runs])
        point = np.mean([auc(y, s) for s in S_t]) - np.mean([auc(y, s) for s in S_l])
        idx = np.random.default_rng(0).integers(0, len(y), (N_BOOT, len(y)))
        diff = np.empty(N_BOOT)
        for b, i in enumerate(idx):
            diff[b] = np.mean([auc(y[i], s[i]) for s in S_t]) - np.mean([auc(y[i], s[i]) for s in S_l])
        lo, hi = np.nanpercentile(diff, [2.5, 97.5])
        rows.append({"dataset": d, "n_frozen": n, "selisih_T_minus_L": point, "ci_lo": lo, "ci_hi": hi,
                     "ci_memuat_nol": bool(lo <= 0 <= hi), "n_video": len(y)})

res = pd.DataFrame(rows)
res.to_csv(OUT / "selisih_auc_bootstrap.csv", index=False)
lines = [f"Selisih rerata AUC (Transformer - LSTM), bootstrap tingkat video, {N_BOOT} resampel, seed 0, CI 95% persentil", ""]
lines.append(f"{'dataset':12} {'n-frozen':>8} {'selisih':>9} {'CI95':>20} {'memuat 0?':>10} {'n':>5}")
for _, r in res.iterrows():
    lines.append(f"{NAMES[r.dataset]:12} {int(r.n_frozen):>8} {r.selisih_T_minus_L:>+9.4f} [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}] {'ya' if r.ci_memuat_nol else 'tidak':>10} {int(r.n_video):>5}")
txt = "\n".join(lines)
(OUT / "selisih_auc_bootstrap.txt").write_text(txt, encoding="utf-8")
print(txt)
