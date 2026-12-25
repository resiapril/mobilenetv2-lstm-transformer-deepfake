"""Analisis tambahan dari berkas prediksi 18 run (6 konfigurasi x 3 seed). HANYA MEMBACA, tanpa GPU, tanpa training ulang.

Letakkan di folder kode (sejajar dengan verifikasi_metrik_semua_run.py), lalu jalankan:
    python analisis_tambahan.py
Opsional:
    set DFB_RUNS=D:\\FFPP_Output\\runs_dfb          (default sama seperti skrip lain)
    python analisis_tambahan.py --datasets ffpp celebdf dfdcp celebdf1 dfdc uadfv
    python analisis_tambahan.py --prevalensi-nayak 0.476      # opsional: DFDCP disubsampel ke prevalensi palsu penelitian acuan

Membaca pred_<dataset>_test.csv (kolom: video, source, label, logit) pada setiap folder run.
Kelas positif = palsu (label 1); video dinyatakan palsu bila logit >= 0 (sama dengan skrip lain).

Keluaran (folder 'analisis_out'):
    per_run_tambahan.csv         : per (run, dataset): AUC, AP, prevalensi palsu, MCC, TPR@FPR 1% dan 5%, FPR, FNR, akurasi, akurasi seimbang, TP/TN/FP/FN
    per_konfigurasi_tambahan.csv : rerata dan simpangan baku (n-1) antar-seed untuk metrik di atas
    penurunan_auc.csv            : penurunan AUC per seed dan per konfigurasi (P = AUC FF++ - rerata AUC Celeb-DF v2 dan DFDCP)
    tabel_akurasi_crossdataset.csv / .txt : akurasi dan akurasi seimbang (rerata ± sd) untuk semua dataset yang dibaca
    ringkasan_logit.csv          : median dan kuartil logit video asli dan palsu per konfigurasi dan dataset (tiga seed digabung)
    histogram_logit.png          : histogram logit asli vs palsu, garis putus-putus = ambang 0
    dfdcp_prevalensi_nayak.csv   : (hanya dengan --prevalensi-nayak) akurasi, akurasi seimbang, F1 pada DFDCP yang video palsunya
                                   disubsampel acak (tanpa pengembalian, 1000 undian, seed 0) hingga prevalensi palsu = nilai yang diberikan
    ringkasan_tambahan.txt       : versi teks (kirim file ini)

Catatan membaca TPR@FPR: pada dataset dengan sedikit video asli (mis. Celeb-DF v1: 38), FPR 1% tidak dapat dibedakan dari FPR 0%
(satu video asli salah = 2,6%). Karena itu kolom n_asli ikut disimpan; baca TPR@FPR 1% hanya untuk dataset dengan n_asli >= 100.
AP memakai kelas palsu sebagai positif; pembanding acaknya adalah prevalensi palsu (kolom prev_palsu).
"""
import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

RUNS = Path(os.environ.get("DFB_RUNS", r"D:\FFPP_Output\runs_dfb"))
OUT = Path("analisis_out")

CONFIG = {
    "L16": ["dfb_A", "dfb_A_s1", "dfb_A_s2"],
    "T16": ["dfb_T1", "dfb_T1_s1", "dfb_T1_s2"],
    "L12": ["dfb_D12", "dfb_D12_s1", "dfb_D12_s2"],
    "T12": ["dfb_TD12_s42", "dfb_TD12_s1", "dfb_TD12_s2"],
    "L8": ["dfb_D8", "dfb_D8_s1", "dfb_D8_s2"],
    "T8": ["dfb_TD8_s42", "dfb_TD8_s1", "dfb_TD8_s2"],
}
ALL_DATASETS = ["ffpp", "celebdf", "dfdcp", "celebdf1", "dfdc", "uadfv"]
METRIK = ["auc", "ap", "mcc", "tpr_fpr1", "tpr_fpr5", "fpr", "fnr", "acc", "bal_acc"]


def div(a, b):
    return a / b if b else float("nan")


def tpr_at_fpr(y, s, target):
    """TPR tertinggi dengan FPR <= target (ambang dicari dari kurva ROC; tidak memakai ambang 0)."""
    fpr, tpr, _ = roc_curve(y, s)
    return float(tpr[fpr <= target].max())


def hitung(y, s):
    p = (s >= 0.0).astype(int)
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    fp, fn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    tpr, tnr = div(tp, tp + fn), div(tn, tn + fp)
    penyebut = np.sqrt(float(tp + fp) * float(tp + fn) * float(tn + fp) * float(tn + fn))
    return {
        "n": len(y), "n_asli": int((y == 0).sum()), "n_palsu": int((y == 1).sum()),
        "prev_palsu": float((y == 1).mean()),
        "auc": float(roc_auc_score(y, s)), "ap": float(average_precision_score(y, s)),
        "mcc": div(tp * tn - fp * fn, penyebut),
        "tpr_fpr1": tpr_at_fpr(y, s, 0.01), "tpr_fpr5": tpr_at_fpr(y, s, 0.05),
        "fpr": div(fp, fp + tn), "fnr": div(fn, fn + tp),
        "acc": div(tp + tn, len(y)), "bal_acc": (tpr + tnr) / 2,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


def subsampel_prevalensi(y, s, p, n_draw, rng):
    """Rerata acc, bal_acc, F1, precision, recall pada n_draw subsampel video palsu sehingga proporsi palsu = p (semua video asli dipakai)."""
    asli, palsu = np.where(y == 0)[0], np.where(y == 1)[0]
    n_palsu = int(round(len(asli) * p / (1 - p)))
    if n_palsu > len(palsu):
        raise ValueError(f"video palsu kurang: perlu {n_palsu}, tersedia {len(palsu)}")
    hasil = []
    for _ in range(n_draw):
        idx = np.concatenate([asli, rng.choice(palsu, n_palsu, replace=False)])
        m = hitung_dasar(y[idx], s[idx])
        hasil.append(m)
    return {k: float(np.mean([h[k] for h in hasil])) for k in hasil[0]} | {"n_asli": len(asli), "n_palsu": n_palsu}


def hitung_dasar(y, s):
    p = (s >= 0.0).astype(int)
    tp, tn = int(((p == 1) & (y == 1)).sum()), int(((p == 0) & (y == 0)).sum())
    fp, fn = int(((p == 1) & (y == 0)).sum()), int(((p == 0) & (y == 1)).sum())
    prec, rec, spec = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    return {"acc": div(tp + tn, len(y)), "bal_acc": (rec + spec) / 2, "precision": prec, "recall": rec,
            "f1": div(2 * prec * rec, prec + rec) if (prec == prec and rec == rec) else float("nan")}


def fmt(m, s, d=4):
    return f"{m:.{d}f}±{s:.{d}f}" if np.isfinite(s) else f"{m:.{d}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS, choices=ALL_DATASETS)
    ap.add_argument("--runs", default=str(RUNS), help="folder runs_dfb")
    ap.add_argument("--prevalensi-nayak", type=float, default=None,
                    help="mis. 0.476: subsampel video palsu DFDCP ke prevalensi ini (opsional, untuk menyamakan protokol dengan acuan)")
    ap.add_argument("--n-draw", type=int, default=1000, help="jumlah undian subsampel untuk --prevalensi-nayak")
    a = ap.parse_args()
    runs_dir = Path(a.runs)
    OUT.mkdir(exist_ok=True)

    rows, logit_pool, hilang = [], {}, []
    for cfg, runs in CONFIG.items():
        for seed_i, r in enumerate(runs):
            for d in a.datasets:
                f = runs_dir / r / f"pred_{d}_test.csv"
                if not f.is_file():
                    hilang.append(f"{r}/{f.name}")
                    continue
                df = pd.read_csv(f)
                y = df["label"].to_numpy().astype(int)
                s = df["logit"].to_numpy(dtype=float)
                rows.append({"config": cfg, "seed_ke": seed_i, "run": r, "dataset": d, **hitung(y, s)})
                logit_pool.setdefault((cfg, d), []).append((y, s))
    if not rows:
        raise SystemExit(f"Tidak ada berkas prediksi di {runs_dir}. Set DFB_RUNS atau --runs.")

    pr = pd.DataFrame(rows)
    pr.to_csv(OUT / "per_run_tambahan.csv", index=False)

    agg = []
    for (cfg, d), g in pr.groupby(["config", "dataset"], sort=False):
        row = {"config": cfg, "dataset": d, "n_seed": len(g), "n": int(g["n"].iloc[0]),
               "n_asli": int(g["n_asli"].iloc[0]), "n_palsu": int(g["n_palsu"].iloc[0])}
        for k in METRIK:
            row[k + "_mean"] = g[k].mean()
            row[k + "_sd"] = g[k].std(ddof=1) if len(g) > 1 else float("nan")
        agg.append(row)
    ag = pd.DataFrame(agg)
    ag.to_csv(OUT / "per_konfigurasi_tambahan.csv", index=False)

    # penurunan AUC per seed: P = AUC(FF++) - rerata(AUC Celeb-DF v2, AUC DFDCP); seed dipasangkan menurut urutan run dalam konfigurasi
    teks = [f"Folder prediksi: {runs_dir}", f"Run x dataset terbaca: {len(pr)}", f"Berkas tidak ditemukan: {len(hilang)}"]
    teks += [f"   - {m}" for m in hilang[:60]]
    teks.append("")
    if {"ffpp", "celebdf", "dfdcp"} <= set(a.datasets):
        piv = pr.pivot_table(index=["config", "seed_ke", "run"], columns="dataset", values="auc").reset_index()
        piv["config"] = pd.Categorical(piv["config"], categories=list(CONFIG), ordered=True)
        piv = piv.sort_values(["config", "seed_ke"]).reset_index(drop=True)
        piv["P"] = piv["ffpp"] - piv[["celebdf", "dfdcp"]].mean(axis=1)
        piv["P_celebdf"] = piv["ffpp"] - piv["celebdf"]
        piv["P_dfdcp"] = piv["ffpp"] - piv["dfdcp"]
        piv.to_csv(OUT / "penurunan_auc_per_run.csv", index=False)
        baris_drop = []
        for cfg, g in piv.groupby("config", sort=False, observed=True):
            r = {"config": cfg}
            for k in ["P", "P_celebdf", "P_dfdcp"]:
                r[k + "_mean"], r[k + "_sd"] = g[k].mean(), g[k].std(ddof=1)
                r[k + "_min"], r[k + "_maks"] = g[k].min(), g[k].max()
            baris_drop.append(r)
        pd.DataFrame(baris_drop).to_csv(OUT / "penurunan_auc.csv", index=False)
        teks.append("Penurunan AUC P = AUC FF++ - rerata(AUC Celeb-DF v2, AUC DFDCP); rerata ± sd antar-seed [min, maks]")
        for cfg, g in piv.groupby("config", sort=False, observed=True):
            teks.append(f"  {cfg:4} P={fmt(g['P'].mean(), g['P'].std(ddof=1))}  [{g['P'].min():.4f}, {g['P'].max():.4f}]"
                        f"   terhadap Celeb-DF v2: {fmt(g['P_celebdf'].mean(), g['P_celebdf'].std(ddof=1))}"
                        f"   terhadap DFDCP: {fmt(g['P_dfdcp'].mean(), g['P_dfdcp'].std(ddof=1))}")
        teks.append("")

    # tabel akurasi cross-dataset (dan akurasi seimbang) untuk semua dataset yang terbaca
    akur = []
    for k, judul in [("acc", "Akurasi"), ("bal_acc", "Akurasi seimbang")]:
        for cfg in CONFIG:
            r = {"metrik": judul, "config": cfg}
            for d in a.datasets:
                g = ag[(ag.config == cfg) & (ag.dataset == d)]
                if not g.empty:
                    r[d] = fmt(float(g[k + "_mean"].iloc[0]), float(g[k + "_sd"].iloc[0]), 4)
            akur.append(r)
    ak = pd.DataFrame(akur)
    ak.to_csv(OUT / "tabel_akurasi_crossdataset.csv", index=False)
    teks.append("Tabel akurasi dan akurasi seimbang (rerata±sd antar-seed, ambang logit 0):")
    teks.append(ak.to_string(index=False))
    teks.append("")

    # metrik tambahan per dataset
    for d in a.datasets:
        g = ag[ag.dataset == d]
        if g.empty:
            continue
        teks.append(f"== {d} (n={int(g['n'].iloc[0])}; asli {int(g['n_asli'].iloc[0])} / palsu {int(g['n_palsu'].iloc[0])}) "
                    "rerata±sd antar-seed; FPR dan FNR dihitung per seed lalu dirata-ratakan")
        teks.append(f"{'cfg':4} {'AUC':14} {'AP':14} {'MCC':14} {'TPR@FPR1%':14} {'TPR@FPR5%':14} {'FPR':14} {'FNR':14}")
        for _, r in g.iterrows():
            teks.append(f"{r.config:4} {fmt(r.auc_mean, r.auc_sd):14} {fmt(r.ap_mean, r.ap_sd):14} {fmt(r.mcc_mean, r.mcc_sd):14} "
                        f"{fmt(r.tpr_fpr1_mean, r.tpr_fpr1_sd):14} {fmt(r.tpr_fpr5_mean, r.tpr_fpr5_sd):14} "
                        f"{fmt(r.fpr_mean, r.fpr_sd):14} {fmt(r.fnr_mean, r.fnr_sd):14}")
        teks.append("")


    if a.prevalensi_nayak is not None:
        rng = np.random.default_rng(0)
        baris_n = []
        for cfg, runs in CONFIG.items():
            for r in runs:
                f = runs_dir / r / "pred_dfdcp_test.csv"
                if not f.is_file():
                    continue
                df = pd.read_csv(f)
                m = subsampel_prevalensi(df["label"].to_numpy().astype(int), df["logit"].to_numpy(dtype=float),
                                         a.prevalensi_nayak, a.n_draw, rng)
                baris_n.append({"config": cfg, "run": r, **m})
        bn = pd.DataFrame(baris_n)
        bn.to_csv(OUT / "dfdcp_prevalensi_nayak_per_run.csv", index=False)
        ringkas = []
        for cfg, g in bn.groupby("config", sort=False):
            ringkas.append({"config": cfg, "n_asli": int(g["n_asli"].iloc[0]), "n_palsu": int(g["n_palsu"].iloc[0]),
                            **{k + "_mean": g[k].mean() for k in ["acc", "bal_acc", "f1"]},
                            **{k + "_sd": g[k].std(ddof=1) for k in ["acc", "bal_acc", "f1"]}})
        rn = pd.DataFrame(ringkas)
        rn.to_csv(OUT / "dfdcp_prevalensi_nayak.csv", index=False)
        teks.append(f"DFDCP disubsampel ke prevalensi palsu {a.prevalensi_nayak:.3f} ({a.n_draw} undian, seed 0; semua video asli dipakai); rerata±sd antar-seed")
        teks.append(f"{'cfg':4} {'n asli/palsu':13} {'Akurasi':16} {'Akurasi seimbang':18} {'F1':16}")
        for _, r in rn.iterrows():
            teks.append(f"{r.config:4} {str(r.n_asli) + '/' + str(r.n_palsu):13} {fmt(r.acc_mean, r.acc_sd):16} "
                        f"{fmt(r.bal_acc_mean, r.bal_acc_sd):18} {fmt(r.f1_mean, r.f1_sd):16}")
        teks.append("")

    # distribusi logit
    stat = []
    for (cfg, d), lst in logit_pool.items():
        y = np.concatenate([t[0] for t in lst])
        s = np.concatenate([t[1] for t in lst])
        for nama, m in [("asli", y == 0), ("palsu", y == 1)]:
            q = np.percentile(s[m], [25, 50, 75])
            stat.append({"config": cfg, "dataset": d, "kelas": nama, "n_pengamatan": int(m.sum()), "rerata": float(s[m].mean()),
                         "q1": q[0], "median": q[1], "q3": q[2],
                         "persen_logit_ke_arah_palsu": float((s[m] >= 0).mean() * 100)})
    st = pd.DataFrame(stat)
    st.to_csv(OUT / "ringkasan_logit.csv", index=False)
    teks.append("Median logit (tiga seed digabung); video asli seharusnya negatif, palsu positif:")
    pv = st.pivot_table(index=["dataset", "config"], columns="kelas", values="median", sort=False).round(3)
    teks.append(pv.to_string())
    teks.append("")

    utama = [d for d in ["ffpp", "celebdf", "dfdcp"] if d in a.datasets]
    fig, axes = plt.subplots(len(utama), len(CONFIG), figsize=(3.0 * len(CONFIG), 2.5 * len(utama)), squeeze=False, sharex=True)
    for i, d in enumerate(utama):
        for j, cfg in enumerate(CONFIG):
            ax = axes[i][j]
            if (cfg, d) not in logit_pool:
                ax.axis("off")
                continue
            y = np.concatenate([t[0] for t in logit_pool[(cfg, d)]])
            s = np.clip(np.concatenate([t[1] for t in logit_pool[(cfg, d)]]), -8, 8)
            bins = np.linspace(-8, 8, 33)
            ax.hist(s[y == 0], bins=bins, density=True, alpha=0.6, color="#2F6FDE", label="asli")
            ax.hist(s[y == 1], bins=bins, density=True, alpha=0.6, color="#E8833A", label="palsu")
            ax.axvline(0, color="k", ls="--", lw=1)
            if i == 0:
                ax.set_title(cfg, fontsize=10)
            if j == 0:
                ax.set_ylabel(d, fontsize=10)
            if i == len(utama) - 1:
                ax.set_xlabel("logit video")
            if i == 0 and j == 0:
                ax.legend(fontsize=7)
            ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "histogram_logit.png", dpi=200)
    plt.close(fig)

    txt = "\n".join(teks)
    (OUT / "ringkasan_tambahan.txt").write_text(txt, encoding="utf-8")
    print(txt)
    print(f"\nKeluaran disimpan di: {OUT.resolve()}")


if __name__ == "__main__":
    main()
