"""Metrik setara tabel paper (AUC, Acc, Precision, Recall, F1 + TP/TN/FP/FN) dari prediksi eval_dfb.py - tanpa GPU.
  python metrics_table.py --runs dfb_A dfb_A2 dfb_C            (split test)
  python metrics_table.py --runs dfb_A dfb_S1 --split dev
Definisi (sama dengan Eq. 3-7 & Tabel 6 paper): kelas positif = FAKE, threshold tetap 0,5 pada sigmoid(rata-rata logit video).
bal_acc = (recall + specificity)/2 -> pembanding akurasi yang adil bila kelas tidak seimbang (matriks konfusi paper ~seimbang).
acc_majority = akurasi bila selalu menebak kelas mayoritas (acc di bawah ini = tidak lebih baik dari menebak buta).
precision_bal / f1_bal = precision & F1 bila prevalensi dibuat 50:50 (precision/F1 biasa naik-turun mengikuti rasio kelas)."""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

RUNS = Path(os.environ.get("DFB_RUNS", r"D:\FFPP_Output\runs_dfb"))


def youden_logit(y, logit) -> float:
    """Threshold (pada skala logit) yang memaksimalkan balanced accuracy (Youden J)."""
    fpr, tpr, thr = roc_curve(np.asarray(y).astype(int), np.asarray(logit, dtype=float))
    t = float(thr[int(np.argmax(tpr - fpr))])
    return t if np.isfinite(t) else 0.0


def all_metrics(y, logit, thr=0.5, thr_logit=None) -> dict:
    y = np.asarray(y).astype(int)
    logit = np.asarray(logit, dtype=float)
    prob = 1.0 / (1.0 + np.exp(-logit))
    pred = (logit >= thr_logit).astype(int) if thr_logit is not None else (prob > thr).astype(int)
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    div = lambda a, b: a / b if b else 0.0
    prec, rec, spec = div(tp, tp + fp), div(tp, tp + fn), div(tn, tn + fp)
    f1 = div(2 * prec * rec, prec + rec)
    prec_r, f1_r = div(tn, tn + fn), 0.0                       # kelas real sebagai positif (untuk F1 makro)
    f1_r = div(2 * prec_r * spec, prec_r + spec)
    prec_b = div(rec, rec + (1 - spec))                       # precision bila kelas dibuat 50:50 (pembanding adil dgn test seimbang)
    return {"auc": float(roc_auc_score(y, logit)), "acc": div(tp + tn, len(y)), "bal_acc": (rec + spec) / 2,
            "thr_logit": float(thr_logit) if thr_logit is not None else 0.0,
            "acc_majority": max(int((y == 1).sum()), int((y == 0).sum())) / len(y),      # akurasi bila menebak kelas mayoritas
            "precision": prec, "recall": rec, "f1": f1, "precision_bal": prec_b, "f1_bal": div(2 * prec_b * rec, prec_b + rec),
            "f1_macro": (f1 + f1_r) / 2, "specificity": spec,
            "tp": tp, "tn": tn, "fp": fp, "fn": fn}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--suffix", default="")
    ap.add_argument("--datasets", nargs="+", default=None, choices=["ffpp", "celebdf", "dfdcp", "celebdf1", "dfdc", "uadfv"])
    ap.add_argument("--thr", default="0.5", choices=["0.5", "src", "dev", "oracle"],
                    help="0.5: tetap | src: dari FF++ val (zero-shot sah) | dev: dari set dev target (label target terpisah dari test; WAJIB dinyatakan) | "
                         "oracle: dari label test = BATAS ATAS, bukan hasil yang boleh dilaporkan")
    a = ap.parse_args()
    if a.split == "dev" and a.thr != "0.5":
        raise SystemExit("--thr selain 0.5 hanya untuk split test")
    sets = tuple(a.datasets) if a.datasets else (("ffpp", "celebdf", "dfdcp") if a.split == "test" else ("celebdf", "dfdcp"))
    banner = {"0.5": "threshold tetap 0,5", "src": "threshold dari FF++ val (Youden), zero-shot",
              "dev": "threshold dari set DEV target (label target terpisah dari test) - nyatakan di laporan",
              "oracle": "!!! BATAS ATAS: threshold dipilih dengan label TEST. JANGAN dilaporkan sebagai hasil !!!"}[a.thr]
    pct = ["auc", "acc", "acc_majority", "bal_acc", "precision", "recall", "f1", "precision_bal", "f1_bal", "f1_macro"]
    allrows = []
    for data in sets:
        rows = []
        for r in a.runs:
            f = RUNS / r / f"pred_{data}_{a.split}{a.suffix}.csv"
            if not f.is_file():
                print(f"(lewati {r}: {f.name} belum ada)")
                continue
            d = pd.read_csv(f)
            t = None
            if a.thr == "oracle":
                t = youden_logit(d["label"], d["logit"])
            elif a.thr in ("src", "dev"):
                ref = RUNS / r / ("pred_ffpp_val.csv" if (a.thr == "src" or data == "ffpp") else f"pred_{data}_dev.csv")
                if not ref.is_file():
                    print(f"(lewati {r}/{data}: {ref.name} belum ada)")
                    continue
                dd = pd.read_csv(ref)
                t = youden_logit(dd["label"], dd["logit"])
            m = all_metrics(d["label"], d["logit"], thr_logit=t)
            rows.append({"run": r, "dataset": data, **m})
        if not rows:
            continue
        df = pd.DataFrame(rows)
        allrows.append(df)
        show = df.copy()
        show[pct] = (show[pct] * 100).round(2)
        print(f"\n{data}/{a.split}  (nilai dalam %; positif = FAKE; {banner})")
        print(show[["run"] + pct + ["thr_logit", "tp", "tn", "fp", "fn"]].round({"thr_logit": 2}).to_string(index=False))
    if allrows:
        out = RUNS / f"metrics_{a.split}{a.suffix}{'' if a.thr == '0.5' else '_thr-' + a.thr}.csv"
        pd.concat(allrows).to_csv(out, index=False)
        print(f"\ntersimpan: {out}")