"""Cek history.csv (log epoch) 6 konfigurasi x 3 seed; opsional gabung jadi satu CSV.
  python cek_log.py                 # tampilkan tabel ada/tidak + jumlah epoch
  python cek_log.py --gabung        # tulis semua_log_epoch.csv (kolom: konfigurasi, seed, run, + isi history.csv)
Folder run: env DFB_RUNS atau --runs."""
import argparse, os
from pathlib import Path
import pandas as pd

CONFIGS = {"L16": "dfb_A", "T16": "dfb_T1", "L12": "dfb_D12", "T12": "dfb_TD12", "L8": "dfb_D8", "T8": "dfb_TD8"}
SEEDS = {"42": ["{g}", "{g}_s42"], "1": ["{g}_s1"], "2": ["{g}_s2"]}   # seed 42: dfb_A atau dfb_TD12_s42

ap = argparse.ArgumentParser()
ap.add_argument("--runs", default=os.environ.get("DFB_RUNS", r"D:\FFPP_Output\runs_dfb"))
ap.add_argument("--gabung", action="store_true")
a = ap.parse_args()
root, frames, found = Path(a.runs), [], 0
print(f"{'':5s}{'seed 42':>22s}{'seed 1':>22s}{'seed 2':>22s}")
for code, g in CONFIGS.items():
    cells = []
    for seed, pats in SEEDS.items():
        hit = next((p for name in pats for p in [root / name.format(g=g) / "history.csv"] if p.is_file()), None)
        if hit is None:
            cells.append("-- TIDAK ADA --")
            continue
        h = pd.read_csv(hit)
        found += 1
        cells.append(f"{hit.parent.name} ({len(h)} ep)")
        frames.append(h.assign(konfigurasi=code, seed=int(seed), run=hit.parent.name))
    print(f"{code:5s}" + "".join(f"{c:>22s}" for c in cells))
print(f"\nditemukan {found} dari 18 history.csv")
if a.gabung and frames:
    df = pd.concat(frames, ignore_index=True)
    cols = ["konfigurasi", "seed", "run"] + [c for c in df.columns if c not in ("konfigurasi", "seed", "run")]
    out = root.parent / "semua_log_epoch.csv"
    df[cols].to_csv(out, index=False)
    print("ditulis:", out)
