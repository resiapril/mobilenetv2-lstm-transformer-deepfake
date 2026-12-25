"""Evaluasi SEMUA run pada SEMUA dataset (FF++, Celeb-DF v2, DFDCP, Celeb-DF v1, DFDC, UADFV), melewati yang sudah ada.

  python eval_all.py --dry-run                 # lihat pekerjaan yang tertunda tanpa menjalankan
  python eval_all.py                           # jalankan semua yang belum ada (dapat dihentikan dan dilanjutkan)
  python eval_all.py --runs dfb_A dfb_D12      # batasi ke run tertentu
  python eval_all.py --with-dev                # sekaligus set dev Celeb-DF v2 dan DFDCP
  python eval_all.py --limit-per-class 300     # subsampel seimbang untuk dataset besar (DFDC); samakan dengan evaluasi sebelumnya

Pekerjaan per run (hanya yang berkas prediksinya belum ada):
  test   : eval_dfb.py --run R                                   -> pred_{ffpp,celebdf,dfdcp}_test.csv
  extra  : eval_dfb.py --run R --extra --limit-per-class N       -> pred_{celebdf1,dfdc,uadfv}_test.csv
  val    : eval_dfb.py --run R --val-only                        -> pred_ffpp_val.csv (untuk ambang dari validasi FF++)
  dev    : eval_dfb.py --run R --dev (opsional)                  -> pred_{celebdf,dfdcp}_dev.csv

Catatan:
  * Jalankan di jendela PowerShell TANPA variabel DFB_ROOT / DFB_JSON_DIR (salinan SSD hanya berisi FF++). Skrip ini menghapus kedua variabel
    itu untuk proses anak, kecuali dengan --keep-env.
  * Run SBI (dfb_S*) turut dievaluasi hanya demi kelengkapan pelaporan hasil negatif, setelah keputusan dibuat berdasarkan set dev.
  * Jangan memilih model berdasarkan keluaran skrip ini; semua run dilaporkan.
  * Perkiraan waktu pada HDD: beberapa menit per run untuk tiga dataset inti dan beberapa menit lagi untuk tiga dataset tambahan.
"""
import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

RUNS = Path(os.environ.get("DFB_RUNS", r"D:\FFPP_Output\runs_dfb"))
CORE = ["ffpp", "celebdf", "dfdcp"]
EXTRA = ["celebdf1", "dfdc", "uadfv"]
HERE = Path(__file__).resolve().parent


def has(run, d, split="test"):
    return any((RUNS / run / f"pred_{d}_{split}{s}.csv").is_file() for s in ("", "_best"))


def jobs_for(run, a):
    base = [sys.executable, str(HERE / "eval_dfb.py"), "--run", run]
    j = []
    if not all(has(run, d) for d in CORE):
        j.append(("test", base))
    if not all(has(run, d) for d in EXTRA):
        j.append(("extra", base + ["--extra", "--limit-per-class", str(a.limit_per_class)]))
    if not has(run, "ffpp", "val"):
        j.append(("val", base + ["--val-only"]))
    if a.with_dev and not all(has(run, d, "dev") for d in ("celebdf", "dfdcp")):
        j.append(("dev", base + ["--dev"]))
    return j


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=None)
    ap.add_argument("--exclude", default="smoke")
    ap.add_argument("--limit-per-class", type=int, default=300)
    ap.add_argument("--with-dev", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-env", action="store_true")
    a = ap.parse_args()

    runs = [d.name for d in sorted(RUNS.iterdir()) if d.is_dir() and (d / "best.pt").is_file()
            and not (a.exclude and re.search(a.exclude, d.name)) and (not a.runs or d.name in a.runs)]
    plan = [(r, k, c) for r in runs for k, c in jobs_for(r, a)]
    print(f"{len(runs)} run ditemukan; {len(plan)} pekerjaan tertunda.")
    for r, k, _ in plan:
        print(f"  tertunda: {r:16s} {k}")
    if a.dry_run or not plan:
        return
    env = dict(os.environ)
    if not a.keep_env:
        for k in ("DFB_ROOT", "DFB_JSON_DIR"):
            env.pop(k, None)
    log = (RUNS / "eval_all_log.txt").open("a", encoding="utf-8")
    t_all = time.time()
    for n, (r, k, cmd) in enumerate(plan, 1):
        t0 = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(HERE))
        ok = p.returncode == 0
        auc = [ln.strip() for ln in p.stdout.splitlines() if "AUC=" in ln and "per sumber" not in ln]
        print(f"[{n}/{len(plan)}] {r} {k}: {'selesai' if ok else 'GAGAL'} ({time.time() - t0:.0f} dtk)")
        for ln in auc:
            print("      " + ln.split("|")[0])
        log.write(f"=== {r} {k} rc={p.returncode}\n{p.stdout}\n{p.stderr[-2000:] if not ok else ''}\n")
        log.flush()
        if not ok:
            print("      " + (p.stderr.strip().splitlines() or ["(tanpa pesan galat)"])[-1])
    print(f"selesai dalam {(time.time() - t_all) / 60:.1f} menit; log: {RUNS / 'eval_all_log.txt'}")


if __name__ == "__main__":
    main()
