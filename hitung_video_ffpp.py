"""Hitung jumlah video FF++ per split dan per kelas dari JSON DeepfakeBench, lalu bandingkan dengan split resmi FF++
untuk menemukan video yang hilang. HANYA MEMBACA, tanpa GPU.

Contoh (PowerShell):
    python hitung_video_ffpp.py --json "D:\\Deepfakebench\\dataset_json\\FaceForensics++.json" --splits-dir "D:\\folder_split"

--splits-dir berisi train.json, val.json, test.json dari repositori FaceForensics (daftar pasangan id video asli).
Tanpa --splits-dir, skrip hanya menghitung jumlah video per split dan sumber.
Split resmi: setiap pasangan [a, b] menghasilkan 2 video asli (a, b) dan, untuk tiap metode (DF, F2F, FS, NT), 2 video palsu (a_b, b_a).
"""
import argparse
import json
from pathlib import Path

SUMBER = ["FF-real", "FF-DF", "FF-F2F", "FF-FS", "FF-NT"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, help="FaceForensics++.json dari DeepfakeBench")
    ap.add_argument("--splits-dir", default=None, help="folder berisi train.json, val.json, test.json (split resmi)")
    ap.add_argument("--compression", default="c23")
    a = ap.parse_args()

    ds = json.loads(Path(a.json).read_text(encoding="utf-8"))["FaceForensics++"]
    c = a.compression
    split_ada = sorted({sp for s in SUMBER if s in ds for sp in ds[s]})
    baris = [f"Kompresi: {c}", ""]
    baris.append(f"{'split':6} " + " ".join(f"{s:>8}" for s in SUMBER) + f" {'asli':>6} {'palsu':>6} {'total':>6}")
    for sp in ["train", "val", "test"]:
        if sp not in split_ada:
            continue
        n = {s: len(ds[s][sp][c]) for s in SUMBER if s in ds and sp in ds[s] and c in ds[s][sp]}
        asli = n.get("FF-real", 0)
        palsu = sum(v for k, v in n.items() if k != "FF-real")
        baris.append(f"{sp:6} " + " ".join(f"{n.get(s, 0):>8}" for s in SUMBER) + f" {asli:>6} {palsu:>6} {asli + palsu:>6}")

    if a.splits_dir:
        baris += ["", "Perbandingan dengan split resmi (harapan = 2 x jumlah pasangan untuk asli; 2 x 4 x pasangan untuk palsu):"]
        for sp in ["train", "val", "test"]:
            f = Path(a.splits_dir) / f"{sp}.json"
            if not f.is_file():
                baris.append(f"  {sp}: {f} tidak ditemukan")
                continue
            pasangan = json.loads(f.read_text(encoding="utf-8"))
            harap = {"FF-real": {x for p in pasangan for x in p}}
            for s in SUMBER[1:]:
                harap[s] = {f"{x}_{y}" for p in pasangan for x, y in (p, p[::-1])}
            total_harap = sum(len(v) for v in harap.values())
            total_ada = 0
            for s in SUMBER:
                ada = set(ds[s][sp][c].keys()) if s in ds and sp in ds[s] and c in ds[s][sp] else set()
                total_ada += len(ada)
                hilang = sorted(harap[s] - ada)
                lebih = sorted(ada - harap[s])
                baris.append(f"  {sp:5} {s:7} harapan={len(harap[s]):5} ada={len(ada):5} hilang={hilang if hilang else '-'}"
                             + (f" kelebihan={lebih}" if lebih else ""))
            baris.append(f"  {sp:5} total harapan={total_harap} ada={total_ada} selisih={total_harap - total_ada}")
    txt = "\n".join(baris)
    print(txt)
    Path("hitung_video_ffpp_hasil.txt").write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    main()
