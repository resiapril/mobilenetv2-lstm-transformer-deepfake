"""Evaluasi zero-shot: FF++ test (in-dataset), Celeb-DF-v2 test, DFDCP test. Jalankan SEKALI setelah run dipilih dari val FF++.

  python eval_dfb.py --run dfb_A
Metrik utama: AUC level-video (rata-rata logit dari 3 klip x 10 frame). Akurasi/BalAcc @0.5 hanya informasi
(threshold TIDAK di-tune pada dataset target).
"""
import os

os.environ.setdefault("TORCH_HOME", r"D:\FFPP_Output\torch_cache")

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from torch.utils.data import DataLoader

from dfb_data import DFBClips, dev_rows, limit_rows
from models import build_from_args
from metrics_table import all_metrics
from train_dfb import RUNS, predict

SETS = [("ffpp", "test"), ("celebdf", "test"), ("dfdcp", "test")]
EXTRA = [("celebdf1", "test"), ("dfdc", "test"), ("uadfv", "test")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default="tuned")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tta", action="store_true", help="rata-rata dengan versi flip horizontal")
    ap.add_argument("--dev", action="store_true", help="evaluasi pada set DEV (sampel split train Celeb-DF & DFDCP, tanpa video test) untuk memilih konfigurasi")
    ap.add_argument("--dev-n", type=int, default=300, help="video per kelas pada set dev")
    ap.add_argument("--val-only", action="store_true", help="hanya FF++ val (untuk memilih threshold dari domain sumber)")
    ap.add_argument("--extra", action="store_true", help="uji tambahan: Celeb-DF-v1, DFDC, UADFV (split test; dilewati bila JSON tidak ada)")
    ap.add_argument("--ckpt", default="best.pt", help="checkpoint relatif terhadap folder run (mis. last.pt, ckpt/ep30.pt) atau path absolut")
    ap.add_argument("--tag", default="", help="akhiran nama berkas keluaran (mis. _last) agar beberapa checkpoint satu run tidak saling menimpa")
    ap.add_argument("--limit-per-class", type=int, default=0, help="subsampel seimbang per kelas untuk set --extra yang besar (0 = semua)")
    args = ap.parse_args()

    device = "cuda"
    run_dir = RUNS / args.run
    cfg_path = run_dir / "config.json"
    ra = json.loads(cfg_path.read_text())["args"] if cfg_path.is_file() else {}      # run lama: default n_frozen=16, last-step
    model = build_from_args(ra).to(device)
    ck = Path(args.ckpt)
    ck = ck if ck.is_absolute() else run_dir / ck
    print(f"checkpoint: {ck}")
    model.load_state_dict(torch.load(ck, map_location=device, weights_only=True))

    targets = []
    if args.dev:
        for name in ("celebdf", "dfdcp"):
            rows, info = dev_rows(name, args.dev_n)
            print(f"[dev {name}] {info}")
            targets.append((name, "dev", DFBClips(name, "train", train=False, return_index=True, rows=rows)))
    elif args.val_only:
        targets = [("ffpp", "val", DFBClips("ffpp", "val", train=False, return_index=True))]
    elif args.extra:
        for n, s in EXTRA:
            try:
                if args.limit_per_class:
                    rows, info = limit_rows(n, s, args.limit_per_class)
                    print(f"[{n}/{s}] subsampel seimbang: {info}")
                    ds = DFBClips(n, s, train=False, return_index=True, rows=rows)
                else:
                    ds = DFBClips(n, s, train=False, return_index=True)
            except (FileNotFoundError, RuntimeError, KeyError) as ex:
                print(f"(lewati {n}/{s}: {str(ex)[:200]})")
                continue
            targets.append((n, s, ds))
    else:
        targets = [(n, s, DFBClips(n, s, train=False, return_index=True)) for n, s in SETS]

    results = {}
    for name, split, ds in targets:
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers, pin_memory=True)
        logit, y = predict(model, dl, device, tta=args.tta)
        y = y.astype(int)
        if len(set(y.tolist())) < 2:
            print(f"(lewati {name}/{split}: hanya satu kelas)")
            continue
        src = np.array([r["source"] for r in ds.rows])
        res = {"n_videos": len(y), "n_real": int((y == 0).sum()), "n_fake": int((y == 1).sum()),
               **all_metrics(y, logit), "auc_per_fake_source": {}}
        for s in sorted(set(src[y == 1])):
            m = (y == 0) | (src == s)
            res["auc_per_fake_source"][str(s)] = float(roc_auc_score(y[m], logit[m]))
        results[f"{name}/{split}"] = res
        pd.DataFrame({"video": [r["video"] for r in ds.rows], "source": src, "label": y, "logit": logit}) \
            .to_csv(run_dir / f"pred_{name}_{split}{args.tag}{'_tta' if args.tta else ''}.csv", index=False)
        print(f"{name}/{split}: AUC={res['auc']*100:.2f} | Acc={res['acc']*100:.2f} | BalAcc={res['bal_acc']*100:.2f} | "
              f"P={res['precision']*100:.2f} R={res['recall']*100:.2f} F1={res['f1']*100:.2f} | TP/TN/FP/FN={res['tp']}/{res['tn']}/{res['fp']}/{res['fn']} | "
              f"real={res['n_real']} fake={res['n_fake']}")
        print(f"    AUC per sumber fake: { {k: round(v, 3) for k, v in res['auc_per_fake_source'].items()} }")
    (run_dir / ("eval_results" + ("_dev" if args.dev else "") + ("_val" if args.val_only else "") + ("_extra" if args.extra else "") + ("_tta" if args.tta else "") + args.tag + ".json")).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()