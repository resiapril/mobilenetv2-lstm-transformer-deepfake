"""Training MobileNetV2+LSTM pada FF++ c23 (DeepfakeBench). Pilih checkpoint HANYA dari val FF++ (AUC level-video).
Celeb-DF-v2 / DFDCP tidak disentuh di sini (zero-shot; dievaluasi sekali dengan eval_dfb.py).

  python train_dfb.py --run-name dfb_A
  python train_dfb.py --run-name dfb_B --aug clip
"""
import os

os.environ.setdefault("TORCH_HOME", r"D:\FFPP_Output\torch_cache")

import argparse
import csv
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler

from dfb_data import DFBClips
from models import build_from_args

RUNS = Path(os.environ.get("DFB_RUNS", r"D:\FFPP_Output\runs_dfb"))


@torch.no_grad()
def predict(model, dl, device, tta=False):
    model.eval()
    logits, ys = [], []
    for x, y, _ in dl:
        B, W = x.shape[:2]
        x = x.to(device, non_blocking=True).flatten(0, 1)                 # (B*W,T,H,W,3)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg = model(x).float()
            if tta:
                lg = (lg + model(x.flip(3)).float()) / 2                   # flip horizontal (dim lebar)
        logits.append(lg.view(B, W).mean(1).cpu())                         # rata-rata logit antar-klip
        ys.append(y)
    return torch.cat(logits).numpy(), torch.cat(ys).numpy()


def train_epoch(model, dl, opt, device):
    model.train()
    lossf = nn.BCEWithLogitsLoss()
    tot, n = 0.0, 0
    for x, y in dl:
        if x.ndim == 6:                                   # mode SBI: (B,2,T,H,W,3) -> (2B,T,H,W,3)
            x, y = x.flatten(0, 1), y.flatten()
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lg = model(x)
        lg = lg.float()
        tgt = y[:, None].expand_as(lg) if lg.ndim == 2 else y            # per-frame (B,T) atau per-klip (B,)
        loss = lossf(lg, tgt)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        tot += loss.item() * y.numel()
        n += y.numel()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", required=True)
    ap.add_argument("--config", default="tuned")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=8, help="klip per batch (x10 frame); turunkan bila OOM")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--aug", default="none", choices=["none", "clip"])
    ap.add_argument("--init-from", default=None, help="muat bobot dari checkpoint (warm start; optimizer di-reset)")
    ap.add_argument("--sched", default="plateau", choices=["plateau", "cosine"])
    ap.add_argument("--n-frozen", type=int, default=16, help="blok backbone yang dibekukan (16 = setting dfb_A; 0 = latih semua)")
    ap.add_argument("--per-frame", action="store_true", help="loss per-frame (logit tiap langkah/token)")
    ap.add_argument("--temporal", default="lstm", choices=["lstm", "transformer", "mean"], help="modul temporal")
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--tf-layers", type=int, default=2)
    ap.add_argument("--tf-heads", type=int, default=4)
    ap.add_argument("--backbone", default="mobilenet_v2", choices=["mobilenet_v2", "efficientnet_b0", "efficientnet_b4"],
                    help="backbone ImageNet; untuk EfficientNet pakai --n-frozen 6 (melatih 3 modul terakhir, setara A)")
    ap.add_argument("--train-data", default="ff", choices=["ff", "sbi"], help="ff: fake asli FF++; sbi: real FF++ + pseudo-fake SBI")
    ap.add_argument("--sbi-repeat", type=int, default=2, help="pasangan SBI per video real per epoch")
    ap.add_argument("--sbi-consistency", default="clip", choices=["clip", "frame"], help="parameter SBI tetap per klip atau acak per frame")
    args = ap.parse_args()

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    device = "cuda"
    run_dir = RUNS / args.run_name
    if (run_dir / "history.csv").exists():
        raise SystemExit(f"{run_dir} sudah berisi hasil; pakai --run-name baru.")
    run_dir.mkdir(parents=True, exist_ok=True)

    val_ds = DFBClips("ffpp", "val", train=False, return_index=True)
    kw = dict(num_workers=args.workers, pin_memory=True, persistent_workers=args.workers > 0)
    if args.train_data == "sbi":
        if args.aug != "none":
            raise SystemExit("--train-data sbi sudah memuat augmentasinya sendiri; pakai --aug none")
        from sbi_data import SBIClips
        train_ds = SBIClips("train", repeat=args.sbi_repeat, consistency=args.sbi_consistency)
        n_real = n_fake = len(train_ds)                      # tiap item = 1 klip real + 1 klip fake
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **kw)   # batch-size = jumlah PASANGAN
    else:
        train_ds = DFBClips("ffpp", "train", train=True, augment=(args.aug == "clip"))
        g = torch.Generator().manual_seed(args.seed)
        lab = torch.tensor(train_ds.labels)
        w = torch.where(lab == 1, 0.5 / (lab == 1).sum(), 0.5 / (lab == 0).sum()).double()
        sampler = WeightedRandomSampler(w, num_samples=len(lab), replacement=True, generator=g)   # real:fake = 50:50 per epoch
        n_real, n_fake = int((lab == 0).sum()), int((lab == 1).sum())
        train_dl = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, **kw)
    # val: worker lebih sedikit & tidak persisten (hemat memori CPU; di Windows tiap worker = 1 proses yang meng-import torch)
    val_dl = DataLoader(val_ds, batch_size=max(1, args.batch_size // 2), shuffle=False,
                        num_workers=min(2, args.workers), pin_memory=True, persistent_workers=False)

    model = build_from_args(vars(args), pretrained=True).to(device)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location=device, weights_only=True))
        print(f"bobot awal dimuat dari {args.init_from}")
    backbone = [p for p in model.cnn.parameters() if p.requires_grad]
    head = [p for n, p in model.named_parameters() if not n.startswith("cnn.") and p.requires_grad]
    groups = [{"params": head, "lr": args.lr_head}]
    if backbone:                                   # n_frozen=19 -> backbone beku total, grup backbone kosong dilewati
        groups.insert(0, {"params": backbone, "lr": args.lr_backbone})
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6) if args.sched == "cosine"
             else torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=2))

    (run_dir / "config.json").write_text(json.dumps({"args": vars(args), "n_train": len(train_ds), "n_real": n_real,
                                                     "n_fake": n_fake, "n_val": len(val_ds), "torch": torch.__version__,
                                                     "trainable_params": sum(p.numel() for p in backbone + head)}, indent=2))
    print(f"[{args.run_name}] train={len(train_ds)} (real {n_real} / fake {n_fake}) val={len(val_ds)} | "
          f"trainable={sum(p.numel() for p in backbone + head):,} | n_frozen={args.n_frozen} per_frame={args.per_frame} temporal={args.temporal}")

    best, best_ep, bad = -1.0, 0, 0
    with open(run_dir / "history.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["epoch", "lr_backbone", "train_loss", "val_auc", "sec"])
        for ep in range(1, args.epochs + 1):
            t0 = time.time()
            loss = train_epoch(model, train_dl, opt, device)
            lg, y = predict(model, val_dl, device)
            auc = float(roc_auc_score(y, lg))
            sched.step() if args.sched == "cosine" else sched.step(auc)
            lr = opt.param_groups[0]["lr"]
            wr.writerow([ep, f"{lr:.3g}", f"{loss:.5f}", f"{auc:.5f}", f"{time.time() - t0:.0f}"]); fh.flush()
            print(f"ep{ep:02d} | train_loss={loss:.4f} | val_AUC={auc:.4f} | lr={lr:.1e} | {time.time() - t0:.0f}s")
            if auc > best:
                best, best_ep, bad = auc, ep, 0
                torch.save(model.state_dict(), run_dir / "best.pt")
            else:
                bad += 1
                if bad >= args.patience:
                    print("early stopping")
                    break
    (run_dir / "summary.json").write_text(json.dumps({"best_epoch": best_ep, "best_val_auc": best}, indent=2))
    print(f"selesai. best epoch={best_ep} val AUC={best:.4f} -> {run_dir}")


if __name__ == "__main__":
    main()