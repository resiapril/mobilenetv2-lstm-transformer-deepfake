"""Dataset DeepfakeBench (frame wajah SUDAH di-crop) untuk MobileNetV2+LSTM.

Tidak perlu lagi YuNet / seleksi frame / pool (02, 03, 04, frame_select, frame_pool, preprocess_external):
DeepfakeBench sudah menyediakan frame wajah per video (umumnya 256x256, ~32 frame/video).

Sumber daftar video + split: file JSON DeepfakeBench (FaceForensics++.json, Celeb-DF-v2.json, DFDCP.json).
Env var (opsional):
  DFB_ROOT      default D:\\Deepfakebench          (folder berisi FaceForensics++, Celeb-DF-v2, DFDCP)
  DFB_JSON_DIR  default <DFB_ROOT>\\dataset_json

Inspeksi struktur data:  python dfb_data.py
"""
from __future__ import annotations

import json
import os
import re
import sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    from torch.utils.data import Dataset
except ImportError:            # hanya agar inspeksi/tes logika bisa jalan tanpa torch
    torch = None
    Dataset = object

from augment import ClipAugment

DFB_ROOT = Path(os.environ.get("DFB_ROOT", r"D:\Deepfakebench"))
JSON_DIR = Path(os.environ.get("DFB_JSON_DIR", str(DFB_ROOT / "dataset_json")))
JSON_NAMES = {"ffpp": "FaceForensics++.json", "celebdf": "Celeb-DF-v2.json", "dfdcp": "DFDCP.json",
              "celebdf1": "Celeb-DF-v1.json", "dfdc": "DFDC.json", "uadfv": "UADFV.json"}

N_FRAMES = 10        # panjang klip untuk LSTM
BASE = 256           # ukuran frame DeepfakeBench (tidak di-resize)
CROP = 224           # train: random crop 224 (sama untuk seluruh klip); eval: center crop 224

AUG_CFG = {          # sama dengan config.AUG_CFG, hanya dipakai bila --aug clip
    "flip":   {"p": 0.5},
    "color":  {"p": 0.5, "brightness": 0.2, "contrast": 0.2, "saturation": 0.25, "hue_deg": 8.0},
    "blur":   {"p": 0.3, "sigma": (0.5, 2.0)},
    "downup": {"p": 0.3, "scale": (0.35, 0.85)},
    "noise":  {"p": 0.3, "sigma": (2.0, 8.0)},
    "jpeg":   {"p": 0.5, "quality": (30, 95)},
}


def _natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", str(s))]


@lru_cache(maxsize=None)
def _match_dir(frames_dir: str, name: str):
    """Folder video di disk kadang bernama beda dari JSON (mis. JSON '0000' vs disk '0000_real'): cari kecocokan unik."""
    d = Path(frames_dir)
    if not d.is_dir():
        return None
    c = [x.name for x in d.iterdir() if x.is_dir() and (x.name == name or x.name.startswith(name + "_") or x.name.startswith(name + "."))]
    return c[0] if len(c) == 1 else None


def resolve(p) -> Path:
    """Path frame di JSON (mis. './datasets/FaceForensics++/...') -> path absolut di DFB_ROOT.
    Bila file tidak ada, coba folder video dengan awalan sama (kasus UADFV)."""
    s = str(p).replace("\\", "/")
    if "datasets/" in s:
        s = s.split("datasets/", 1)[1]
    q = Path(s)
    q = q if q.is_absolute() else DFB_ROOT / q
    if q.is_file():
        return q
    alt = _match_dir(str(q.parent.parent), q.parent.name)
    return (q.parent.parent / alt / q.name) if alt else q


COMP_KEYS = ("c23", "c40", "raw")


def _videos(node, split, compression):
    """Turun ke dict {video: info}. FF++ punya level kompresi tambahan (split -> c23 -> video); dataset lain tidak."""
    if isinstance(node, dict) and split not in node and any(k in node for k in COMP_KEYS):
        node = node.get(compression, {})                    # urutan sumber -> kompresi -> split
    node = node.get(split, {}) if isinstance(node, dict) else {}
    if node and all(k in COMP_KEYS for k in node):          # urutan sumber -> split -> kompresi
        node = node.get(compression, {})
    return node


def _describe(top) -> str:
    parts = []
    for s, v in list(top.items())[:6]:
        k2 = list(v.keys())[:6] if isinstance(v, dict) else type(v).__name__
        k3 = list(v[k2[0]].keys())[:5] if isinstance(v, dict) and k2 and isinstance(v[k2[0]], dict) else ""
        parts.append(f"{s}: {k2} -> {k3}")
    return " | ".join(parts)


def load_manifest(name: str, split: str, include=None, compression: str = "c23") -> list[dict]:
    """Daftar video: {video, label (0 real / 1 fake), source, frames[urut alami]}.
    label = 0 bila nama sumber di JSON mengandung 'real' (FF-real, CelebDFv2_real, DFDCP_Real), selain itu 1."""
    path = JSON_DIR / JSON_NAMES[name]
    if not path.is_file():
        raise FileNotFoundError(f"JSON DeepfakeBench tidak ditemukan: {path} (set DFB_JSON_DIR)")
    j = json.loads(path.read_text(encoding="utf-8"))
    top = next(iter(j.values()))
    rows, skipped = [], []
    for source, node in top.items():
        if include is not None and source not in include:
            continue
        for vid, info in _videos(node, split, compression).items():
            if not isinstance(info, dict):
                skipped.append((vid, type(info).__name__))
                continue
            frames = sorted(info.get("frames", []), key=_natkey)
            if not frames:
                continue
            rows.append({"video": f"{source}/{vid}", "label": 0 if "real" in source.lower() else 1,
                         "source": source, "frames": frames})
    if not rows:
        raise RuntimeError(f"tidak ada video untuk {name}/{split} (kompresi {compression}) di {path}. "
                           f"Struktur JSON: {_describe(top)}" + (f" | {len(skipped)} entri bukan dict dilewati, contoh: {skipped[:2]}" if skipped else ""))
    return rows


def dev_rows(name: str, n_per_class: int = 300, seed: int = 0):
    """Set DEV untuk pemilihan konfigurasi: sampel seimbang dari split 'train' dataset target (tidak pernah dipakai melatih),
    setelah membuang video yang juga ada di split 'test' (untuk Celeb-DF jumlahnya bisa besar). Mengembalikan (rows, info)."""
    test_ids = {r["video"] for r in load_manifest(name, "test")}
    allr = load_manifest(name, "train")
    pool = [r for r in allr if r["video"] not in test_ids]
    rng = np.random.default_rng(seed)
    out = []
    for lab in (0, 1):
        cls = [r for r in pool if r["label"] == lab]
        take = sorted(rng.choice(len(cls), min(n_per_class, len(cls)), replace=False).tolist())
        out += [cls[i] for i in take]
    info = {"train_total": len(allr), "dihapus_karena_ada_di_test": len(allr) - len(pool),
            "real": sum(r["label"] == 0 for r in out), "fake": sum(r["label"] == 1 for r in out)}
    return out, info


def limit_rows(name: str, split: str, n_per_class: int, seed: int = 0):
    """Subsampel seimbang (acak, seed tetap) untuk set uji yang sangat besar. Harus dinyatakan di laporan."""
    allr = load_manifest(name, split)
    rng = np.random.default_rng(seed)
    out = []
    for lab in (0, 1):
        cls = [r for r in allr if r["label"] == lab]
        take = sorted(rng.choice(len(cls), min(n_per_class, len(cls)), replace=False).tolist())
        out += [cls[i] for i in take]
    return out, {"total": len(allr), "real": sum(r["label"] == 0 for r in out), "fake": sum(r["label"] == 1 for r in out)}


def preflight(rows, n: int = 30, seed: int = 0) -> list:
    """Cek cepat bahwa frame pertama dari n video acak benar-benar ada di disk; mengembalikan daftar path yang hilang."""
    rng = np.random.default_rng(seed)
    bad = []
    for i in rng.choice(len(rows), min(n, len(rows)), replace=False):
        p = resolve(rows[int(i)]["frames"][0])
        if not p.is_file():
            bad.append(str(p))
    return bad


def sample_train(k: int, T: int, rng) -> list[int]:
    """Satu frame acak per segmen waktu (urut naik). k < T -> ambil dengan pengembalian lalu diurutkan."""
    if k < T:
        return sorted(int(v) for v in rng.integers(0, k, T))
    edges = np.floor(np.linspace(0, k, T + 1)).astype(int)
    return [int(rng.integers(edges[j], edges[j + 1])) for j in range(T)]


def test_windows(k: int, T: int, n_win: int) -> list[list[int]]:
    """n_win klip T frame tersebar merata dengan fase berbeda (deterministik); selalu tepat n_win klip."""
    if k < T:
        w = np.linspace(0, k - 1, T).round().astype(int).tolist()
        return [w] * n_win
    out = []
    for o in range(n_win):
        sub = list(range(o, k, n_win))
        sel = np.linspace(0, len(sub) - 1, T).round().astype(int)
        out.append([sub[i] for i in sel])
    return out


def _read(path: Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)           # BGR uint8
    if img is None:
        raise FileNotFoundError(f"frame tidak terbaca: {path}")
    if img.shape[:2] != (BASE, BASE):                        # DeepfakeBench default sudah 256
        img = cv2.resize(img, (BASE, BASE), interpolation=cv2.INTER_AREA if max(img.shape[:2]) > BASE else cv2.INTER_LINEAR)
    return img


class DFBClips(Dataset):
    """train=True : 1 klip (T,H,W,3), frame acak per segmen, random crop 224, (opsional) augmentasi klip.
       train=False: n_win klip (W,T,H,W,3), center crop 224, tanpa augmentasi; return_index=True menambah indeks baris."""

    def __init__(self, name, split, train=False, augment=False, T=N_FRAMES, n_win=3, include=None, return_index=False, rows=None, crop=CROP):
        if augment and not train:
            raise ValueError("augmentasi hanya untuk train")
        self.rows = rows if rows is not None else load_manifest(name, split, include)
        if not 0 < crop <= BASE:
            raise ValueError(f"crop harus 1..{BASE}")
        self.crop = crop                       # 224 = default; 256 = tanpa crop (frame penuh)
        self.name, self.split, self.train, self.T, self.n_win = name, split, train, T, n_win
        self.aug = ClipAugment(AUG_CFG) if augment else None
        self.return_index = return_index
        self.labels = [r["label"] for r in self.rows]
        self._rng = None

    def __len__(self):
        return len(self.rows)

    def _get_rng(self):
        if self._rng is None:
            seed = torch.initial_seed() % (2 ** 32) if torch is not None else 0
            self._rng = np.random.default_rng(seed)
        return self._rng

    def clip_arrays(self, i):
        r, rng = self.rows[i], self._get_rng()
        k = len(r["frames"])
        if self.train:
            idx_sets = [sample_train(k, self.T, rng)]
            top, left = (int(rng.integers(0, BASE - self.crop + 1)) for _ in range(2))
        else:
            idx_sets = test_windows(k, self.T, self.n_win)
            top = left = (BASE - self.crop) // 2
        cache, clips = {}, []
        for idx in idx_sets:
            frames = []
            for f in idx:
                if f not in cache:
                    cache[f] = _read(resolve(r["frames"][f]))
                frames.append(cache[f][top:top + self.crop, left:left + self.crop])
            if self.aug is not None:
                frames, _ = self.aug([np.ascontiguousarray(x) for x in frames], rng)
            clips.append(np.stack(frames))
        return clips[0] if self.train else np.stack(clips)

    def __getitem__(self, i):
        x = torch.from_numpy(self.clip_arrays(i))
        y = torch.tensor(float(self.rows[i]["label"]), dtype=torch.float32)
        return (x, y, i) if self.return_index else (x, y)


if __name__ == "__main__":
    print(f"DFB_ROOT={DFB_ROOT}\nJSON_DIR={JSON_DIR}")
    rng = np.random.default_rng(0)
    for name, splits in (("ffpp", ("train", "val", "test")), ("celebdf", ("train", "test")), ("dfdcp", ("train", "val", "test")),
                          ("celebdf1", ("train", "test")), ("dfdc", ("train", "val", "test")), ("uadfv", ("train", "test"))):
        for split in splits:
            try:
                rows = load_manifest(name, split)
            except Exception as e:                      # struktur JSON dataset tertentu bisa berbeda; jangan hentikan inspeksi
                print(f"[{name}/{split}] {type(e).__name__}: {str(e)[:300]}")
                continue
            by_src = {}
            for r in rows:
                by_src.setdefault(r["source"], []).append(len(r["frames"]))
            print(f"[{name}/{split}] {len(rows)} video | real={sum(r['label']==0 for r in rows)} fake={sum(r['label']==1 for r in rows)}")
            for s, ks in sorted(by_src.items()):
                print(f"    {s:22s} {len(ks):5d} video | frame/video min={min(ks)} median={int(np.median(ks))} max={max(ks)}")
            bad = 0
            for i in rng.choice(len(rows), min(15, len(rows)), replace=False):
                r = rows[int(i)]
                p = resolve(r["frames"][int(rng.integers(len(r["frames"])))])
                img = cv2.imread(str(p)) if p.is_file() else None
                if img is None:
                    bad += 1
                    print(f"    !! tidak ada/tak terbaca: {p}")
                elif img.shape[:2] != (BASE, BASE):
                    print(f"    (ukuran {img.shape[:2]} akan di-resize ke {BASE}): {p.name}")
            print(f"    cek 15 frame acak: {'OK' if not bad else f'{bad} GAGAL'}")