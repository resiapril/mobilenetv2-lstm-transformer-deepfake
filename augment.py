"""Augmentasi degradasi KONSISTEN SATU KLIP untuk training (hanya split train; val/test tidak pernah diaugmentasi).

Tujuan: menutup gap domain FF++ C23 -> DFDC/Celeb-DF (kompresi, resolusi, warna berbeda) tanpa mengubah model.

Satu set parameter diambil SEKALI per klip lalu dipakai pada ke-10 frame, supaya selisih antar frame tetap
menggambarkan konten video (bukan artefak augmentasi yang berbeda tiap frame). Satu-satunya yang berbeda antar
frame adalah realisasi noise Gaussian (sigma-nya sama), karena noise sensor memang independen per frame.

Urutan operasi meniru jalur degradasi nyata:  flip -> warna -> blur -> down/up-scale -> noise -> JPEG.
Masukan/keluaran: list ndarray uint8 BGR (H, W, 3) -- sama dengan keluaran ffpp_dataset sebelum jadi tensor.
Tanpa torch: dapat diuji di mesin tanpa GPU.

Catatan keterbatasan: PNG yang disimpan pipeline sudah berupa crop wajah ter-resize (128/224 px), jadi degradasi
diterapkan SETELAH crop. Itu hanya pendekatan dari degradasi yang di dunia nyata terjadi pada video sumber.
"""
from __future__ import annotations

import cv2
import numpy as np

_DOWN_INTERP = (cv2.INTER_AREA, cv2.INTER_LINEAR)
_UP_INTERP = (cv2.INTER_LINEAR, cv2.INTER_CUBIC)


def _active(rng, cfg):
    return bool(cfg) and rng.random() < float(cfg.get("p", 0.0))


def sample_params(cfg: dict, rng: np.random.Generator) -> dict:
    """Ambil parameter satu klip. Operasi yang tidak aktif bernilai None."""
    prm = {k: None for k in ("flip", "color", "blur", "downup", "noise", "jpeg")}
    c = cfg.get("flip")
    prm["flip"] = True if _active(rng, c) else None
    c = cfg.get("color")
    if _active(rng, c):
        prm["color"] = {"brightness": float(rng.uniform(-c["brightness"], c["brightness"])),
                        "contrast": float(rng.uniform(-c["contrast"], c["contrast"])),
                        "saturation": float(rng.uniform(-c["saturation"], c["saturation"])),
                        "hue_deg": float(rng.uniform(-c["hue_deg"], c["hue_deg"]))}
    c = cfg.get("blur")
    if _active(rng, c):
        prm["blur"] = {"sigma": float(rng.uniform(*c["sigma"]))}
    c = cfg.get("downup")
    if _active(rng, c):
        prm["downup"] = {"scale": float(rng.uniform(*c["scale"])),
                         "down": int(rng.integers(len(_DOWN_INTERP))), "up": int(rng.integers(len(_UP_INTERP)))}
    c = cfg.get("noise")
    if _active(rng, c):
        prm["noise"] = {"sigma": float(rng.uniform(*c["sigma"]))}
    c = cfg.get("jpeg")
    if _active(rng, c):
        lo, hi = c["quality"]
        prm["jpeg"] = {"quality": int(rng.integers(int(lo), int(hi) + 1))}
    return prm


def _color(img, p):
    x = img.astype(np.float32)
    x *= 1.0 + p["brightness"]
    mean = x.mean()
    x = (x - mean) * (1.0 + p["contrast"]) + mean
    gray = x @ np.array([0.114, 0.587, 0.299], dtype=np.float32)          # BGR -> luma
    x = gray[..., None] + (x - gray[..., None]) * (1.0 + p["saturation"])
    x = np.clip(x, 0, 255).astype(np.uint8)
    if abs(p["hue_deg"]) > 1e-6:
        hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + int(round(p["hue_deg"] / 2.0))) % 180).astype(np.uint8)
        x = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return x


def apply_params(frames, prm: dict, rng: np.random.Generator):
    """Terapkan `prm` yang SAMA ke semua frame. rng hanya dipakai untuk realisasi noise per frame."""
    out = []
    for img in frames:
        x = img
        if prm["flip"]:
            x = np.ascontiguousarray(x[:, ::-1])
        if prm["color"]:
            x = _color(x, prm["color"])
        if prm["blur"]:
            x = cv2.GaussianBlur(x, (0, 0), prm["blur"]["sigma"])
        if prm["downup"]:
            h, w = x.shape[:2]
            s = prm["downup"]["scale"]
            small = cv2.resize(x, (max(2, int(round(w * s))), max(2, int(round(h * s)))),
                               interpolation=_DOWN_INTERP[prm["downup"]["down"]])
            x = cv2.resize(small, (w, h), interpolation=_UP_INTERP[prm["downup"]["up"]])
        if prm["noise"]:
            noise = rng.normal(0.0, prm["noise"]["sigma"], x.shape).astype(np.float32)
            x = np.clip(x.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        if prm["jpeg"]:
            ok, buf = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, prm["jpeg"]["quality"]])
            if not ok:
                raise RuntimeError("cv2.imencode JPEG gagal")
            x = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        out.append(x)
    return out


class ClipAugment:
    """Pemakaian: aug = ClipAugment(cfg); frames, prm = aug(frames, rng)."""

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def __call__(self, frames, rng: np.random.Generator):
        prm = sample_params(self.cfg, rng)
        shapes = [f.shape for f in frames]
        out = apply_params(frames, prm, rng)
        assert [o.shape for o in out] == shapes and all(o.dtype == np.uint8 for o in out)
        return out, prm
