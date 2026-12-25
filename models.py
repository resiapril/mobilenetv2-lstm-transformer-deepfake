"""Backbone ImageNet + modul temporal. Input klip (B,T,H,W,3) uint8 BGR -> logit.

backbone  : "mobilenet_v2" (default; perilaku dfb_A) | "efficientnet_b0" | "efficientnet_b4"  (torchvision, bobot ImageNet)

temporal = "lstm"        : LSTM 1 lapis (perilaku dfb_A; default)
           "transformer" : Transformer encoder kecil (CLS token, posisi dipelajari) - saran future work paper
           "mean"        : tanpa modul temporal (logit per-frame dirata-rata) - batas bawah ablasi
n_frozen  : jumlah modul `features` dari awal yang dibekukan. MobileNetV2: 19 modul (16 = setting dfb_A, melatih 3 modul terakhir).
            EfficientNet-B0/B4: 9 modul (stem, 7 stage MBConv, conv 1x1 akhir); 6 = melatih 3 modul terakhir (setara A secara posisi).
            0 = semua dilatih. Nilai di atas jumlah modul ditolak.
per_frame : False -> satu logit per klip; True -> logit per langkah/token (train: (B,T); eval: rata-rata -> (B,))
"""
import torch
import torch.nn as nn
from torchvision.models import (EfficientNet_B0_Weights, EfficientNet_B4_Weights, MobileNet_V2_Weights, efficientnet_b0,
                                efficientnet_b4, mobilenet_v2)

BACKBONES = {   # nama -> (konstruktor, bobot ImageNet, jumlah kanal keluaran features)
    "mobilenet_v2": (mobilenet_v2, MobileNet_V2_Weights.IMAGENET1K_V1, 1280),
    "efficientnet_b0": (efficientnet_b0, EfficientNet_B0_Weights.IMAGENET1K_V1, 1280),
    "efficientnet_b4": (efficientnet_b4, EfficientNet_B4_Weights.IMAGENET1K_V1, 1792),
}

MODEL_CFG = {
    "baseline": dict(hidden=64, dense=64, p_in=0.0, p1=0.4, p2=0.3),
    "tuned": dict(hidden=64, dense=128, p_in=0.3, p1=0.3, p2=0.2),
}
TRAIN_CFG = {
    "baseline": dict(batch_size=8, epochs=30, es_patience=5, lr_patience=2, lr=1e-4),
    "tuned": dict(batch_size=16, epochs=50, es_patience=6, lr_patience=2, lr=1e-4),
}


class MobileNetV2LSTM(nn.Module):          # nama dipertahankan agar kompatibel; kini mendukung modul temporal lain
    def __init__(self, hidden=64, dense=64, p_in=0.0, p1=0.4, p2=0.3, n_frozen=16, pretrained=True, per_frame=False,
                 temporal="lstm", d_model=128, n_layers=2, n_heads=4, backbone="mobilenet_v2"):
        super().__init__()
        assert temporal in ("lstm", "transformer", "mean")
        if backbone not in BACKBONES:
            raise ValueError(f"backbone tak dikenal: {backbone!r}; pilihan {list(BACKBONES)}")
        ctor, w, feat_dim = BACKBONES[backbone]
        self.cnn = ctor(weights=w if pretrained else None).features      # MobileNetV2: 19 modul; EfficientNet: 9 modul
        if not 0 <= n_frozen <= len(self.cnn):
            raise ValueError(f"n_frozen={n_frozen} di luar 0..{len(self.cnn)} untuk backbone {backbone}")
        self.backbone, self.feat_dim = backbone, feat_dim
        self.n_frozen, self.per_frame, self.temporal = n_frozen, per_frame, temporal
        for p in self.cnn[:n_frozen].parameters():
            p.requires_grad = False
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.in_drop = nn.Dropout(p_in)
        if temporal == "lstm":
            self.lstm = nn.LSTM(feat_dim, hidden, batch_first=True)
            feat = hidden
        elif temporal == "transformer":
            self.proj = nn.Sequential(nn.LayerNorm(feat_dim), nn.Linear(feat_dim, d_model))
            self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
            self.pos = nn.Parameter(torch.zeros(1, 33, d_model))               # CLS + sampai 32 frame
            nn.init.trunc_normal_(self.cls, std=0.02)
            nn.init.trunc_normal_(self.pos, std=0.02)
            layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=0.1,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.tf = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
            self.tf_norm = nn.LayerNorm(d_model)
            feat = d_model
        else:
            self.proj = nn.Linear(feat_dim, hidden)
            feat = hidden
        self.head = nn.Sequential(nn.Dropout(p1), nn.Linear(feat, dense), nn.ReLU(),
                                  nn.Dropout(p2), nn.Linear(dense, 1))

    def train(self, mode: bool = True):
        super().train(mode)
        self.cnn[:self.n_frozen].eval()      # modul beku seluruhnya mode inference (BN, dan stochastic depth pada EfficientNet); setara perilaku lama pada MobileNetV2
        return self

    def forward(self, x):
        B, T, H, W, _ = x.shape
        x = x.flip(-1).permute(0, 1, 4, 2, 3).reshape(B * T, 3, H, W).float() / 255.0   # BGR->RGB, (B*T,3,H,W)
        x = (x - self.mean) / self.std
        f = self.cnn(x).mean((2, 3)).view(B, T, -1)       # global average pooling -> (B, T, feat_dim)
        with torch.autocast(device_type="cuda", enabled=False):    # modul temporal selalu fp32 (kecil & stabil)
            f = self.in_drop(f.float())
            if self.temporal == "lstm":
                out, _ = self.lstm(f)
                if not self.per_frame:
                    return self.head(out[:, -1]).squeeze(1)
                tok = out                                                  # (B,T,H)
            elif self.temporal == "transformer":
                z = torch.cat([self.cls.expand(B, -1, -1), self.proj(f)], 1) + self.pos[:, :T + 1]
                z = self.tf_norm(self.tf(z))                               # (B,T+1,d)
                if not self.per_frame:
                    return self.head(z[:, 0]).squeeze(1)                   # token CLS
                tok = z[:, 1:]
            else:
                tok = self.proj(f)                                         # (B,T,H)
            logits = self.head(tok).squeeze(-1)                            # (B,T)
            if self.per_frame and self.training:
                return logits
            return logits.mean(1)                                          # eval / per_frame=False: rata-rata antar-frame


def build_model(config_name: str, pretrained: bool = True, **overrides) -> MobileNetV2LSTM:
    return MobileNetV2LSTM(pretrained=pretrained, **{**MODEL_CFG[config_name], **overrides})


def build_from_args(ra: dict, pretrained: bool = False) -> MobileNetV2LSTM:
    """Bangun model dari dict argumen run (config.json['args']); run lama tanpa kunci baru -> default dfb_A."""
    return build_model(ra.get("config", "tuned"), pretrained=pretrained, n_frozen=ra.get("n_frozen", 16),
                       per_frame=ra.get("per_frame", False), temporal=ra.get("temporal", "lstm"),
                       d_model=ra.get("d_model", 128), n_layers=ra.get("tf_layers", 2), n_heads=ra.get("tf_heads", 4),
                       backbone=ra.get("backbone", "mobilenet_v2"))