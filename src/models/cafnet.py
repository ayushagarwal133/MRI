"""CAFNet (CNN + ViT + cross-attention) and the concat ablation.
All forward() return (logits, cache); cache feeds explainability."""
import torch, torch.nn as nn

from .cnn import build_cnn_backbone, CNNClassifier
from .vit import build_vit_backbone, ViTClassifier
from .fusion import CrossAttentionFusion, ConcatFusion


class CAFNet(nn.Module):
    def __init__(self, cfg: dict, num_classes: int, image_size: int):
        super().__init__()
        c = cfg["model"]
        self.cnn = build_cnn_backbone({**c.get("cnn", {}), "in_ch": 3})
        self.vit = build_vit_backbone(c.get("vit", {}), img_size=image_size)
        d = c["fusion"]["d_model"]
        self.cnn_proj = nn.Conv2d(self.cnn.out_channels, d, 1)
        self.vit_proj = (nn.Linear(self.vit.out_dim, d)
                         if self.vit.out_dim != d else nn.Identity())
        self.fusion = CrossAttentionFusion(d, c["fusion"]["n_heads"],
                                           c["fusion"].get("dropout", 0.1))
        h = c.get("head", {})
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Dropout(h.get("dropout", 0.3)),
                                  nn.Linear(d, h.get("hidden", 256)), nn.GELU(),
                                  nn.Dropout(h.get("dropout", 0.3)),
                                  nn.Linear(h.get("hidden", 256), num_classes))

    def forward(self, x):
        fmap = self.cnn(x)                                   # (B, Cc, h, w)
        cnn_tokens = self.cnn_proj(fmap).flatten(2).transpose(1, 2)   # (B, Nc, D)
        vit_tokens = self.vit_proj(self.vit(x))              # (B, Nv+1, D)
        assert cnn_tokens.dim() == 3 and vit_tokens.dim() == 3
        fused, attn = self.fusion(vit_tokens, cnn_tokens, return_attn=True)
        logits = self.head(fused.mean(dim=1))
        cache = {"cnn_featmap": fmap, "cnn_tokens": cnn_tokens,
                 "vit_tokens": vit_tokens, "fusion_attn": attn}
        return logits, cache

    @property
    def target_layer(self):
        return self.cnn.target_layer


class ConcatHybrid(nn.Module):
    """Ablation C: identical branches, simple concatenation instead of attention."""
    def __init__(self, cfg: dict, num_classes: int, image_size: int):
        super().__init__()
        c = cfg["model"]
        self.cnn = build_cnn_backbone({**c.get("cnn", {}), "in_ch": 3})
        self.vit = build_vit_backbone(c.get("vit", {}), img_size=image_size)
        d = c["fusion"]["d_model"]
        self.cnn_proj = nn.Conv2d(self.cnn.out_channels, d, 1)
        self.vit_proj = (nn.Linear(self.vit.out_dim, d)
                         if self.vit.out_dim != d else nn.Identity())
        self.fusion = ConcatFusion(d, d)
        h = c.get("head", {})
        self.head = nn.Sequential(nn.LayerNorm(self.fusion.out_dim),
                                  nn.Dropout(h.get("dropout", 0.3)),
                                  nn.Linear(self.fusion.out_dim, h.get("hidden", 256)),
                                  nn.GELU(), nn.Linear(h.get("hidden", 256), num_classes))

    def forward(self, x):
        fmap = self.cnn(x)
        cnn_tokens = self.cnn_proj(fmap).flatten(2).transpose(1, 2)
        vit_tokens = self.vit_proj(self.vit(x))
        logits = self.head(self.fusion(cnn_tokens, vit_tokens))
        return logits, {"cnn_featmap": fmap, "vit_tokens": vit_tokens}

    @property
    def target_layer(self):
        return self.cnn.target_layer


def build_model(cfg: dict) -> nn.Module:
    m = cfg["model"]
    n, size = m["num_classes"], cfg["data"]["image_size"]
    name = m["name"]
    if name == "cnn":
        return CNNClassifier(build_cnn_backbone({**m.get("cnn", {}), "in_ch": 3}), n)
    if name == "vit":
        return ViTClassifier(build_vit_backbone(m.get("vit", {}), img_size=size), n)
    if name == "concat":
        return ConcatHybrid(cfg, n, size)
    if name == "cafnet":
        return CAFNet(cfg, n, size)
    raise ValueError(f"Unknown model '{name}'")


def model_logits(model, x):
    """Uniform interface: models return (logits, cache) or logits."""
    out = model(x)
    return out[0] if isinstance(out, tuple) else out