"""ViT backbones. Contract: forward(x) -> tokens (B, N+1, D) including CLS.
TinyViT stores per-layer attention (needed for attention rollout).
timm wrapper does NOT expose attention -> rollout unavailable there (documented)."""
import torch, torch.nn as nn


class MHSAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.last_attn = None        # (B, H, N, N) detached, for rollout

    def forward(self, x):
        B, N, D = x.shape
        qkv = self.qkv(x).view(B, N, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn = torch.softmax(q @ k.transpose(-1, -2) * self.dh ** -0.5, dim=-1)
        self.last_attn = attn.detach()
        out = (attn @ v).transpose(1, 2).reshape(B, N, D)
        return self.drop(self.proj(out))


class Block(nn.Module):
    def __init__(self, dim, heads, mlp_ratio, dropout):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MHSAttention(dim, heads, dropout)
        self.mlp = nn.Sequential(nn.Linear(dim, int(dim * mlp_ratio)), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(int(dim * mlp_ratio), dim),
                                 nn.Dropout(dropout))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class TinyViT(nn.Module):
    def __init__(self, img_size=224, patch=16, in_ch=3, dim=192, depth=6,
                 heads=3, mlp_ratio=4.0, dropout=0.1):
        super().__init__()
        assert img_size % patch == 0, f"img {img_size} not divisible by patch {patch}"
        self.n_patches = (img_size // patch) ** 2
        self.patch_embed = nn.Conv2d(in_ch, dim, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, self.n_patches + 1, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        nn.init.trunc_normal_(self.cls, std=0.02)
        self.blocks = nn.ModuleList([Block(dim, heads, mlp_ratio, dropout)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out_dim = dim

    def forward(self, x):                     # (B, 3, H, W) -> (B, N+1, D)
        p = self.patch_embed(x).flatten(2).transpose(1, 2)
        t = torch.cat([self.cls.expand(p.shape[0], -1, -1), p], dim=1) + self.pos
        for b in self.blocks:
            t = b(t)
        return self.norm(t)

    def attention_stack(self):                # list of (B, H, N, N)
        return [b.attn.last_attn for b in self.blocks]


def build_vit_backbone(cfg: dict, img_size: int, in_ch: int = 3):
    if cfg.get("source") == "timm":
        import timm
        m = timm.create_model(cfg.get("timm_name", "vit_tiny_patch16_224"),
                              pretrained=cfg.get("pretrained", True), num_classes=0)

        class TimmViT(nn.Module):
            def __init__(self, net):
                super().__init__()
                self.net, self.out_dim = net, net.embed_dim

            def forward(self, x):
                return self.net.forward_features(x)   # (B, N+1, D) incl CLS
        return TimmViT(m)
    return TinyViT(img_size=img_size, patch=cfg.get("patch", 16), in_ch=in_ch,
                   dim=cfg.get("dim", 192), depth=cfg.get("depth", 6),
                   heads=cfg.get("heads", 3), mlp_ratio=cfg.get("mlp_ratio", 4.0),
                   dropout=cfg.get("dropout", 0.1))


class ViTClassifier(nn.Module):
    """Baseline 3: ViT with CLS head. forward -> (logits, tokens)."""
    def __init__(self, backbone, num_classes, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(nn.LayerNorm(backbone.out_dim), nn.Dropout(dropout),
                                  nn.Linear(backbone.out_dim, num_classes))

    def forward(self, x):
        tokens = self.backbone(x)
        logits = self.head(tokens[:, 0])           # CLS token
        return logits, tokens