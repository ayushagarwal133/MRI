"""
Fusion modules. The cross-attention is implemented from first principles so the
research contribution is transparent (spec 11):

    Q = E_vit W_Q        (queries: ViT tokens)
    K = F_cnn W_K        (keys:   CNN spatial features)
    V = F_cnn W_V        (values: CNN spatial features)
    A = softmax(Q K^T / sqrt(d_h))
    Z = A V
    output = W_O Z       (+ residual from the queries, then LayerNorm)

Shapes: q (B, Nq, D), kv (B, Nk, D) -> fused (B, Nq, D), attn (B, H, Nq, Nk).
NOTE: verify this against the CAFNet paper (10.1038/s41598-025-28636-9) before
calling it a reproduction; deviations go to docs/cafnet_deviations.md.
"""
import torch, torch.nn as nn


class CrossAttentionFusion(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model {d_model} not divisible by heads {n_heads}"
        self.d_model, self.h, self.dh = d_model, n_heads, d_model // n_heads
        self.scale = self.dh ** -0.5
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_out = nn.Linear(d_model, d_model)
        self.norm_q = nn.LayerNorm(d_model)
        self.norm_kv = nn.LayerNorm(d_model)
        self.norm_out = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        self.drop_attn = nn.Dropout(dropout)

    def forward(self, q, kv, return_attn=False):
        # q: (B, Nq, D) ViT tokens; kv: (B, Nk, D) CNN patch features
        assert q.dim() == 3 and kv.dim() == 3, f"expected 3D tokens, got {q.shape}, {kv.shape}"
        assert q.shape[-1] == self.d_model == kv.shape[-1], \
            f"dim mismatch: q {q.shape}, kv {kv.shape}, d_model {self.d_model}"
        assert q.shape[0] == kv.shape[0], "batch mismatch between branches"
        B, Nq, Nk = q.shape[0], q.shape[1], kv.shape[1]

        Q = self.w_q(self.norm_q(q)).view(B, Nq, self.h, self.dh).transpose(1, 2)
        K = self.w_k(self.norm_kv(kv)).view(B, Nk, self.h, self.dh).transpose(1, 2)
        V = self.w_v(self.norm_kv(kv)).view(B, Nk, self.h, self.dh).transpose(1, 2)

        attn = torch.softmax(Q @ K.transpose(-1, -2) * self.scale, dim=-1)  # (B,H,Nq,Nk)
        attn = self.drop_attn(attn)
        out = (attn @ V).transpose(1, 2).reshape(B, Nq, self.d_model)       # Z = A V
        out = self.w_out(self.drop(out))
        fused = self.norm_out(q + out)                                      # residual
        assert fused.shape == (B, Nq, self.d_model)
        if return_attn:
            return fused, attn
        return fused


class ConcatFusion(nn.Module):
    """Ablation C: GAP both branches -> concat. forward -> (B, d_cnn + d_vit)."""
    def __init__(self, d_cnn, d_vit):
        super().__init__()
        self.out_dim = d_cnn + d_vit

    def forward(self, cnn_tokens, vit_tokens):
        assert cnn_tokens.dim() == 3 and vit_tokens.dim() == 3
        return torch.cat([cnn_tokens.mean(1), vit_tokens.mean(1)], dim=-1)