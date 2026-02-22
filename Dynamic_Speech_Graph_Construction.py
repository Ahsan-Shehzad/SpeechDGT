from __future__ import annotations

import math
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class FeatureInteractionLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=True)

        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        # h: [B, N, D, d]
        bsz, n_win, n_feat, _ = h.shape
        residual = h

        q = self.q_proj(h).view(bsz, n_win, n_feat, self.num_heads, self.head_dim)
        k = self.k_proj(h).view(bsz, n_win, n_feat, self.num_heads, self.head_dim)
        v = self.v_proj(h).view(bsz, n_win, n_feat, self.num_heads, self.head_dim)

        q = q.permute(0, 1, 3, 2, 4)  # [B, N, H, D, Dh]
        k = k.permute(0, 1, 3, 2, 4)
        v = v.permute(0, 1, 3, 2, 4)

        attn_logits = torch.einsum("bnhid,bnhjd->bnhij", q, k) / math.sqrt(self.head_dim)
        attn = torch.softmax(attn_logits, dim=-1)
        attn = self.dropout(attn)

        out = torch.einsum("bnhij,bnhjd->bnhid", attn, v)
        out = out.permute(0, 1, 3, 2, 4).contiguous().view(bsz, n_win, n_feat, self.d_model)
        out = self.out_proj(out)
        out = self.dropout(out)

        return self.norm(residual + out)


class FeatureInteractionEncoder(nn.Module):
    def __init__(self, d_total: int, d: int, gat_layers: int, gat_heads: int, dropout: float) -> None:
        super().__init__()
        self.d_total = d_total
        self.d = d
        self.node_proj = nn.Linear(1, d)
        self.layers = nn.ModuleList(
            [FeatureInteractionLayer(d_model=d, num_heads=gat_heads, dropout=dropout) for _ in range(gat_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, N, D]
        if x.ndim != 3:
            raise ValueError(f"Expected x with shape [B, N, D], got {x.shape}")
        h = self.node_proj(x.unsqueeze(-1))  # [B, N, D, d]
        for layer in self.layers:
            h = layer(h)
        z = h.mean(dim=2)  # [B, N, d]
        return z


class CognitiveMomentLearner(nn.Module):
    def __init__(
        self,
        d: int,
        d_b: int,
        k_max: int,
        tau: float,
        hop_sec: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.d = d
        self.d_b = d_b
        self.k_max = k_max
        self.tau = tau
        self.hop_sec = hop_sec

        self.query = nn.Parameter(torch.randn(k_max, d) * 0.02)
        self.key_proj = nn.Linear(d, d)
        self.value_proj = nn.Linear(d, d)
        self.attn_dropout = nn.Dropout(dropout)

        self.transition_mlp = nn.Sequential(
            nn.Linear(3, d_b),
            nn.ReLU(),
            nn.Linear(d_b, d_b),
        )

    def _compute_k(self, duration_sec: torch.Tensor) -> torch.Tensor:
        k = torch.ceil(duration_sec / self.tau).long()
        k = torch.clamp(k, min=1, max=self.k_max)
        return k

    def forward(
        self,
        z: torch.Tensor,
        window_mask: torch.Tensor,
        duration_sec: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # z: [B, N, d], window_mask: [B, N], duration_sec: [B]
        bsz, n_win, _ = z.shape
        device = z.device

        k_per_sample = self._compute_k(duration_sec=duration_sec)

        q = self.query.unsqueeze(0).expand(bsz, -1, -1)  # [B, Kmax, d]
        k = self.key_proj(z)  # [B, N, d]
        v = self.value_proj(z)  # [B, N, d]

        scores = torch.einsum("bkd,bnd->bkn", q, k) / math.sqrt(self.d)
        scores = scores.masked_fill(~window_mask.unsqueeze(1), -1e9)

        a = torch.softmax(scores, dim=-1)
        a = torch.nan_to_num(a, nan=0.0)
        a = self.attn_dropout(a)

        m = torch.einsum("bkn,bnd->bkd", a, v)  # [B, Kmax, d]

        t_idx = torch.arange(1, n_win + 1, device=device, dtype=z.dtype).view(1, 1, n_win)
        centers = self.hop_sec * torch.sum(a * t_idx, dim=-1)  # [B, Kmax]

        moment_index = torch.arange(self.k_max, device=device).unsqueeze(0)
        moment_mask = moment_index < k_per_sample.unsqueeze(1)

        m = m * moment_mask.unsqueeze(-1)
        centers = centers * moment_mask

        if self.k_max > 1:
            mono_diff = F.relu(centers[:, :-1] - centers[:, 1:]).pow(2)
            mono_mask = moment_mask[:, :-1] & moment_mask[:, 1:]
            mono_loss = (mono_diff * mono_mask).sum() / mono_mask.sum().clamp(min=1)
        else:
            mono_loss = torch.zeros((), device=device, dtype=z.dtype)

        if self.k_max > 1:
            m_cur = m[:, :-1, :]
            m_next = m[:, 1:, :]
            delta_c = centers[:, 1:] - centers[:, :-1]
            delta_m = torch.norm(m_next - m_cur, p=2, dim=-1)
            delta_cos = 1.0 - F.cosine_similarity(m_next, m_cur, dim=-1, eps=1e-8)

            transition_attr = torch.stack([delta_c, delta_m, delta_cos], dim=-1)
            transition_mask = (moment_mask[:, 1:] & moment_mask[:, :-1]).unsqueeze(-1)
            transition_attr = transition_attr * transition_mask
            transition_embed = self.transition_mlp(transition_attr) * transition_mask
        else:
            transition_attr = torch.zeros((bsz, 0, 3), dtype=z.dtype, device=device)
            transition_embed = torch.zeros((bsz, 0, self.d_b), dtype=z.dtype, device=device)

        return {
            "moment_embeddings": m,
            "moment_centers_sec": centers,
            "moment_mask": moment_mask,
            "moment_attn": a,
            "transition_attr": transition_attr,
            "transition_embed": transition_embed,
            "mono_loss": mono_loss,
            "k_per_sample": k_per_sample,
        }


class DynamicSpeechGraphConstruction(nn.Module):
    def __init__(
        self,
        d_total: int,
        d: int,
        gat_layers: int,
        gat_heads: int,
        d_b: int,
        k_max: int,
        tau: float,
        hop_sec: float,
        dropout: float,
    ) -> None:
        super().__init__()
        self.feature_encoder = FeatureInteractionEncoder(
            d_total=d_total,
            d=d,
            gat_layers=gat_layers,
            gat_heads=gat_heads,
            dropout=dropout,
        )
        self.moment_learner = CognitiveMomentLearner(
            d=d,
            d_b=d_b,
            k_max=k_max,
            tau=tau,
            hop_sec=hop_sec,
            dropout=dropout,
        )

    def forward(
        self,
        x: torch.Tensor,
        window_mask: torch.Tensor,
        duration_sec: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        z = self.feature_encoder(x)
        moment_payload = self.moment_learner(z=z, window_mask=window_mask, duration_sec=duration_sec)
        return {
            "window_embeddings": z,
            **moment_payload,
        }
