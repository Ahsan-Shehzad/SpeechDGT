from __future__ import annotations

import math
from typing import Dict, Tuple

import torch
import torch.nn as nn


class MomentAwareSelfAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_b: int,
        rel_time_clip: int,
        rel_time_bin_size_sec: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError("d_model must be divisible by num_heads")

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.d_b = d_b
        self.rel_time_clip = rel_time_clip
        self.rel_time_bin_size_sec = rel_time_bin_size_sec

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.rel_time_embedding = nn.Embedding(2 * rel_time_clip + 1, d_model)
        self.w_time = nn.Parameter(torch.randn(num_heads, d_model) * 0.02)
        self.w_trans = nn.Parameter(torch.randn(num_heads, d_b) * 0.02)

        self.dropout = nn.Dropout(dropout)

    def _time_bias(self, moment_centers_sec: torch.Tensor) -> torch.Tensor:
        # moment_centers_sec: [B, K]
        bsz, k_mom = moment_centers_sec.shape
        device = moment_centers_sec.device

        if k_mom == 0:
            return torch.zeros((bsz, self.num_heads, 1, 1), device=device)

        c_i = moment_centers_sec.unsqueeze(2)  # [B, K, 1]
        c_j = moment_centers_sec.unsqueeze(1)  # [B, 1, K]
        delta = c_j - c_i

        bins = torch.round(delta / self.rel_time_bin_size_sec).long()
        bins = bins.clamp(min=-self.rel_time_clip, max=self.rel_time_clip)
        bins = bins + self.rel_time_clip

        rho = self.rel_time_embedding(bins)  # [B, K, K, d_model]
        time_bias = torch.einsum("hd,bijd->bhij", self.w_time, rho)

        full = torch.zeros((bsz, self.num_heads, k_mom + 1, k_mom + 1), device=device)
        full[:, :, 1:, 1:] = time_bias
        return full

    def _transition_path_embed(self, transition_embed: torch.Tensor, k_mom: int) -> torch.Tensor:
        # transition_embed: [B, K-1, d_b]
        bsz = transition_embed.shape[0]
        device = transition_embed.device

        if k_mom <= 1:
            return torch.zeros((bsz, k_mom, k_mom, self.d_b), device=device)

        prefix = torch.zeros((bsz, k_mom, self.d_b), device=device, dtype=transition_embed.dtype)
        prefix[:, 1:, :] = torch.cumsum(transition_embed[:, : k_mom - 1, :], dim=1)

        p_i = prefix.unsqueeze(2)  # [B, K, 1, d_b]
        p_j = prefix.unsqueeze(1)  # [B, 1, K, d_b]

        idx = torch.arange(k_mom, device=device)
        cond = idx.view(1, k_mom, 1) <= idx.view(1, 1, k_mom)
        path = torch.where(cond.unsqueeze(-1), p_j - p_i, p_i - p_j)
        return path

    def _transition_bias(self, transition_embed: torch.Tensor, k_mom: int) -> torch.Tensor:
        # transition_embed: [B, K-1, d_b]
        bsz = transition_embed.shape[0]
        device = transition_embed.device

        if k_mom == 0:
            return torch.zeros((bsz, self.num_heads, 1, 1), device=device)

        path_embed = self._transition_path_embed(transition_embed=transition_embed, k_mom=k_mom)
        trans_bias = torch.einsum("hd,bijd->bhij", self.w_trans, path_embed)

        full = torch.zeros((bsz, self.num_heads, k_mom + 1, k_mom + 1), device=device)
        full[:, :, 1:, 1:] = trans_bias
        return full

    def forward(
        self,
        x: torch.Tensor,
        moment_centers_sec: torch.Tensor,
        transition_embed: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: [B, T, d_model], attn_mask: [B, T]
        bsz, t_len, _ = x.shape
        k_mom = t_len - 1

        q = self.q_proj(x).view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, t_len, self.num_heads, self.head_dim).transpose(1, 2)

        logits = torch.einsum("bhid,bhjd->bhij", q, k) / math.sqrt(self.head_dim)
        logits = logits + self._time_bias(moment_centers_sec=moment_centers_sec)
        logits = logits + self._transition_bias(transition_embed=transition_embed, k_mom=k_mom)

        key_padding_mask = ~attn_mask
        logits = logits.masked_fill(key_padding_mask[:, None, None, :], -1e9)

        attn = torch.softmax(logits, dim=-1)
        attn = self.dropout(attn)
        attn = attn * attn_mask[:, None, :, None]

        out = torch.einsum("bhij,bhjd->bhid", attn, v)
        out = out.transpose(1, 2).contiguous().view(bsz, t_len, self.d_model)
        out = self.out_proj(out)
        out = self.dropout(out)
        out = out * attn_mask.unsqueeze(-1)

        return out, attn


class MomentAwareTransformerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        d_b: int,
        rel_time_clip: int,
        rel_time_bin_size_sec: float,
        dropout: float,
        ffn_multiplier: int,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.attn = MomentAwareSelfAttention(
            d_model=d_model,
            num_heads=num_heads,
            d_b=d_b,
            rel_time_clip=rel_time_clip,
            rel_time_bin_size_sec=rel_time_bin_size_sec,
            dropout=dropout,
        )

        ffn_dim = d_model * ffn_multiplier
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_dim, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        moment_centers_sec: torch.Tensor,
        transition_embed: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_map = self.attn(
            x=self.norm1(x),
            moment_centers_sec=moment_centers_sec,
            transition_embed=transition_embed,
            attn_mask=attn_mask,
        )
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        x = x * attn_mask.unsqueeze(-1)
        return x, attn_map


class DynamicSpeechGraphTransformer(nn.Module):
    def __init__(
        self,
        d_in: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_b: int,
        rel_time_clip: int,
        rel_time_bin_size_sec: float,
        dropout: float,
        ffn_multiplier: int,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Linear(d_in, d_model)
        self.input_norm = nn.LayerNorm(d_model)
        self.input_dropout = nn.Dropout(dropout)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)

        self.layers = nn.ModuleList(
            [
                MomentAwareTransformerBlock(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_b=d_b,
                    rel_time_clip=rel_time_clip,
                    rel_time_bin_size_sec=rel_time_bin_size_sec,
                    dropout=dropout,
                    ffn_multiplier=ffn_multiplier,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(
        self,
        moment_embeddings: torch.Tensor,
        moment_centers_sec: torch.Tensor,
        transition_embed: torch.Tensor,
        moment_mask: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        # moment_embeddings: [B, K, d_in]
        bsz, k_mom, _ = moment_embeddings.shape
        u = self.input_proj(moment_embeddings)
        u = self.input_dropout(self.input_norm(u))

        cls = self.cls_token.expand(bsz, -1, -1)
        x = torch.cat([cls, u], dim=1)  # [B, K+1, d_model]

        cls_mask = torch.ones((bsz, 1), dtype=torch.bool, device=moment_mask.device)
        attn_mask = torch.cat([cls_mask, moment_mask], dim=1)  # [B, K+1]

        last_attn_map = None
        for layer in self.layers:
            x, last_attn_map = layer(
                x=x,
                moment_centers_sec=moment_centers_sec,
                transition_embed=transition_embed,
                attn_mask=attn_mask,
            )

        cls_embedding = x[:, 0, :]
        return {
            "hidden_states": x,
            "cls_embedding": cls_embedding,
            "last_attn_map": last_attn_map,
            "extended_mask": attn_mask,
        }
