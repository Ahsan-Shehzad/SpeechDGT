from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn


class DiagnosticReadout(nn.Module):
    def __init__(
        self,
        d_model: int,
        hidden_dim: int,
        dropout: float,
        monotonic_weight: float,
    ) -> None:
        super().__init__()
        self.monotonic_weight = monotonic_weight
        self.classifier = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    @staticmethod
    def compute_salience(last_attn_map: torch.Tensor, moment_mask: torch.Tensor) -> torch.Tensor:
        # last_attn_map: [B, H, T, T], cls index is 0, moments start at 1
        salience = last_attn_map[:, :, 0, 1:].mean(dim=1)
        salience = salience * moment_mask

        denom = salience.sum(dim=1, keepdim=True).clamp(min=1e-8)
        salience = salience / denom
        return salience

    @staticmethod
    def top_moments(
        salience: torch.Tensor,
        moment_centers_sec: torch.Tensor,
        moment_mask: torch.Tensor,
        top_k: int,
    ) -> List[List[Dict[str, float]]]:
        out: List[List[Dict[str, float]]] = []
        for b in range(salience.shape[0]):
            valid_idx = torch.where(moment_mask[b])[0]
            if valid_idx.numel() == 0:
                out.append([])
                continue

            local_sal = salience[b, valid_idx]
            k = min(top_k, int(local_sal.numel()))
            top_vals, top_ids = torch.topk(local_sal, k=k, dim=0)
            rows: List[Dict[str, float]] = []
            for value, idx in zip(top_vals.tolist(), top_ids.tolist()):
                real_idx = int(valid_idx[idx].item())
                rows.append(
                    {
                        "moment_index": float(real_idx),
                        "center_sec": float(moment_centers_sec[b, real_idx].item()),
                        "salience": float(value),
                    }
                )
            out.append(rows)
        return out

    @staticmethod
    def build_deletion_mask(
        salience: torch.Tensor,
        moment_mask: torch.Tensor,
        top_r: int,
    ) -> torch.Tensor:
        keep_mask = moment_mask.clone()
        if top_r <= 0:
            return keep_mask

        for b in range(salience.shape[0]):
            valid_idx = torch.where(moment_mask[b])[0]
            if valid_idx.numel() == 0:
                continue
            k = min(top_r, int(valid_idx.numel()))
            local_sal = salience[b, valid_idx]
            _, top_ids = torch.topk(local_sal, k=k, dim=0)
            to_drop = valid_idx[top_ids]
            keep_mask[b, to_drop] = False
        return keep_mask

    def forward(
        self,
        cls_embedding: torch.Tensor,
        last_attn_map: torch.Tensor,
        moment_mask: torch.Tensor,
        moment_centers_sec: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        mono_loss: Optional[torch.Tensor] = None,
        pos_weight: Optional[torch.Tensor] = None,
        threshold: float = 0.5,
        top_k_salience: int = 5,
    ) -> Dict[str, Any]:
        logits = self.classifier(cls_embedding).squeeze(-1)
        probs = torch.sigmoid(logits)
        preds = (probs >= threshold).long()

        salience = self.compute_salience(last_attn_map=last_attn_map, moment_mask=moment_mask)
        top = self.top_moments(
            salience=salience,
            moment_centers_sec=moment_centers_sec,
            moment_mask=moment_mask,
            top_k=top_k_salience,
        )

        payload: Dict[str, Any] = {
            "logits": logits,
            "probs": probs,
            "preds": preds,
            "salience": salience,
            "top_moments": top,
        }

        if labels is not None:
            labels = labels.float()
            if pos_weight is not None:
                loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            else:
                loss_fn = nn.BCEWithLogitsLoss()

            bce_loss = loss_fn(logits, labels)
            mono = mono_loss if mono_loss is not None else torch.zeros_like(bce_loss)
            total_loss = bce_loss + self.monotonic_weight * mono

            payload["loss_bce"] = bce_loss
            payload["loss_mono"] = mono
            payload["loss_total"] = total_loss

        return payload
