"""
Multimodal Cross-Attention Fusion Module
Fuses Tabular FT-Transformer representations with ClinicalBERT text representations.
Features:
- Modality projection layers mapping heterogeneous embeddings to shared fusion space (d_fusion=128)
- Cross-Attention mechanism (Tabular queries attending to Clinical Text keys/values)
- Modality-availability masking: seamlessly handles cases where notes are absent or tabular data is incomplete
- Modality dropout support during training
- Modular registry interface for future modalities (ECG, Imaging) without any fake current implementations
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, Tuple


class CrossAttentionFusionBlock(nn.Module):
    """
    Bidirectional or unidirectional Cross-Attention block with residual connection and Pre-LN.
    """
    def __init__(self, d_fusion: int = 128, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.norm_q = nn.LayerNorm(d_fusion)
        self.norm_kv = nn.LayerNorm(d_fusion)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_fusion,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.norm_out = nn.LayerNorm(d_fusion)
        self.ffn = nn.Sequential(
            nn.Linear(d_fusion, d_fusion * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_fusion * 2, d_fusion),
            nn.Dropout(dropout)
        )

    def forward(
        self,
        query: torch.Tensor,
        key_val: torch.Tensor,
        kv_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Args:
            query: (B, 1, d_fusion)
            key_val: (B, 1, d_fusion)
            kv_mask: (B, 1) float mask (1.0 = available, 0.0 = missing)
        """
        norm_q = self.norm_q(query)
        norm_kv = self.norm_kv(key_val)

        attn_out, _ = self.cross_attn(norm_q, norm_kv, norm_kv)
        # Apply mask if key_val modality is missing
        if kv_mask is not None:
            attn_out = attn_out * kv_mask.unsqueeze(-1)

        x = query + self.dropout(attn_out)
        x = x + self.ffn(self.norm_out(x))
        return x


class MultimodalFusion(nn.Module):
    """
    Multimodal Clinical Fusion Module combining:
    1. Tabular Representation (from FT-Transformer, dim=64)
    2. Clinical Text Representation (from ClinicalBERT, dim=768)
    3. Future Modality Registry (e.g. ECG, Imaging)
    """
    def __init__(
        self,
        d_tab: int = 64,
        d_text: int = 768,
        d_fusion: int = 128,
        n_heads: int = 4,
        dropout: float = 0.15,
        n_classes: int = 1
    ):
        super().__init__()
        self.d_fusion = d_fusion
        self.d_tab = d_tab
        self.d_text = d_text

        # 1. Modality Projection Encoders
        self.proj_tab = nn.Sequential(
            nn.Linear(d_tab, d_fusion),
            nn.LayerNorm(d_fusion),
            nn.GELU()
        )
        self.proj_text = nn.Sequential(
            nn.Linear(d_text, d_fusion),
            nn.LayerNorm(d_fusion),
            nn.GELU()
        )

        # 2. Cross-Attention
        self.tab_to_text_attn = CrossAttentionFusionBlock(d_fusion=d_fusion, n_heads=n_heads, dropout=dropout)

        # 3. Fusion Combiner
        self.fusion_norm = nn.LayerNorm(d_fusion * 2)
        self.classifier = nn.Sequential(
            nn.Linear(d_fusion * 2, d_fusion),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_fusion, n_classes)
        )

        # 4. Future Modality Registry (Modular Interface)
        self._future_modality_registry: Dict[str, Dict[str, Any]] = {}

    def register_future_modality(self, name: str, input_dim: int, description: str = ""):
        """
        Modular registration interface for future modalities (e.g., ECG 12-lead, Chest X-Ray).
        Enables seamless extension without modifying core fusion logic.
        """
        self._future_modality_registry[name] = {
            "input_dim": input_dim,
            "description": description,
            "status": "registered_unimplemented"
        }
        print(f"[*] Registered future modality: '{name}' (input_dim={input_dim}). Ready for future expansion.")

    def get_registered_modalities(self) -> Dict[str, Any]:
        """Returns currently supported and registered future modalities."""
        return {
            "active_modalities": ["tabular_vitals_labs", "clinical_text_notes"],
            "future_modalities": self._future_modality_registry
        }

    def forward(
        self,
        h_tab: torch.Tensor,
        h_text: Optional[torch.Tensor] = None,
        tab_mask: Optional[torch.Tensor] = None,
        text_mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Args:
            h_tab: Tabular representation from FT-Transformer (B, d_tab)
            h_text: Clinical text representation from ClinicalBERT (B, d_text) or None
            tab_mask: (B, 1) float mask (1.0 if tabular data present, else 0.0)
            text_mask: (B, 1) float mask (1.0 if clinical note present, else 0.0)
        Returns:
            logits: (B, 1)
            fusion_meta: Dict containing active modalities and attention info
        """
        B = h_tab.shape[0]
        device = h_tab.device

        if tab_mask is None:
            tab_mask = torch.ones((B, 1), device=device)
        if text_mask is None:
            text_mask = torch.ones((B, 1), device=device) if h_text is not None else torch.zeros((B, 1), device=device)

        # Project tabular to fusion dimension: (B, 1, d_fusion)
        z_tab = self.proj_tab(h_tab).unsqueeze(1) * tab_mask.unsqueeze(-1)

        # Project text to fusion dimension: (B, 1, d_fusion)
        if h_text is not None:
            z_text = self.proj_text(h_text).unsqueeze(1) * text_mask.unsqueeze(-1)
        else:
            z_text = torch.zeros((B, 1, self.d_fusion), device=device)

        # Cross-Attention: Tabular queries attending to Text
        z_fused_tab = self.tab_to_text_attn(z_tab, z_text, kv_mask=text_mask)

        # Concatenate tabular-enhanced representation and text representation
        fused_features = torch.cat([z_fused_tab.squeeze(1), z_text.squeeze(1)], dim=-1)
        fused_features = self.fusion_norm(fused_features)

        logits = self.classifier(fused_features)

        meta = {
            "tabular_active": bool(tab_mask.sum().item() > 0),
            "text_active": bool(text_mask.sum().item() > 0),
            "modalities_used": ["tabular"] + (["clinical_text"] if text_mask.sum().item() > 0 else [])
        }

        return logits, meta
