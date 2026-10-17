"""
FT-Transformer (Feature Tokenizer Transformer) for Structured Clinical Data
Based on 'Revisiting Deep Learning Models for Tabular Data' (Gorishniy et al., NeurIPS 2021).
Designed for clinical risk prediction (Sepsis screening / deterioration) with:
- Numerical feature tokenization (linear projection per continuous feature)
- Categorical feature embedding (lookup per category)
- Learnable [CLS] token
- Multi-Head Self-Attention layers with Pre-LayerNorm & residual connections
- Representation output for multimodal fusion
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class NumericalFeatureTokenizer(nn.Module):
    """
    Transforms continuous numerical features into d-dimensional token embeddings.
    For each feature j: e_j = x_j * W_j + b_j  (W_j in R^d, b_j in R^d).
    """
    def __init__(self, n_features: int, d_token: int):
        super().__init__()
        self.n_features = n_features
        self.d_token = d_token
        # Weight shape: (n_features, d_token), Bias shape: (n_features, d_token)
        self.weight = nn.Parameter(torch.Tensor(n_features, d_token))
        self.bias = nn.Parameter(torch.Tensor(n_features, d_token))
        self.reset_parameters()

    def reset_parameters(self):
        # Kaiming uniform initialization per feature
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_num: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_num: Tensor of shape (batch_size, n_features)
        Returns:
            Tensor of shape (batch_size, n_features, d_token)
        """
        # x_num: (B, N) -> (B, N, 1)
        # weight: (N, D) -> (1, N, D)
        # bias: (N, D) -> (1, N, D)
        return x_num.unsqueeze(-1) * self.weight.unsqueeze(0) + self.bias.unsqueeze(0)


class CategoricalFeatureTokenizer(nn.Module):
    """
    Transforms discrete categorical features into d-dimensional embeddings.
    """
    def __init__(self, cardinalities: list[int], d_token: int):
        super().__init__()
        self.embeddings = nn.ModuleList([
            nn.Embedding(cardinality, d_token) for cardinality in cardinalities
        ])
        for emb in self.embeddings:
            nn.init.normal_(emb.weight, std=0.02)

    def forward(self, x_cat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_cat: LongTensor of shape (batch_size, n_cat_features)
        Returns:
            Tensor of shape (batch_size, n_cat_features, d_token)
        """
        tokens = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
        return torch.stack(tokens, dim=1)


class TransformerEncoderBlock(nn.Module):
    """
    Standard Pre-LayerNorm Transformer Block for Tabular data.
    """
    def __init__(self, d_token: int, n_heads: int, d_ffn: int, dropout: float = 0.1):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_token)
        self.mha = nn.MultiheadAttention(
            embed_dim=d_token,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_token)
        self.ffn = nn.Sequential(
            nn.Linear(d_token, d_ffn),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ffn, d_token),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # Pre-LN Self-Attention
        norm_x = self.norm1(x)
        attn_out, _ = self.mha(norm_x, norm_x, norm_x, key_padding_mask=key_padding_mask)
        x = x + self.dropout1(attn_out)

        # Pre-LN FFN
        x = x + self.ffn(self.norm2(x))
        return x


class FTTransformer(nn.Module):
    """
    Full FT-Transformer Model:
    Tokenizes numerical + categorical clinical features, adds [CLS] token,
    processes with L transformer blocks, and produces prediction logit and embedding representation.
    """
    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: list[int],
        d_token: int = 64,
        n_blocks: int = 3,
        n_heads: int = 4,
        ffn_factor: float = 4.0,
        dropout: float = 0.1,
        n_classes: int = 1
    ):
        super().__init__()
        self.d_token = d_token
        self.n_num_features = n_num_features
        self.n_cat_features = len(cat_cardinalities)

        # Tokenizers
        self.num_tokenizer = NumericalFeatureTokenizer(n_num_features, d_token) if n_num_features > 0 else None
        self.cat_tokenizer = CategoricalFeatureTokenizer(cat_cardinalities, d_token) if cat_cardinalities else None

        # [CLS] token
        self.cls_token = nn.Parameter(torch.empty(1, 1, d_token))
        nn.init.normal_(self.cls_token, std=0.02)

        # Transformer blocks
        d_ffn = int(d_token * ffn_factor)
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(d_token=d_token, n_heads=n_heads, d_ffn=d_ffn, dropout=dropout)
            for _ in range(n_blocks)
        ])

        # Output head
        self.norm_final = nn.LayerNorm(d_token)
        self.head = nn.Sequential(
            nn.Linear(d_token, d_token // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_token // 2, n_classes)
        )

    def extract_features(
        self,
        x_num: Optional[torch.Tensor] = None,
        x_cat: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Returns the [CLS] representation embedding (batch_size, d_token).
        Used by the Multimodal Fusion module.
        """
        batch_size = x_num.shape[0] if x_num is not None else x_cat.shape[0]
        tokens = [self.cls_token.expand(batch_size, -1, -1)]

        if self.num_tokenizer is not None and x_num is not None:
            tokens.append(self.num_tokenizer(x_num))
        if self.cat_tokenizer is not None and x_cat is not None:
            tokens.append(self.cat_tokenizer(x_cat))

        x = torch.cat(tokens, dim=1)  # (batch_size, 1 + n_features, d_token)

        for block in self.blocks:
            x = block(x)

        x = self.norm_final(x)
        cls_embedding = x[:, 0]  # (batch_size, d_token)
        return cls_embedding

    def forward(
        self,
        x_num: Optional[torch.Tensor] = None,
        x_cat: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_num: Continuous features (batch_size, n_num_features)
            x_cat: Categorical features (batch_size, n_cat_features)
        Returns:
            logits: (batch_size, n_classes)
            representation: (batch_size, d_token)
        """
        cls_embedding = self.extract_features(x_num, x_cat)
        logits = self.head(cls_embedding)
        return logits, cls_embedding


class TabularIntegrationModule(nn.Module):
    """
    Integrates FT-Transformer learned representation (64-dim) with XGBoost predictive margin (1-dim).
    Transforms both into a unified, rich Tabular Representation (64-dim) for the Multimodal Cross-Attention Transformer.
    Avoids arbitrary feature concatenation by learning an aligned embedding representation.
    """
    def __init__(self, d_ft: int = 64, d_xgb_proj: int = 16, d_out: int = 64, dropout: float = 0.1):
        super().__init__()
        self.xgb_proj = nn.Sequential(
            nn.Linear(1, d_xgb_proj),
            nn.GELU()
        )
        self.combiner = nn.Sequential(
            nn.Linear(d_ft + d_xgb_proj, d_out),
            nn.Dropout(dropout)
        )
        self.layer_norm = nn.LayerNorm(d_out)
        self.head = nn.Sequential(
            nn.Linear(d_out, d_out // 2),
            nn.ReLU(),
            nn.Linear(d_out // 2, 1)
        )

    def forward(self, h_ft: torch.Tensor, xgb_score: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h_ft: (batch_size, d_ft) from FT-Transformer extract_features
            xgb_score: (batch_size, 1) probability or margin from trained XGBoost model
        Returns:
            tabular_embedding: (batch_size, d_out)
            logits: (batch_size, 1)
        """
        e_xgb = self.xgb_proj(xgb_score)
        combined = torch.cat([h_ft, e_xgb], dim=-1)
        h_tab = self.layer_norm(h_ft + self.combiner(combined))
        logits = self.head(h_tab)
        return h_tab, logits

