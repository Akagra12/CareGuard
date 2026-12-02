"""
Clinical Text AI Encoder (ClinicalBERT) with Integrated Gradients
Extracts semantic representation vectors from doctor notes, triage narratives, and prescriptions.

Features:
- Pretrained ClinicalBERT encoder (emilyalsentzer/Bio_ClinicalBERT)
- Robust text cleaning, normalization, tokenization, and safe handling of empty/missing notes
- Mean / CLS pooling returning 768-dim embeddings
- Modality-availability mask (indicates whether note text is present and valid)
- PyTorch Integrated Gradients (Sundararajan et al., ICML 2017) for token-level attribution
"""

import os
import re
import torch
import torch.nn as nn
from typing import Optional, Dict, Any, List, Tuple


class ClinicalTextEncoder(nn.Module):
    """
    Clinical Text Encoder wrapping ClinicalBERT.
    Returns:
        embedding: (batch_size, embed_dim)
        is_available: (batch_size, 1) boolean tensor
        token_attributions: list of (token, score) pairs via Integrated Gradients
    """
    def __init__(
        self,
        model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
        embed_dim: int = 768,
        max_length: int = 128,
        device: Optional[torch.device] = None
    ):
        super().__init__()
        self.model_name = model_name
        self.embed_dim = embed_dim
        self.max_length = max_length
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = None
        self.transformer = None
        self.is_loaded = False
        self._init_encoder()

    def _init_encoder(self):
        """Initializes pretrained ClinicalBERT tokenizer & model strictly using local files."""
        try:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"
            from transformers import AutoTokenizer, AutoModel, BertTokenizer
            print(f"[*] Initializing ClinicalBERT: {self.model_name}")
            cache_snapshot = os.path.expanduser(
                r"~/.cache/huggingface/hub/models--emilyalsentzer--Bio_ClinicalBERT/snapshots/d5892b39a4adaed74b92212a44081509db72f87b"
            )
            target = cache_snapshot if os.path.exists(cache_snapshot) else self.model_name
            try:
                self.tokenizer = BertTokenizer.from_pretrained(target, local_files_only=True)
            except Exception:
                self.tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
            self.transformer = AutoModel.from_pretrained(target, local_files_only=True)
            self.transformer.to(self.device)
            self.transformer.eval()
            self.is_loaded = True
            print("[*] ClinicalBERT loaded successfully from local cache.")
        except Exception as e:
            print(f"[!] Pretrained ClinicalBERT unavailable ({e}). Initializing fallback projection.")
            self.tokenizer = None
            self.transformer = None
            self.fallback_proj = nn.Linear(64, self.embed_dim).to(self.device)
            self.is_loaded = False

    @staticmethod
    def clean_text(text: Optional[str]) -> str:
        """Sanitize and normalize clinical text without discarding medical abbreviations."""
        if not text or not isinstance(text, str):
            return ""
        text = re.sub(r'\s+', ' ', text).strip()
        text = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', text)
        return text

    def forward(self, texts: List[Optional[str]]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encodes clinical text narratives into dense semantic embeddings.
        Args:
            texts: List of strings (doctor notes, prescriptions, triage narratives)
        Returns:
            embeddings: Tensor of shape (batch_size, embed_dim)
            mask: Tensor of shape (batch_size, 1), 1.0 if text present, 0.0 if empty/missing
        """
        cleaned = [self.clean_text(t) for t in texts]
        has_content = [len(t) > 0 for t in cleaned]

        mask = torch.tensor([[1.0 if h else 0.0] for h in has_content], dtype=torch.float32, device=self.device)

        if not any(has_content):
            embeddings = torch.zeros((len(texts), self.embed_dim), dtype=torch.float32, device=self.device)
            return embeddings, mask

        if self.is_loaded and self.tokenizer is not None and self.transformer is not None:
            safe_texts = [t if len(t) > 0 else "[EMPTY]" for t in cleaned]
            encoded = self.tokenizer(
                safe_texts,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            ).to(self.device)

            with torch.no_grad():
                outputs = self.transformer(**encoded)
                cls_embeddings = outputs.last_hidden_state[:, 0, :]  # (B, 768)

            embeddings = cls_embeddings * mask
            return embeddings, mask
        else:
            embs = []
            for t, h in zip(cleaned, has_content):
                if not h:
                    embs.append(torch.zeros(self.embed_dim, device=self.device))
                else:
                    feat = torch.zeros(64, device=self.device)
                    for i, char in enumerate(t[:64]):
                        feat[i] = ord(char) % 100 / 100.0
                    with torch.no_grad():
                        proj = self.fallback_proj(feat)
                    embs.append(proj)
            embeddings = torch.stack(embs, dim=0) * mask
            return embeddings, mask

    def explain_tokens(self, text: str, n_steps: int = 10) -> List[Dict[str, Any]]:
        """
        Computes token-level attribution using Integrated Gradients (Sundararajan et al., ICML 2017).
        Interpolates between zero baseline embedding and input token embeddings,
        accumulating gradients of representation norm with respect to token embeddings.
        """
        cleaned = self.clean_text(text)
        if not cleaned:
            return []

        if not self.is_loaded or self.tokenizer is None or self.transformer is None:
            words = cleaned.split()[:20]
            return [{"token": w, "importance": 0.5, "method": "heuristic"} for w in words]

        try:
            tokens_dict = self.tokenizer(
                cleaned,
                padding=False,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt"
            ).to(self.device)

            input_ids = tokens_dict["input_ids"]
            token_list = self.tokenizer.convert_ids_to_tokens(input_ids[0])

            # Get word embedding layer from ClinicalBERT
            embedding_layer = self.transformer.embeddings.word_embeddings
            input_embeds = embedding_layer(input_ids)  # (1, seq_len, 768)
            baseline_embeds = torch.zeros_like(input_embeds)  # zero baseline

            # Integrated Gradients: compute Riemann sum of gradients along path
            accumulated_grads = torch.zeros_like(input_embeds)

            for step in range(1, n_steps + 1):
                alpha = float(step) / n_steps
                interpolated = baseline_embeds + alpha * (input_embeds - baseline_embeds)
                interpolated = interpolated.detach().requires_grad_(True)

                outputs = self.transformer(inputs_embeds=interpolated)
                # Acuity signal proxy: L2 norm of the [CLS] representation
                cls_rep = outputs.last_hidden_state[:, 0, :]
                score = torch.norm(cls_rep, p=2)

                grad = torch.autograd.grad(score, interpolated, retain_graph=False)[0]
                accumulated_grads += grad

            # Path integral: (input - baseline) * average_gradient
            avg_grads = accumulated_grads / n_steps
            delta = input_embeds - baseline_embeds
            ig_scores = torch.sum(delta * avg_grads, dim=-1).squeeze(0)  # (seq_len,)
            ig_scores = ig_scores.detach().cpu().numpy()

            # Normalize positive contributions
            max_ig = max(float(abs(ig_scores).max()), 1e-6)
            attributions = []

            for tok, score in zip(token_list, ig_scores):
                # Skip special tokens in display list
                if tok in ["[CLS]", "[SEP]", "[PAD]"]:
                    continue
                clean_tok = tok.replace("##", "")
                norm_score = round(float(abs(score) / max_ig), 4)
                attributions.append({
                    "token": clean_tok,
                    "importance": norm_score,
                    "raw_ig": round(float(score), 4),
                    "method": "Integrated Gradients (Bio_ClinicalBERT)"
                })

            attributions.sort(key=lambda x: x["importance"], reverse=True)
            return attributions

        except Exception as e:
            print(f"[!] Integrated Gradients calculation exception: {e}")
            tokens = self.tokenizer.tokenize(cleaned)[:self.max_length]
            return [{"token": t.replace("##", ""), "importance": 0.5, "method": "fallback"} for t in tokens[:20]]
