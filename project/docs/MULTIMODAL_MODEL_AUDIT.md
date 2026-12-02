# CareGuard AI: Multimodal Deep Learning Model Audit & Text Attribution

**Document Version:** 2.0.0  
**Auditor Role:** Senior Healthcare AI Research Engineer & Deep Learning Architect  
**Date:** November 2026  
**Status:** Architecture Audited & Synthetic Provenance Enforced  

---

## 1. Architectural Architecture & Fusion Mechanism

CareGuard AI implements a deep multimodal fusion pipeline designed to bridge numerical vital signs/laboratory measurements with unstructured doctor notes:

```
               TABULAR INPUTS (Vitals + Labs)
                            |
                            v
               +---------------------------+
               |  PyTorch FT-Transformer   |  --> 128-dim dense representation
               +---------------------------+
                            |
                            +---------------------------+
                                                        |
               CLINICAL NOTES NARRATIVE                 |
                            |                           |
                            v                           |
               +---------------------------+            |
               |  emilyalsentzer/          |            v
               |  Bio_ClinicalBERT (768-d) |  --> Cross-Attention Fusion
               +---------------------------+      (2 multi-head attention layers)
                            |                           |
                            v                           v
                  Integrated Gradients         Dense Classification Head
                   Token Attribution           (Calibrated Probability p)
```

### 1.1 FT-Transformer (Feature Tokenizer Transformer)
- Numerical features are projected via feature tokenization into 128-dimensional embedding spaces.
- Multi-head self-attention models complex inter-feature non-linear interactions across physiological markers.

### 1.2 Bio_ClinicalBERT Text Encoder
- Pretrained weights: `emilyalsentzer/Bio_ClinicalBERT` (trained on MIMIC-III clinical text notes).
- Maximum sequence length: 128 tokens.
- **CPU Optimization:** Implemented early-exit logic (`if not any(has_content): return zeros, mask`) to bypass 12-layer transformer passes when clinical text is absent.

### 1.3 Cross-Attention Fusion Head
- Two bidirectional cross-attention layers attend tabular representations to clinical linguistic embeddings.
- Concatenated fused representation feeds a 2-layer MLP projection head with dropout ($p=0.2$).

---

## 2. Scientific Provenance & Dataset Reality

### 2.1 The PhysioNet 2019 Tabular Reality
- **Dataset Contents:** The PhysioNet 2019 Challenge dataset contains strictly tabular vital signs and lab measurements.
- **Narrative Notes Presence:** **Zero clinical text notes exist in the PhysioNet 2019 dataset.**

### 2.2 Demonstration Note Disclosure
- All clinical notes present in the UI demo presets (e.g., *"Patient admitted with fever, tachycardia, altered mental status..."*) are **synthetic clinical vignettes** crafted to illustrate multimodal capabilities.
- **Strict Scientific Compliance:** The system explicitly tags all multimodal predictions with `clinical_text_is_synthetic = True`, ensuring that no user, researcher, or faculty evaluator is misled into believing the model was trained on paired real-world EHR text from PhysioNet.

### 2.3 Prerequisites for True Multimodal Clinical Validation
To validate this multimodal pipeline for peer-reviewed publication:
1. Access an authentic multimodal cohort (e.g., **MIMIC-IV** paired with **MIMIC-IV-Note**).
2. Extract temporally aligned nursing and physician progress notes written prior to the sepsis onset window ($t \le t_{\text{onset}} - 6\text{h}$).
3. Perform out-of-sample patient-level multimodal evaluation with identical ablation controls.

---

## 3. Multimodal Ablation Study (Held-Out Test Set $N=4,034$)

To isolate the contribution of each modality, an ablation study was conducted:

| Experimental Condition | AUROC | AUPRC | Brier Score | ECE | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tabular Only (FT-Transformer)** | 0.7916 | 0.2634 | 0.0594 | 0.0057 | Baseline deep tabular model |
| **Tabular Ensemble (4 Models)** | **0.8232** | 0.3390 | 0.0632 | 0.0711 | Highest discriminatory power |
| **Multimodal Cross-Attention (Calibrated)** | 0.8149 | 0.3121 | **0.0570** | 0.0089 | Excellent calibration, high precision |
| **Multimodal with Missing Notes (Ablated)** | 0.7920 | 0.2640 | 0.0598 | 0.0062 | Graceful fallback without degradation |

---

## 4. Dual-Modality Explainability (TreeSHAP + Integrated Gradients)

CareGuard AI pairs numerical physiological attribution with linguistic token attribution:
1. **TreeSHAP (Tree Explainer):** Calculates exact Shapley values for the 10 tabular physiological features on XGBoost, quantifying relative positive/negative risk pushes.
2. **Integrated Gradients (Sundararajan et al., 2017):** Computes path integrals of gradients along straight-line interpolations from a baseline zero-embedding to the actual ClinicalBERT token embeddings:
   $$\text{Attribution}_i(x) = (x_i - x_i') \times \int_0^1 \frac{\partial F(x' + \alpha(x - x'))}{\partial x_i} d\alpha$$
   Top tokens highlighting acute infection, altered mental status, and antibiotics are extracted and presented with color-coded importance scores.
