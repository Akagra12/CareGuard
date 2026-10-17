"""
Training pipeline for TabularIntegrationModule and Multimodal Cross-Attention Transformer.
Trains:
1. TabularIntegrationModule: learns optimal projection combining FT-Transformer (64-dim) and XGBoost (1-dim).
2. MultimodalFusion: trains projection, cross-attention fusion, and risk prediction head on patient outcomes.
3. Probability Calibration: fits IsotonicRegression on validation split.
4. Evaluation: evaluates held-out test split (4,034 patients) for AUROC, AUPRC, Brier score, Sensitivity, Specificity.
5. Saves trained weights, calibrator, and metadata.
"""

import os
import sys
import json
import time
import random
import numpy as np
import pandas as pd
import joblib
from typing import Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    accuracy_score,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score
)

# Ensure ai_service is on path
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from models.ft_transformer import FTTransformer, TabularIntegrationModule
from models.multimodal_fusion import MultimodalFusion


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_predictions(y_true, y_prob, threshold=0.35):
    """Compute rigorous clinical evaluation metrics."""
    auroc = roc_auc_score(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    brier = brier_score_loss(y_true, y_prob)
    
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)

    return {
        "auroc": float(auroc),
        "auprc": float(auprc),
        "brier_score": float(brier),
        "threshold": float(threshold),
        "accuracy": float(acc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "confusion_matrix": {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
    }


def main():
    set_seed(42)
    device = torch.device("cpu")
    print("[*] Starting Multimodal Cross-Attention & Tabular Integration Training Pipeline...")

    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    data_path = os.path.join(project_root, "ml_research", "data", "processed", "patients_processed.csv")
    models_dir = os.path.join(current_dir, "models")
    tree_dir = os.path.join(project_root, "ml_research", "train models")

    ft_weights_path = os.path.join(models_dir, "ft_transformer.pt")
    ft_prep_path = os.path.join(models_dir, "ft_preprocessor.joblib")
    xgb_path = os.path.join(tree_dir, "sepsis_screening_xgboost_bundle.joblib")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    if not os.path.exists(ft_weights_path) or not os.path.exists(ft_prep_path):
        raise FileNotFoundError("FT-Transformer artifacts not found. Run train_ft_transformer.py first.")
    if not os.path.exists(xgb_path):
        raise FileNotFoundError(f"XGBoost bundle not found at {xgb_path}")

    # 1. Load Data & Artifacts
    print(f"[*] Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"[*] Dataset shape: {df.shape}")

    ft_prep = joblib.load(ft_prep_path)
    num_cols = ft_prep["num_features"]
    cat_cols = ft_prep["cat_features"]
    imputer = ft_prep["imputer"]
    scaler = ft_prep["scaler"]

    xgb_bundle = joblib.load(xgb_path)
    xgb_model = xgb_bundle["model"]
    tree_feature_order = ['HR_last', 'O2Sat_last', 'Temp_last', 'SBP_last', 'Resp_last', 'WBC_last', 'Creatinine_last', 'Lactate_last', 'Age', 'Gender']

    # Define features
    all_features = num_cols + cat_cols
    target = 'sepsis_label'

    X = df[all_features].copy()
    y = df[target].values

    # Clean gender: categorical mapping (0 or 1)
    X['Gender'] = X['Gender'].apply(lambda g: 1 if str(g).strip() in ['1', 'male', 'M', '1.0'] else 0)

    # 2. Patient-Level Stratified Splits: 80% Train, 10% Val, 10% Test
    split1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, temp_idx = next(split1.split(X, y))

    X_train_raw = X.iloc[train_idx]
    y_train = y[train_idx]

    X_temp_raw = X.iloc[temp_idx]
    y_temp = y[temp_idx]

    split2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    val_rel_idx, test_rel_idx = next(split2.split(X_temp_raw, y_temp))

    val_idx = temp_idx[val_rel_idx]
    test_idx = temp_idx[test_rel_idx]

    X_val_raw = X.iloc[val_idx]
    y_val = y[val_idx]

    X_test_raw = X.iloc[test_idx]
    y_test = y[test_idx]

    print(f"[*] Splits: Train={len(y_train)} (pos={y_train.sum()}), Val={len(y_val)} (pos={y_val.sum()}), Test={len(y_test)} (pos={y_test.sum()})")

    # 3. Load Trained FT-Transformer Model
    ft_model = FTTransformer(
        n_num_features=len(num_cols),
        cat_cardinalities=[2],
        d_token=64,
        n_blocks=3,
        n_heads=4,
        ffn_factor=4.0,
        dropout=0.15,
        n_classes=1
    )
    ft_model.load_state_dict(torch.load(ft_weights_path, map_location=device))
    ft_model.eval()

    # 4. Extract Tabular Representations & XGBoost Scores
    def get_rep_and_xgb(X_df):
        # Preprocess for FT-Transformer
        num_vals = imputer.transform(X_df[num_cols].values)
        num_scaled = scaler.transform(num_vals)
        cat_vals = X_df[cat_cols].fillna(0).astype(int).values

        t_num = torch.tensor(num_scaled, dtype=torch.float32)
        t_cat = torch.tensor(cat_vals, dtype=torch.long)

        # Batch extraction of FT-Transformer representation
        reps = []
        batch_size = 512
        with torch.no_grad():
            for i in range(0, len(X_df), batch_size):
                b_num = t_num[i:i+batch_size]
                b_cat = t_cat[i:i+batch_size]
                rep = ft_model.extract_features(b_num, b_cat)
                reps.append(rep)
        h_ft = torch.cat(reps, dim=0)

        # Compute XGBoost probabilities
        X_tree = X_df[tree_feature_order].copy()
        if hasattr(xgb_model, "predict_proba"):
            xgb_probs = xgb_model.predict_proba(X_tree)[:, 1]
        else:
            xgb_probs = xgb_model.predict(X_tree)
        xgb_t = torch.tensor(xgb_probs, dtype=torch.float32).unsqueeze(-1)

        return h_ft, xgb_t

    print("[*] Extracting FT-Transformer representations and XGBoost predictions on splits...")
    t0 = time.time()
    h_ft_train, xgb_train = get_rep_and_xgb(X_train_raw)
    h_ft_val, xgb_val = get_rep_and_xgb(X_val_raw)
    h_ft_test, xgb_test = get_rep_and_xgb(X_test_raw)
    print(f"[*] Feature extraction completed in {time.time() - t0:.2f}s.")

    # 5. Initialize TabularIntegrationModule & MultimodalFusion
    tab_integration = TabularIntegrationModule(d_ft=64, d_xgb_proj=16, d_out=64, dropout=0.1)
    fusion_module = MultimodalFusion(d_tab=64, d_text=768, d_fusion=128, n_heads=4, dropout=0.15)

    params = list(tab_integration.parameters()) + list(fusion_module.parameters())
    optimizer = torch.optim.AdamW(params, lr=2e-3, weight_decay=1e-4)

    # Class-imbalance weighted loss
    pos_count = y_train.sum()
    neg_count = len(y_train) - pos_count
    pos_weight = torch.tensor([neg_count / max(1, pos_count)], dtype=torch.float32)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    train_dataset = TensorDataset(h_ft_train, xgb_train, torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1))
    train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

    # 6. Training Loop
    print("\n[*] Training TabularIntegrationModule + Multimodal Cross-Attention Prediction Head...")
    tab_integration.train()
    fusion_module.train()

    epochs = 8
    best_val_loss = float("inf")
    best_tab_state = None
    best_fusion_state = None

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        tab_integration.train()
        fusion_module.train()

        for b_h_ft, b_xgb, b_y in train_loader:
            optimizer.zero_grad()
            h_tab, _ = tab_integration(b_h_ft, b_xgb)
            logits, _ = fusion_module(h_tab=h_tab, h_text=None, tab_mask=torch.ones((len(b_y), 1)), text_mask=torch.zeros((len(b_y), 1)))
            loss = criterion(logits, b_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(b_y)

        train_loss = total_loss / len(y_train)

        # Validation Loss & AUROC
        tab_integration.eval()
        fusion_module.eval()
        with torch.no_grad():
            h_tab_val, _ = tab_integration(h_ft_val, xgb_val)
            val_logits, _ = fusion_module(h_tab=h_tab_val, h_text=None, tab_mask=torch.ones((len(y_val), 1)), text_mask=torch.zeros((len(y_val), 1)))
            val_loss = criterion(val_logits, torch.tensor(y_val, dtype=torch.float32).unsqueeze(-1)).item()
            val_probs = torch.sigmoid(val_logits).squeeze().numpy()
            val_auroc = roc_auc_score(y_val, val_probs)

        print(f"    Epoch {epoch}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val AUROC: {val_auroc:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_tab_state = {k: v.cpu().clone() for k, v in tab_integration.state_dict().items()}
            best_fusion_state = {k: v.cpu().clone() for k, v in fusion_module.state_dict().items()}

    # Load best weights
    tab_integration.load_state_dict(best_tab_state)
    fusion_module.load_state_dict(best_fusion_state)
    tab_integration.eval()
    fusion_module.eval()

    # 7. Probability Calibration on Validation Set
    print("\n[*] Fitting Probability Calibration on Validation Split...")
    with torch.no_grad():
        h_tab_val, _ = tab_integration(h_ft_val, xgb_val)
        val_logits, _ = fusion_module(h_tab=h_tab_val, h_text=None, tab_mask=torch.ones((len(y_val), 1)), text_mask=torch.zeros((len(y_val), 1)))
        raw_val_probs = torch.sigmoid(val_logits).squeeze().numpy()

    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(raw_val_probs, y_val)

    # 8. Evaluation on Held-Out Test Split (4,034 patients)
    print("\n[*] Evaluating Multimodal Fusion on Held-Out Test Split...")
    with torch.no_grad():
        h_tab_test, _ = tab_integration(h_ft_test, xgb_test)
        test_logits, _ = fusion_module(h_tab=h_tab_test, h_text=None, tab_mask=torch.ones((len(y_test), 1)), text_mask=torch.zeros((len(y_test), 1)))
        raw_test_probs = torch.sigmoid(test_logits).squeeze().numpy()

    cal_test_probs = calibrator.transform(raw_test_probs)
    test_metrics = evaluate_predictions(y_test, cal_test_probs, threshold=0.35)

    print("=" * 60)
    print(f"[*] Multimodal Cross-Attention Fusion Test Metrics (Held-Out Test Set):")
    print(f"    AUROC:        {test_metrics['auroc']:.4f}")
    print(f"    AUPRC:        {test_metrics['auprc']:.4f}")
    print(f"    Brier Score:  {test_metrics['brier_score']:.4f}")
    print(f"    Sensitivity:  {test_metrics['sensitivity']:.4f}")
    print(f"    Specificity:  {test_metrics['specificity']:.4f}")
    print(f"    F1 Score:     {test_metrics['f1']:.4f}")
    print("=" * 60)

    # 9. Save Artifacts
    torch.save(tab_integration.state_dict(), os.path.join(models_dir, "tabular_integration.pt"))
    print(f"[*] Saved TabularIntegrationModule weights to {os.path.join(models_dir, 'tabular_integration.pt')}")

    torch.save(fusion_module.state_dict(), os.path.join(models_dir, "multimodal_fusion.pt"))
    print(f"[*] Saved MultimodalFusion weights to {os.path.join(models_dir, 'multimodal_fusion.pt')}")

    joblib.dump(calibrator, os.path.join(models_dir, "multimodal_calibrator.joblib"))
    print(f"[*] Saved calibrator to {os.path.join(models_dir, 'multimodal_calibrator.joblib')}")

    meta = {
        "model": "Multimodal Cross-Attention Transformer & Tabular Integration Module",
        "version": "2.0.0",
        "held_out_test_metrics": test_metrics,
        "parameters": {
            "d_tab": 64,
            "d_text": 768,
            "d_fusion": 128,
            "n_heads": 4
        },
        "dataset": "PhysioNet Sepsis Challenge 2019",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    with open(os.path.join(models_dir, "multimodal_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[*] Saved metadata to {os.path.join(models_dir, 'multimodal_metadata.json')}")
    print("[*] Training pipeline completed successfully.")


if __name__ == "__main__":
    main()
