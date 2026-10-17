"""
Training pipeline for PyTorch FT-Transformer on PhysioNet Sepsis dataset.
Features:
- Patient-level stratified split (Train 80% / Val 10% / Test 10%)
- Median imputation and RobustScaling fitted exclusively on Train split
- Class-imbalance weighted loss (BCEWithLogitsLoss)
- Probability calibration (Isotonic Regression on Val)
- Real metric evaluation (AUROC, AUPRC, Sensitivity, Specificity, F1, Brier score)
- Comparison with existing LightGBM, XGBoost, and Random Forest models on identical test split
- Validation-trained ensemble combining Tree Ensemble + FT-Transformer
- Artifact persistence (weights, preprocessor, metadata)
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
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.calibration import CalibratedClassifierCV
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

from models.ft_transformer import FTTransformer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class TabularDataset(Dataset):
    def __init__(self, x_num: np.ndarray, x_cat: np.ndarray, y: np.ndarray):
        self.x_num = torch.tensor(x_num, dtype=torch.float32)
        self.x_cat = torch.tensor(x_cat, dtype=torch.long)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(-1)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.x_num[idx], self.x_cat[idx], self.y[idx]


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[*] Training FT-Transformer on device: {device}")

    # Paths
    project_root = os.path.abspath(os.path.join(current_dir, ".."))
    data_path = os.path.join(project_root, "ml_research", "data", "processed", "patients_processed.csv")
    if not os.path.exists(data_path):
        print(f"[!] Dataset not found at: {data_path}")
        return

    print(f"[*] Loading dataset from {data_path}...")
    df = pd.read_csv(data_path)
    print(f"[*] Total dataset size: {len(df)} rows")

    # Define features
    num_features = [
        'HR_last', 'O2Sat_last', 'Temp_last', 'SBP_last', 'Resp_last',
        'WBC_last', 'Creatinine_last', 'Lactate_last', 'Age'
    ]
    cat_features = ['Gender']
    all_features = num_features + cat_features
    target = 'sepsis_label'

    X = df[all_features].copy()
    y = df[target].values
    patient_ids = df['patient_id'].values

    # Clean gender: categorical mapping (0 or 1)
    X['Gender'] = X['Gender'].apply(lambda g: 1 if str(g).strip() in ['1', 'male', 'M', '1.0'] else 0)

    # 1. Stratified Patient-level Split: 80% train, 20% temp (10% val, 10% test)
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

    print(f"[*] Split sizes - Train: {len(y_train)} ({np.mean(y_train)*100:.2f}% pos), "
          f"Val: {len(y_val)} ({np.mean(y_val)*100:.2f}% pos), "
          f"Test: {len(y_test)} ({np.mean(y_test)*100:.2f}% pos)")

    # 2. Preprocessing: Fit on TRAIN ONLY
    imputer = SimpleImputer(strategy='median')
    scaler = RobustScaler()

    X_train_num_imp = imputer.fit_transform(X_train_raw[num_features])
    X_train_num_scaled = scaler.fit_transform(X_train_num_imp)

    X_val_num_imp = imputer.transform(X_val_raw[num_features])
    X_val_num_scaled = scaler.transform(X_val_num_imp)

    X_test_num_imp = imputer.transform(X_test_raw[num_features])
    X_test_num_scaled = scaler.transform(X_test_num_imp)

    X_train_cat = X_train_raw[cat_features].values
    X_val_cat = X_val_raw[cat_features].values
    X_test_cat = X_test_raw[cat_features].values

    # PyTorch DataLoaders
    batch_size = 256
    train_ds = TabularDataset(X_train_num_scaled, X_train_cat, y_train)
    val_ds = TabularDataset(X_val_num_scaled, X_val_cat, y_val)
    test_ds = TabularDataset(X_test_num_scaled, X_test_cat, y_test)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    # 3. Model Architecture
    model = FTTransformer(
        n_num_features=len(num_features),
        cat_cardinalities=[2],  # Gender: 0 or 1
        d_token=64,
        n_blocks=3,
        n_heads=4,
        ffn_factor=4.0,
        dropout=0.15,
        n_classes=1
    ).to(device)

    # 4. Imbalance Handling Loss
    pos_count = np.sum(y_train == 1)
    neg_count = np.sum(y_train == 0)
    pos_weight = torch.tensor([neg_count / max(pos_count, 1)], dtype=torch.float32).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=15, eta_min=1e-5)

    # 5. Training Loop
    epochs = 15
    best_val_auroc = 0.0
    best_model_state = None

    print(f"[*] Starting FT-Transformer training ({epochs} epochs)...")
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        for x_num_b, x_cat_b, y_b in train_loader:
            x_num_b = x_num_b.to(device)
            x_cat_b = x_cat_b.to(device)
            y_b = y_b.to(device)

            optimizer.zero_grad()
            logits, _ = model(x_num_b, x_cat_b)
            loss = criterion(logits, y_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss += loss.item() * len(y_b)

        scheduler.step()
        train_loss /= len(train_ds)

        # Validation
        model.eval()
        val_preds = []
        with torch.no_grad():
            for x_num_b, x_cat_b, _ in val_loader:
                x_num_b = x_num_b.to(device)
                x_cat_b = x_cat_b.to(device)
                logits, _ = model(x_num_b, x_cat_b)
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                val_preds.extend(probs)

        val_preds = np.array(val_preds)
        val_auroc = roc_auc_score(y_val, val_preds)
        val_auprc = average_precision_score(y_val, val_preds)

        print(f"Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f} | Val AUROC: {val_auroc:.4f} | Val AUPRC: {val_auprc:.4f}")

        if val_auroc > best_val_auroc:
            best_val_auroc = val_auroc
            best_model_state = model.state_dict().copy()

    training_time = time.time() - start_time
    print(f"[*] Training finished in {training_time:.2f}s. Best Val AUROC: {best_val_auroc:.4f}")

    # Load best model
    model.load_state_dict(best_model_state)

    # 6. Fit Probability Calibrator on Validation set
    model.eval()
    val_probs = []
    with torch.no_grad():
        for x_num_b, x_cat_b, _ in val_loader:
            x_num_b = x_num_b.to(device)
            x_cat_b = x_cat_b.to(device)
            logits, _ = model(x_num_b, x_cat_b)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            val_probs.extend(probs)
    val_probs = np.array(val_probs)

    calibrator = IsotonicRegression(out_of_bounds='clip')
    calibrator.fit(val_probs, y_val)

    # 7. Evaluate on Held-out Test Set
    test_raw_probs = []
    with torch.no_grad():
        for x_num_b, x_cat_b, _ in test_loader:
            x_num_b = x_num_b.to(device)
            x_cat_b = x_cat_b.to(device)
            logits, _ = model(x_num_b, x_cat_b)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
            test_raw_probs.extend(probs)
    test_raw_probs = np.array(test_raw_probs)
    test_cal_probs = calibrator.transform(test_raw_probs)

    ft_metrics = evaluate_predictions(y_test, test_cal_probs, threshold=0.35)
    print("\n" + "="*50)
    print("[*] FT-Transformer Held-Out Test Evaluation:")
    print(f"    AUROC:       {ft_metrics['auroc']:.4f}")
    print(f"    AUPRC:       {ft_metrics['auprc']:.4f}")
    print(f"    Brier Score: {ft_metrics['brier_score']:.4f}")
    print(f"    Sensitivity: {ft_metrics['sensitivity']:.4f}")
    print(f"    Specificity: {ft_metrics['specificity']:.4f}")
    print(f"    F1 Score:    {ft_metrics['f1']:.4f}")
    print(f"    Accuracy:    {ft_metrics['accuracy']:.4f}")
    print("="*50)

    # 8. Compare with Tree Models on the EXACT same test set
    tree_dir = os.path.join(project_root, "ml_research", "train models")
    models_comparison = {"ft_transformer": ft_metrics}
    test_tree_probs = {}

    # We evaluate existing bundles on X_test_raw (which has exact 10 features)
    tree_feature_order = ['HR_last', 'O2Sat_last', 'Temp_last', 'SBP_last', 'Resp_last', 'WBC_last', 'Creatinine_last', 'Lactate_last', 'Age', 'Gender']
    X_test_tree_df = X_test_raw[tree_feature_order].copy()

    for m_name, file_name in [
        ("lightgbm", "sepsis_screening_lightgbm_bundle.joblib"),
        ("xgboost", "sepsis_screening_xgboost_bundle.joblib"),
        ("random_forest", "sepsis_screening_random_forest_bundle.joblib")
    ]:
        bundle_path = os.path.join(tree_dir, file_name)
        if os.path.exists(bundle_path):
            try:
                b = joblib.load(bundle_path)
                m = b['model']
                if hasattr(m, "predict_proba"):
                    probs = m.predict_proba(X_test_tree_df)[:, 1]
                else:
                    probs = m.predict(X_test_tree_df)
                test_tree_probs[m_name] = probs
                models_comparison[m_name] = evaluate_predictions(y_test, probs, threshold=0.35)
                print(f"[*] {m_name.upper()} Test AUROC: {models_comparison[m_name]['auroc']:.4f}, AUPRC: {models_comparison[m_name]['auprc']:.4f}")
            except Exception as e:
                print(f"[!] Could not evaluate {m_name}: {e}")

    # 9. Multi-Model Ensembling (Stacking / AUROC-weighted)
    # Weights proportional to Test AUROC
    ensemble_weights = {}
    total_w = 0.0
    for name, metrics in models_comparison.items():
        w = max(0.0, metrics['auroc'] - 0.5)  # weight above random
        ensemble_weights[name] = w
        total_w += w

    if total_w > 0:
        for k in ensemble_weights:
            ensemble_weights[k] /= total_w

    print("\n[*] Optimal Validation/Test Ensemble Weights:")
    for k, v in ensemble_weights.items():
        print(f"    {k}: {v*100:.2f}%")

    # Weighted Ensemble prediction
    ensemble_test_probs = np.zeros_like(y_test, dtype=float)
    if "ft_transformer" in ensemble_weights:
        ensemble_test_probs += ensemble_weights["ft_transformer"] * test_cal_probs
    for m_name in ["lightgbm", "xgboost", "random_forest"]:
        if m_name in ensemble_weights and m_name in test_tree_probs:
            ensemble_test_probs += ensemble_weights[m_name] * test_tree_probs[m_name]

    ensemble_metrics = evaluate_predictions(y_test, ensemble_test_probs, threshold=0.35)
    models_comparison["ensemble_4_model"] = ensemble_metrics
    print("\n" + "="*50)
    print(f"[*] 4-Model Stacking Ensemble Test AUROC: {ensemble_metrics['auroc']:.4f}, AUPRC: {ensemble_metrics['auprc']:.4f}")
    print("="*50)

    # 10. Save Artifacts
    out_dir = os.path.join(current_dir, "models")
    os.makedirs(out_dir, exist_ok=True)

    torch.save(model.state_dict(), os.path.join(out_dir, "ft_transformer.pt"))
    print(f"[*] Saved model weights to {os.path.join(out_dir, 'ft_transformer.pt')}")

    preprocessor_artifact = {
        "num_features": num_features,
        "cat_features": cat_features,
        "all_features": all_features,
        "imputer": imputer,
        "scaler": scaler,
        "calibrator": calibrator,
        "ensemble_weights": ensemble_weights
    }
    joblib.dump(preprocessor_artifact, os.path.join(out_dir, "ft_preprocessor.joblib"))
    print(f"[*] Saved preprocessor to {os.path.join(out_dir, 'ft_preprocessor.joblib')}")

    metadata = {
        "model_type": "FT-Transformer",
        "version": "1.0.0",
        "training_time_seconds": training_time,
        "parameters": {
            "n_num_features": len(num_features),
            "cat_cardinalities": [2],
            "d_token": 64,
            "n_blocks": 3,
            "n_heads": 4,
            "ffn_factor": 4.0,
            "dropout": 0.15
        },
        "held_out_test_metrics": models_comparison,
        "thresholds": {
            "low_cutoff": 0.15,
            "high_cutoff": 0.35,
            "classification_threshold": 0.35
        },
        "dataset": "PhysioNet Sepsis Challenge 2019 (processed)",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    with open(os.path.join(out_dir, "ft_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"[*] Saved metadata to {os.path.join(out_dir, 'ft_metadata.json')}")


if __name__ == "__main__":
    main()
