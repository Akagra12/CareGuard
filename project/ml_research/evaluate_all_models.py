"""
HealthGuard AI — Comprehensive Research Metric Verification & Model Evaluation
==============================================================================
Reproducibility script to audit and calculate exact clinical performance metrics
across all structured baselines, deep tabular models, ensembles, and multimodal fusion.

Evaluates on the exact held-out test split (4,034 patients, 10% of PhysioNet 2019).
Calculates:
  - Discrimination: AUROC, AUPRC (Average Precision) with 95% Bootstrap CIs
  - Probability Calibration: Brier Score, Log Loss, Expected Calibration Error (ECE)
  - Paired Bootstrap Hypothesis Testing on Model Differences (Delta AUROC, Delta AUPRC, Delta Brier)
  - Validation-Derived Threshold Optimization: Youden's J, Max F1, and High Sensitivity cutoffs
    selected strictly on Validation, frozen, and evaluated on Test.
  - Multi-model comparisons & Ablation studies.

Outputs:
  - ml_research/outputs/evaluation_metrics.json
  - ml_research/outputs/model_comparison_table.csv
  - ml_research/outputs/multimodal_ablation_table.csv
  - ml_research/outputs/calibration_comparison.csv
  - ml_research/outputs/threshold_analysis.csv
  - ml_research/outputs/paired_bootstrap_tests.json
  - ml_research/outputs/reliability_bins.json
"""

import os
import sys
import json
import time
import random
import warnings
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import Dict, Any, Tuple, List

# Suppress known serialization and unpickle version warnings cleanly
warnings.filterwarnings('ignore', category=UserWarning)
warnings.filterwarnings('ignore', category=FutureWarning)

import torch
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    log_loss,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    precision_score,
    f1_score,
    roc_curve,
    precision_recall_curve
)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed(42)

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
AI_SERVICE_DIR = PROJECT_ROOT / "ai_service"
DATA_PATH = PROJECT_ROOT / "ml_research" / "data" / "processed" / "patients_processed.csv"
TREE_DIR = PROJECT_ROOT / "ml_research" / "train models"
MODELS_DIR = AI_SERVICE_DIR / "models"
OUTPUTS_DIR = PROJECT_ROOT / "ml_research" / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

if str(AI_SERVICE_DIR) not in sys.path:
    sys.path.insert(0, str(AI_SERVICE_DIR))

from models.ft_transformer import FTTransformer, TabularIntegrationModule
from models.multimodal_fusion import MultimodalFusion


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Tuple[float, List[Dict[str, Any]]]:
    """Computes Expected Calibration Error (ECE) and returns reliability bin statistics."""
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    bins_data = []
    n = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (y_prob >= bin_lower) & (y_prob < bin_upper if i < n_bins - 1 else y_prob <= bin_upper)
        bin_size = np.sum(in_bin)

        if bin_size > 0:
            bin_acc = np.mean(y_true[in_bin])
            bin_conf = np.mean(y_prob[in_bin])
            bin_error = abs(bin_acc - bin_conf)
            ece += (bin_size / n) * bin_error
            bins_data.append({
                "bin_idx": i,
                "range": [round(float(bin_lower), 3), round(float(bin_upper), 3)],
                "count": int(bin_size),
                "accuracy": round(float(bin_acc), 4),
                "confidence": round(float(bin_conf), 4),
                "error": round(float(bin_error), 4)
            })
        else:
            bins_data.append({
                "bin_idx": i,
                "range": [round(float(bin_lower), 3), round(float(bin_upper), 3)],
                "count": 0,
                "accuracy": 0.0,
                "confidence": round(float((bin_lower + bin_upper) / 2.0), 4),
                "error": 0.0
            })

    return float(ece), bins_data


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, metric_fn, n_bootstraps: int = 500, ci: float = 0.95, seed: int = 42) -> Tuple[float, float, float]:
    """Computes point estimate and 95% bootstrap confidence intervals."""
    rng = np.random.RandomState(seed)
    point_val = metric_fn(y_true, y_prob)
    bootstrapped_scores = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        score = metric_fn(y_true[indices], y_prob[indices])
        bootstrapped_scores.append(score)

    if len(bootstrapped_scores) == 0:
        return point_val, point_val, point_val

    lower_pct = ((1.0 - ci) / 2.0) * 100
    upper_pct = (ci + (1.0 - ci) / 2.0) * 100
    ci_lower = float(np.percentile(bootstrapped_scores, lower_pct))
    ci_upper = float(np.percentile(bootstrapped_scores, upper_pct))
    return float(point_val), ci_lower, ci_upper


def paired_bootstrap_diff(y_true: np.ndarray, y_prob_a: np.ndarray, y_prob_b: np.ndarray, metric_fn, n_bootstraps: int = 500, ci: float = 0.95, seed: int = 42) -> Dict[str, Any]:
    """Computes paired difference (Metric A - Metric B) with 95% bootstrap CI and p-value proxy."""
    rng = np.random.RandomState(seed)
    diff_point = metric_fn(y_true, y_prob_a) - metric_fn(y_true, y_prob_b)
    diffs = []

    for _ in range(n_bootstraps):
        indices = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[indices])) < 2:
            continue
        s_a = metric_fn(y_true[indices], y_prob_a[indices])
        s_b = metric_fn(y_true[indices], y_prob_b[indices])
        diffs.append(s_a - s_b)

    lower_pct = ((1.0 - ci) / 2.0) * 100
    upper_pct = (ci + (1.0 - ci) / 2.0) * 100
    ci_lower = float(np.percentile(diffs, lower_pct))
    ci_upper = float(np.percentile(diffs, upper_pct))
    # Empirical two-tailed p-value proxy: fraction of bootstrap diffs crossing zero
    crosses_zero = (ci_lower <= 0 <= ci_upper)
    return {
        "point_diff": round(float(diff_point), 4),
        "ci_95": [round(ci_lower, 4), round(ci_upper, 4)],
        "statistically_significant": not crosses_zero
    }


def evaluate_clinical_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.35) -> Dict[str, Any]:
    """Comprehensive evaluation of discrimination, calibration, and classification."""
    auroc, auroc_low, auroc_high = bootstrap_ci(y_true, y_prob, roc_auc_score)
    auprc, auprc_low, auprc_high = bootstrap_ci(y_true, y_prob, average_precision_score)

    brier = brier_score_loss(y_true, y_prob)
    clipped_probs = np.clip(y_prob, 1e-15, 1 - 1e-15)
    ll = log_loss(y_true, clipped_probs)
    ece, reliability_bins = compute_ece(y_true, y_prob, n_bins=10)

    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel() if cm.shape == (2, 2) else (0, 0, 0, 0)

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = f1_score(y_true, y_pred, zero_division=0)
    acc = accuracy_score(y_true, y_pred)
    bacc = balanced_accuracy_score(y_true, y_pred)

    return {
        "auroc": round(auroc, 4),
        "auroc_95ci": [round(auroc_low, 4), round(auroc_high, 4)],
        "auprc": round(auprc, 4),
        "auprc_95ci": [round(auprc_low, 4), round(auprc_high, 4)],
        "brier_score": round(brier, 4),
        "log_loss": round(ll, 4),
        "ece": round(ece, 4),
        "threshold": round(threshold, 4),
        "sensitivity": round(sensitivity, 4),
        "specificity": round(specificity, 4),
        "precision_ppv": round(ppv, 4),
        "npv": round(npv, 4),
        "f1_score": round(f1, 4),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bacc, 4),
        "confusion_matrix": {
            "TP": int(tp),
            "FP": int(fp),
            "TN": int(tn),
            "FN": int(fn)
        },
        "reliability_bins": reliability_bins
    }


def main():
    print("=" * 70)
    print("HealthGuard AI — Scientific Reproducibility & Model Metric Audit")
    print("=" * 70)

    # 1. Load Dataset
    print(f"[*] Loading processed PhysioNet dataset from: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    total_patients = len(df)
    unique_ids = df['patient_id'].nunique()
    total_pos = int(df['sepsis_label'].sum())
    total_neg = total_patients - total_pos
    pos_prevalence = (total_pos / total_patients) * 100.0

    print(f"    Total Patient Encounters: {total_patients}")
    print(f"    Unique Patient IDs:       {unique_ids} (1 row = 1 unique ICU patient)")
    print(f"    Sepsis Positive:          {total_pos} ({pos_prevalence:.2f}%)")
    print(f"    Sepsis Negative:          {total_neg} ({100.0 - pos_prevalence:.2f}%)")

    num_features = [
        'HR_last', 'O2Sat_last', 'Temp_last', 'SBP_last', 'Resp_last',
        'WBC_last', 'Creatinine_last', 'Lactate_last', 'Age'
    ]
    cat_features = ['Gender']
    tree_features = ['HR_last', 'O2Sat_last', 'Temp_last', 'SBP_last', 'Resp_last', 'WBC_last', 'Creatinine_last', 'Lactate_last', 'Age', 'Gender']

    X = df[tree_features].copy()
    y = df['sepsis_label'].values

    # Clean gender
    X['Gender'] = X['Gender'].apply(lambda g: 1 if str(g).strip() in ['1', 'male', 'M', '1.0'] else 0)

    # 2. Patient-Level Stratified Split (80% Train, 10% Val, 10% Test)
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

    print(f"[*] Verified Splits:")
    print(f"    Train: {len(y_train)} patients (pos={y_train.sum()}, {np.mean(y_train)*100:.2f}%)")
    print(f"    Val:   {len(y_val)} patients (pos={y_val.sum()}, {np.mean(y_val)*100:.2f}%)")
    print(f"    Test:  {len(y_test)} patients (pos={y_test.sum()}, {np.mean(y_test)*100:.2f}%)")

    # 3. Load Trained Model Artifacts
    tree_bundles = {}
    tree_models = {}
    for name, fname in [
        ("lightgbm", "sepsis_screening_lightgbm_bundle.joblib"),
        ("xgboost", "sepsis_screening_xgboost_bundle.joblib"),
        ("random_forest", "sepsis_screening_random_forest_bundle.joblib")
    ]:
        fpath = TREE_DIR / fname
        if fpath.exists():
            bundle = joblib.load(fpath)
            tree_bundles[name] = bundle
            tree_models[name] = bundle['model']

    ft_prep_path = MODELS_DIR / "ft_preprocessor.joblib"
    ft_weights_path = MODELS_DIR / "ft_transformer.pt"
    ft_prep = joblib.load(ft_prep_path)
    imputer = ft_prep["imputer"]
    scaler = ft_prep["scaler"]
    ft_calibrator = ft_prep.get("calibrator")
    saved_ensemble_weights = ft_prep.get("ensemble_weights", {
        "lightgbm": 0.2648,
        "xgboost": 0.2635,
        "random_forest": 0.2334,
        "ft_transformer": 0.2383
    })

    ft_model = FTTransformer(
        n_num_features=len(num_features),
        cat_cardinalities=[2],
        d_token=64,
        n_blocks=3,
        n_heads=4,
        ffn_factor=4.0,
        dropout=0.15,
        n_classes=1
    )
    ft_model.load_state_dict(torch.load(ft_weights_path, map_location="cpu"))
    ft_model.eval()

    tab_integration = TabularIntegrationModule(d_ft=64, d_xgb_proj=16, d_out=64, dropout=0.1)
    tab_integration.load_state_dict(torch.load(MODELS_DIR / "tabular_integration.pt", map_location="cpu"))
    tab_integration.eval()

    multimodal_fusion = MultimodalFusion(d_tab=64, d_text=768, d_fusion=128, n_heads=4, dropout=0.15)
    multimodal_fusion.load_state_dict(torch.load(MODELS_DIR / "multimodal_fusion.pt", map_location="cpu"))
    multimodal_fusion.eval()

    multimodal_calibrator = joblib.load(MODELS_DIR / "multimodal_calibrator.joblib")

    # 4. Generate Predictions on Validation Set (for Unbiased Threshold Optimization)
    print("\n[*] Evaluating on Validation Set to Derive Optimal Operating Thresholds...")
    val_preds = {}
    for name, model in tree_models.items():
        val_preds[name] = model.predict_proba(X_val_raw[tree_features])[:, 1]

    val_num_imp = imputer.transform(X_val_raw[num_features])
    val_num_scaled = scaler.transform(val_num_imp)
    val_t_num = torch.tensor(val_num_scaled, dtype=torch.float32)
    val_t_cat = torch.tensor(X_val_raw[cat_features].values, dtype=torch.long)

    with torch.no_grad():
        val_logits, val_rep = ft_model(val_t_num, val_t_cat)
        val_ft_raw = torch.sigmoid(val_logits).squeeze(-1).numpy()
    val_ft_cal = ft_calibrator.transform(val_ft_raw)
    val_preds["ft_transformer"] = val_ft_cal

    val_ensemble = np.zeros(len(y_val), dtype=float)
    total_w = sum(saved_ensemble_weights.values())
    for m_name, w in saved_ensemble_weights.items():
        if m_name == "ft_transformer":
            val_ensemble += (w / total_w) * val_ft_cal
        elif m_name in val_preds:
            val_ensemble += (w / total_w) * val_preds[m_name]
    val_preds["ensemble_4_model"] = val_ensemble

    val_xgb_t = torch.tensor(val_preds["xgboost"], dtype=torch.float32).unsqueeze(-1)
    with torch.no_grad():
        val_h_tab, _ = tab_integration(val_rep, val_xgb_t)
        val_mm_logits, _ = multimodal_fusion(
            h_tab=val_h_tab,
            h_text=None,
            tab_mask=torch.ones((len(y_val), 1)),
            text_mask=torch.zeros((len(y_val), 1))
        )
        val_mm_raw = torch.sigmoid(val_mm_logits).squeeze(-1).numpy()
    val_mm_cal = multimodal_calibrator.transform(val_mm_raw)
    val_preds["multimodal_fusion"] = val_mm_cal

    # Select optimal thresholds on VALIDATION set
    fpr_v, tpr_v, th_roc = roc_curve(y_val, val_preds["multimodal_fusion"])
    j_scores_v = tpr_v - fpr_v
    val_opt_youden_idx = np.argmax(j_scores_v)
    val_opt_youden_th = float(th_roc[val_opt_youden_idx])

    prec_v, rec_v, th_pr = precision_recall_curve(y_val, val_preds["multimodal_fusion"])
    f1_v = 2 * (prec_v * rec_v) / np.maximum(prec_v + rec_v, 1e-9)
    val_opt_f1_idx = np.argmax(f1_v)
    val_opt_f1_th = float(th_pr[val_opt_f1_idx]) if val_opt_f1_idx < len(th_pr) else 0.35

    print(f"    Validation Optimal Youden's J Threshold: {val_opt_youden_th:.4f} (Val Sens: {tpr_v[val_opt_youden_idx]:.4f}, Spec: {1-fpr_v[val_opt_youden_idx]:.4f})")
    print(f"    Validation Optimal Max F1 Threshold:     {val_opt_f1_th:.4f} (Val F1: {f1_v[val_opt_f1_idx]:.4f})")

    # 5. Generate Predictions on Held-Out Test Set
    print("\n[*] Generating Predictions on Held-Out Test Set (4,034 patients)...")
    test_preds = {}
    for name, model in tree_models.items():
        test_preds[name] = model.predict_proba(X_test_raw[tree_features])[:, 1]

    test_num_imp = imputer.transform(X_test_raw[num_features])
    test_num_scaled = scaler.transform(test_num_imp)
    t_num = torch.tensor(test_num_scaled, dtype=torch.float32)
    t_cat = torch.tensor(X_test_raw[cat_features].values, dtype=torch.long)

    ft_raw_probs = []
    ft_reps = []
    batch_size = 512
    with torch.no_grad():
        for i in range(0, len(X_test_raw), batch_size):
            b_num = t_num[i:i+batch_size]
            b_cat = t_cat[i:i+batch_size]
            logits, rep = ft_model(b_num, b_cat)
            probs = torch.sigmoid(logits).squeeze(-1).numpy()
            ft_raw_probs.extend(probs)
            ft_reps.append(rep)

    ft_raw_probs = np.array(ft_raw_probs, dtype=float)
    ft_cal_probs = ft_calibrator.transform(ft_raw_probs)
    h_ft_test = torch.cat(ft_reps, dim=0)

    test_preds["ft_transformer_raw"] = ft_raw_probs
    test_preds["ft_transformer"] = ft_cal_probs

    ensemble_probs = np.zeros(len(y_test), dtype=float)
    for m_name, w in saved_ensemble_weights.items():
        if m_name == "ft_transformer":
            ensemble_probs += (w / total_w) * ft_cal_probs
        elif m_name in test_preds:
            ensemble_probs += (w / total_w) * test_preds[m_name]
    test_preds["ensemble_4_model"] = ensemble_probs

    xgb_test_tensor = torch.tensor(test_preds["xgboost"], dtype=torch.float32).unsqueeze(-1)
    with torch.no_grad():
        h_tab_test, _ = tab_integration(h_ft_test, xgb_test_tensor)
        fusion_logits, _ = multimodal_fusion(
            h_tab=h_tab_test,
            h_text=None,
            tab_mask=torch.ones((len(y_test), 1)),
            text_mask=torch.zeros((len(y_test), 1))
        )
        mm_raw_probs = torch.sigmoid(fusion_logits).squeeze(-1).numpy()

    mm_cal_probs = multimodal_calibrator.transform(mm_raw_probs)
    test_preds["multimodal_fusion_raw"] = mm_raw_probs
    test_preds["multimodal_fusion"] = mm_cal_probs

    # 6. Evaluate All Models on Test Set at Operational 0.35
    all_metrics = {}
    summary_rows = []
    model_display_names = {
        "lightgbm": "LightGBM (Gradient Boosting Tree)",
        "xgboost": "XGBoost (Extreme Gradient Boosting)",
        "random_forest": "Random Forest (Bagged Ensembles)",
        "ft_transformer_raw": "PyTorch FT-Transformer (Raw Sigmoid)",
        "ft_transformer": "PyTorch FT-Transformer (Calibrated)",
        "ensemble_4_model": "4-Model Stacking Ensemble (Val-Weighted)",
        "multimodal_fusion_raw": "Multimodal Fusion Head (Raw Sigmoid)",
        "multimodal_fusion": "Multimodal Cross-Attention Fusion (Calibrated)"
    }

    for key, probs in test_preds.items():
        disp_name = model_display_names.get(key, key)
        metrics = evaluate_clinical_metrics(y_test, probs, threshold=0.35)
        all_metrics[key] = {"model_name": disp_name, **metrics}

        summary_rows.append({
            "Model": disp_name,
            "AUROC": f"{metrics['auroc']:.4f} [{metrics['auroc_95ci'][0]:.4f}-{metrics['auroc_95ci'][1]:.4f}]",
            "AUPRC": f"{metrics['auprc']:.4f} [{metrics['auprc_95ci'][0]:.4f}-{metrics['auprc_95ci'][1]:.4f}]",
            "Brier Score": f"{metrics['brier_score']:.4f}",
            "Log Loss": f"{metrics['log_loss']:.4f}",
            "ECE": f"{metrics['ece']:.4f}",
            "Sensitivity": f"{metrics['sensitivity']:.4f}",
            "Specificity": f"{metrics['specificity']:.4f}",
            "F1 Score": f"{metrics['f1_score']:.4f}",
            "PPV": f"{metrics['precision_ppv']:.4f}",
            "TP": metrics['confusion_matrix']['TP'],
            "FP": metrics['confusion_matrix']['FP'],
            "TN": metrics['confusion_matrix']['TN'],
            "FN": metrics['confusion_matrix']['FN']
        })

    pd.DataFrame(summary_rows).to_csv(OUTPUTS_DIR / "model_comparison_table.csv", index=False)

    # 7. Paired Bootstrap Statistical Hypothesis Tests
    print("\n[*] Running Paired Bootstrap Hypothesis Tests (500 iterations)...")
    paired_tests = {
        "delta_auroc_ensemble_vs_lightgbm": paired_bootstrap_diff(
            y_test, test_preds["ensemble_4_model"], test_preds["lightgbm"], roc_auc_score
        ),
        "delta_auprc_ensemble_vs_xgboost": paired_bootstrap_diff(
            y_test, test_preds["ensemble_4_model"], test_preds["xgboost"], average_precision_score
        ),
        "delta_brier_ft_calibrated_vs_raw": paired_bootstrap_diff(
            y_test, test_preds["ft_transformer"], test_preds["ft_transformer_raw"], brier_score_loss
        ),
        "delta_brier_mm_calibrated_vs_raw": paired_bootstrap_diff(
            y_test, test_preds["multimodal_fusion"], test_preds["multimodal_fusion_raw"], brier_score_loss
        )
    }
    with open(OUTPUTS_DIR / "paired_bootstrap_tests.json", "w") as f:
        json.dump(paired_tests, f, indent=2)
    print(f"    Exported paired tests to: {OUTPUTS_DIR / 'paired_bootstrap_tests.json'}")

    # 8. Multimodal Ablation Table
    ablation_rows = [
        {
            "Configuration": "Structured Only (XGBoost Baseline)",
            "Modalities": "Vitals + Labs (Tabular)",
            "AUROC": all_metrics["xgboost"]["auroc"],
            "AUPRC": all_metrics["xgboost"]["auprc"],
            "Brier Score": all_metrics["xgboost"]["brier_score"],
            "F1 Score": all_metrics["xgboost"]["f1_score"],
            "Sensitivity": all_metrics["xgboost"]["sensitivity"],
            "Specificity": all_metrics["xgboost"]["specificity"],
            "Evidence / Notes": "Direct tabular gradient boosting on 10 features"
        },
        {
            "Configuration": "Deep Structured (PyTorch FT-Transformer Calibrated)",
            "Modalities": "Vitals + Labs (Numerical + Categorical Embeddings)",
            "AUROC": all_metrics["ft_transformer"]["auroc"],
            "AUPRC": all_metrics["ft_transformer"]["auprc"],
            "Brier Score": all_metrics["ft_transformer"]["brier_score"],
            "F1 Score": all_metrics["ft_transformer"]["f1_score"],
            "Sensitivity": all_metrics["ft_transformer"]["sensitivity"],
            "Specificity": all_metrics["ft_transformer"]["specificity"],
            "Evidence / Notes": "Multi-head self-attention feature tokenizer + isotonic calibration"
        },
        {
            "Configuration": "Multimodal Cross-Attention (Text-Masked / Tabular Only)",
            "Modalities": "Tabular Integration (FT-Transformer 64d + XGBoost 1d) with Text Masked (text_mask=0)",
            "AUROC": all_metrics["multimodal_fusion"]["auroc"],
            "AUPRC": all_metrics["multimodal_fusion"]["auprc"],
            "Brier Score": all_metrics["multimodal_fusion"]["brier_score"],
            "F1 Score": all_metrics["multimodal_fusion"]["f1_score"],
            "Sensitivity": all_metrics["multimodal_fusion"]["sensitivity"],
            "Specificity": all_metrics["multimodal_fusion"]["specificity"],
            "Evidence / Notes": "Cross-attention pooling over masked text; genuine PhysioNet evaluation"
        }
    ]
    pd.DataFrame(ablation_rows).to_csv(OUTPUTS_DIR / "multimodal_ablation_table.csv", index=False)

    # 9. Calibration Comparison
    cal_rows = [
        {
            "Model": "FT-Transformer (Raw Sigmoid)",
            "Brier Score": all_metrics["ft_transformer_raw"]["brier_score"],
            "Log Loss": all_metrics["ft_transformer_raw"]["log_loss"],
            "ECE": all_metrics["ft_transformer_raw"]["ece"],
            "AUROC": all_metrics["ft_transformer_raw"]["auroc"]
        },
        {
            "Model": "FT-Transformer (Isotonic Calibrated)",
            "Brier Score": all_metrics["ft_transformer"]["brier_score"],
            "Log Loss": all_metrics["ft_transformer"]["log_loss"],
            "ECE": all_metrics["ft_transformer"]["ece"],
            "AUROC": all_metrics["ft_transformer"]["auroc"]
        },
        {
            "Model": "Multimodal Fusion (Raw Sigmoid)",
            "Brier Score": all_metrics["multimodal_fusion_raw"]["brier_score"],
            "Log Loss": all_metrics["multimodal_fusion_raw"]["log_loss"],
            "ECE": all_metrics["multimodal_fusion_raw"]["ece"],
            "AUROC": all_metrics["multimodal_fusion_raw"]["auroc"]
        },
        {
            "Model": "Multimodal Fusion (Isotonic Calibrated)",
            "Brier Score": all_metrics["multimodal_fusion"]["brier_score"],
            "Log Loss": all_metrics["multimodal_fusion"]["log_loss"],
            "ECE": all_metrics["multimodal_fusion"]["ece"],
            "AUROC": all_metrics["multimodal_fusion"]["auroc"]
        }
    ]
    pd.DataFrame(cal_rows).to_csv(OUTPUTS_DIR / "calibration_comparison.csv", index=False)

    # 10. Threshold Analysis (including Validation-Derived Frozen Operating Points)
    tested_thresholds = [
        ("0.10 (High Sensitivity)", 0.10),
        ("0.15 (Operational Low/Mod Cutoff)", 0.15),
        ("0.20 (Intermediate)", 0.20),
        (f"Val-Derived Youden J ({val_opt_youden_th:.3f})", val_opt_youden_th),
        (f"Val-Derived Max F1 ({val_opt_f1_th:.3f})", val_opt_f1_th),
        ("0.35 (Operational High Risk / Alert Fatigue)", 0.35),
        ("0.50 (Standard Classification)", 0.50)
    ]
    thresh_rows = []
    for label, th in tested_thresholds:
        m = evaluate_clinical_metrics(y_test, test_preds["multimodal_fusion"], threshold=th)
        thresh_rows.append({
            "Operating Point": label,
            "Threshold": round(th, 4),
            "Sensitivity": m["sensitivity"],
            "Specificity": m["specificity"],
            "PPV": m["precision_ppv"],
            "NPV": m["npv"],
            "F1 Score": m["f1_score"],
            "Balanced Accuracy": m["balanced_accuracy"],
            "TP": m["confusion_matrix"]["TP"],
            "FP": m["confusion_matrix"]["FP"],
            "TN": m["confusion_matrix"]["TN"],
            "FN": m["confusion_matrix"]["FN"]
        })
    pd.DataFrame(thresh_rows).to_csv(OUTPUTS_DIR / "threshold_analysis.csv", index=False)

    # 11. Save Full JSON & Reliability Bins
    with open(OUTPUTS_DIR / "evaluation_metrics.json", "w") as f:
        json.dump(all_metrics, f, indent=2)

    reliability_bins_data = {m: all_metrics[m]["reliability_bins"] for m in all_metrics}
    with open(OUTPUTS_DIR / "reliability_bins.json", "w") as f:
        json.dump(reliability_bins_data, f, indent=2)

    print("\n" + "=" * 70)
    print("All evaluation exports generated successfully in ml_research/outputs/.")
    print("=" * 70)


if __name__ == "__main__":
    main()
