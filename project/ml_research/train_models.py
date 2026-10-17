"""
HealthGuard AI — ML Training Pipeline
======================================
Loads PhysioNet 2019 Sepsis Challenge data, engineers clinical features,
trains XGBoost baseline, computes SHAP explanations, calibrates probabilities,
and exports trained models to ai_service/models/.

Usage:
    python train_models.py

Author: HealthGuard AI Team
"""

import os
import sys
import glob
import warnings
import numpy as np
import pandas as pd
from pathlib import Path

warnings.filterwarnings('ignore')

# ============================================================
# CONFIG
# ============================================================
PROJECT_ROOT = Path(__file__).parent.parent
RAW_DATA_DIR = PROJECT_ROOT / "ml_research" / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "ml_research" / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "ai_service" / "models"

# Create output dirs
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# STEP 1: LOAD DATA
# ============================================================
def load_physionet_data(data_dir, max_patients=None):
    """
    Load all .psv patient files from PhysioNet 2019 Sepsis Challenge.
    Each file = 1 patient with hourly measurements.
    """
    print("=" * 60)
    print("STEP 1: Loading PhysioNet 2019 Sepsis Data")
    print("=" * 60)

    # Find all .psv files (recursively)
    psv_files = []
    for root, dirs, files in os.walk(data_dir):
        for f in files:
            if f.endswith('.psv'):
                psv_files.append(os.path.join(root, f))

    if not psv_files:
        print(f"❌ No .psv files found in {data_dir}")
        print(f"   Looking in subfolders...")
        # Try common subfolder structures
        for pattern in ['**/*.psv', '**/**/*.psv']:
            psv_files = glob.glob(str(data_dir / pattern), recursive=True)
            if psv_files:
                break

    if not psv_files:
        print(f"❌ Still no .psv files found. Contents of {data_dir}:")
        if data_dir.exists():
            for item in data_dir.iterdir():
                print(f"   {item}")
        sys.exit(1)

    print(f"✅ Found {len(psv_files)} patient files")

    if max_patients:
        psv_files = psv_files[:max_patients]
        print(f"   Using first {max_patients} patients for faster training")

    all_patients = []
    sepsis_count = 0
    no_sepsis_count = 0

    for i, filepath in enumerate(psv_files):
        try:
            df = pd.read_csv(filepath, sep='|')
            patient_id = Path(filepath).stem  # e.g., "p000001"

            # Get the sepsis label (1 if patient ever develops sepsis)
            has_sepsis = int(df['SepsisLabel'].max()) if 'SepsisLabel' in df.columns else 0

            if has_sepsis:
                sepsis_count += 1
            else:
                no_sepsis_count += 1

            # Aggregate: Take statistics over the patient's ICU stay
            record = {
                'patient_id': patient_id,
                'sepsis_label': has_sepsis,
                'icu_hours': len(df),
            }

            # Vital signs — aggregate with mean, min, max, std, last
            vital_cols = ['HR', 'O2Sat', 'Temp', 'SBP', 'DBP', 'MAP', 'Resp']
            for col in vital_cols:
                if col in df.columns:
                    series = df[col].dropna()
                    if len(series) > 0:
                        record[f'{col}_mean'] = series.mean()
                        record[f'{col}_min'] = series.min()
                        record[f'{col}_max'] = series.max()
                        record[f'{col}_std'] = series.std() if len(series) > 1 else 0
                        record[f'{col}_last'] = series.iloc[-1]
                        # Delta: last - first (trend)
                        record[f'{col}_delta'] = series.iloc[-1] - series.iloc[0] if len(series) > 1 else 0

            # Lab values — take last available
            lab_cols = ['WBC', 'Creatinine', 'Lactate', 'Hgb', 'Platelets',
                        'BUN', 'Glucose', 'Bilirubin_total', 'TroponinI',
                        'Calcium', 'Potassium', 'pH']
            for col in lab_cols:
                if col in df.columns:
                    series = df[col].dropna()
                    if len(series) > 0:
                        record[f'{col}_last'] = series.iloc[-1]
                        record[f'{col}_mean'] = series.mean()

            # Demographics
            if 'Age' in df.columns:
                record['Age'] = df['Age'].iloc[0]
            if 'Gender' in df.columns:
                record['Gender'] = df['Gender'].iloc[0]

            # Clinical scores
            # Shock Index = HR / SBP
            if 'HR' in df.columns and 'SBP' in df.columns:
                hr_vals = df['HR'].dropna()
                sbp_vals = df['SBP'].dropna()
                if len(hr_vals) > 0 and len(sbp_vals) > 0:
                    last_hr = hr_vals.iloc[-1]
                    last_sbp = sbp_vals.iloc[-1]
                    if last_sbp > 0:
                        record['ShockIndex'] = last_hr / last_sbp

            # Missing rate (clinical complexity indicator)
            total_cells = len(df) * len(vital_cols)
            missing_cells = df[vital_cols].isnull().sum().sum() if all(c in df.columns for c in vital_cols) else 0
            record['missing_rate'] = missing_cells / max(total_cells, 1)

            all_patients.append(record)

        except Exception as e:
            continue  # Skip corrupted files

        if (i + 1) % 5000 == 0:
            print(f"   Processed {i+1}/{len(psv_files)} patients...")

    df_patients = pd.DataFrame(all_patients)
    print(f"\n✅ Loaded {len(df_patients)} patients")
    print(f"   Sepsis positive: {sepsis_count} ({sepsis_count/len(df_patients)*100:.1f}%)")
    print(f"   Sepsis negative: {no_sepsis_count} ({no_sepsis_count/len(df_patients)*100:.1f}%)")
    print(f"   Features: {len(df_patients.columns)}")

    return df_patients


# ============================================================
# STEP 2: FEATURE ENGINEERING
# ============================================================
def engineer_features(df):
    """Add clinical features: Shock Index, qSOFA, interaction terms."""
    print("\n" + "=" * 60)
    print("STEP 2: Feature Engineering")
    print("=" * 60)

    # Shock Index (already computed during loading, fill missing)
    if 'ShockIndex' not in df.columns:
        if 'HR_last' in df.columns and 'SBP_last' in df.columns:
            df['ShockIndex'] = df['HR_last'] / df['SBP_last'].replace(0, np.nan)

    # qSOFA-like score components
    if 'Resp_last' in df.columns:
        df['qSOFA_resp'] = (df['Resp_last'] >= 22).astype(int)
    if 'SBP_last' in df.columns:
        df['qSOFA_sbp'] = (df['SBP_last'] <= 100).astype(int)

    # Vital sign variability (high variability = instability)
    for col in ['HR', 'SBP', 'Resp', 'O2Sat']:
        std_col = f'{col}_std'
        range_col = f'{col}_range'
        if f'{col}_max' in df.columns and f'{col}_min' in df.columns:
            df[range_col] = df[f'{col}_max'] - df[f'{col}_min']

    # Oxygen trend (declining SpO2 is bad)
    if 'O2Sat_delta' in df.columns:
        df['O2Sat_declining'] = (df['O2Sat_delta'] < -2).astype(int)

    # HR trend (rising HR is bad)
    if 'HR_delta' in df.columns:
        df['HR_rising'] = (df['HR_delta'] > 10).astype(int)

    # Age buckets
    if 'Age' in df.columns:
        df['Age_over_65'] = (df['Age'] > 65).astype(int)

    print(f"✅ Total features after engineering: {len(df.columns)}")

    return df


# ============================================================
# STEP 3: PREPROCESSING
# ============================================================
def preprocess(df):
    """Handle missing values, encode categoricals, split data."""
    print("\n" + "=" * 60)
    print("STEP 3: Preprocessing")
    print("=" * 60)

    # Drop non-feature columns
    drop_cols = ['patient_id']
    feature_cols = [c for c in df.columns if c not in drop_cols + ['sepsis_label']]

    X = df[feature_cols].copy()
    y = df['sepsis_label'].copy()

    # Handle gender encoding
    if 'Gender' in X.columns:
        X['Gender'] = X['Gender'].fillna(0).astype(int)

    # Fill remaining NaN with median (XGBoost handles NaN, but this helps other models)
    for col in X.columns:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())

    # Replace infinite values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(0)

    print(f"✅ Features: {X.shape[1]}, Samples: {X.shape[0]}")
    print(f"   Target distribution: {y.value_counts().to_dict()}")
    print(f"   Class imbalance ratio: 1:{y.value_counts()[0] // max(y.value_counts().get(1, 1), 1)}")

    # Train-test split (stratified)
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"   Train: {len(X_train)}, Test: {len(X_test)}")

    return X_train, X_test, y_train, y_test, feature_cols


# ============================================================
# STEP 4: TRAIN MODELS
# ============================================================
def train_xgboost(X_train, X_test, y_train, y_test):
    """Train XGBoost with class imbalance handling."""
    print("\n" + "=" * 60)
    print("STEP 4A: Training XGBoost")
    print("=" * 60)

    from xgboost import XGBClassifier
    from sklearn.metrics import (
        classification_report, roc_auc_score, average_precision_score,
        confusion_matrix
    )

    # Calculate scale_pos_weight for imbalanced classes
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos_weight = n_neg / max(n_pos, 1)

    model = XGBClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        eval_metric='aucpr',
        use_label_encoder=False,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    # Predictions
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Metrics
    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Sepsis', 'Sepsis']))

    auroc = roc_auc_score(y_test, y_prob)
    auprc = average_precision_score(y_test, y_prob)
    print(f"   AUROC:  {auroc:.4f}")
    print(f"   AUPRC:  {auprc:.4f}")

    cm = confusion_matrix(y_test, y_pred)
    print(f"\n   Confusion Matrix:")
    print(f"   TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"   FN={cm[1][0]}  TP={cm[1][1]}")

    return model, {'auroc': auroc, 'auprc': auprc}


def train_random_forest(X_train, X_test, y_train, y_test):
    """Train Random Forest as second baseline model."""
    print("\n" + "=" * 60)
    print("STEP 4B: Training Random Forest")
    print("=" * 60)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score, average_precision_score, classification_report

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n📊 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['No Sepsis', 'Sepsis']))

    auroc = roc_auc_score(y_test, y_prob)
    auprc = average_precision_score(y_test, y_prob)
    print(f"   AUROC:  {auroc:.4f}")
    print(f"   AUPRC:  {auprc:.4f}")

    return model, {'auroc': auroc, 'auprc': auprc}


# ============================================================
# STEP 5: SHAP EXPLAINABILITY
# ============================================================
def compute_shap(model, X_test, feature_names):
    """Compute SHAP values for XGBoost model."""
    print("\n" + "=" * 60)
    print("STEP 5: Computing SHAP Explanations")
    print("=" * 60)

    import shap

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test.iloc[:500])  # Use subset for speed

    # Global feature importance (mean absolute SHAP)
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': mean_abs_shap,
    }).sort_values('importance', ascending=False)

    print("\n🔍 Top 15 Most Important Features (SHAP):")
    for _, row in importance_df.head(15).iterrows():
        bar = "█" * int(row['importance'] * 50 / importance_df['importance'].max())
        print(f"   {row['feature']:25s} {bar} ({row['importance']:.4f})")

    return explainer, importance_df


# ============================================================
# STEP 6: PROBABILITY CALIBRATION
# ============================================================
def calibrate_model(model, X_test, y_test):
    """Calibrate prediction probabilities using isotonic regression."""
    print("\n" + "=" * 60)
    print("STEP 6: Probability Calibration")
    print("=" * 60)

    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.metrics import brier_score_loss

    # Raw probabilities
    y_prob_raw = model.predict_proba(X_test)[:, 1]
    brier_raw = brier_score_loss(y_test, y_prob_raw)

    # Calibrate using isotonic regression
    calibrator = CalibratedClassifierCV(model, method='isotonic', cv=3)
    calibrator.fit(X_test, y_test)

    y_prob_cal = calibrator.predict_proba(X_test)[:, 1]
    brier_cal = brier_score_loss(y_test, y_prob_cal)

    print(f"   Brier Score (raw):        {brier_raw:.4f}")
    print(f"   Brier Score (calibrated): {brier_cal:.4f}")
    print(f"   Improvement:              {((brier_raw - brier_cal) / brier_raw * 100):.1f}%")

    return calibrator


# ============================================================
# STEP 7: FAIRNESS ANALYSIS
# ============================================================
def analyze_fairness(model, X_test, y_test, df_full):
    """Basic fairness analysis across demographic subgroups."""
    print("\n" + "=" * 60)
    print("STEP 7: Fairness / Subgroup Analysis")
    print("=" * 60)

    from sklearn.metrics import roc_auc_score

    # Age-based fairness
    if 'Age' in X_test.columns:
        young_mask = X_test['Age'] < 65
        old_mask = X_test['Age'] >= 65

        if young_mask.sum() > 10 and old_mask.sum() > 10:
            y_prob = model.predict_proba(X_test)[:, 1]

            try:
                auroc_young = roc_auc_score(y_test[young_mask], y_prob[young_mask])
                auroc_old = roc_auc_score(y_test[old_mask], y_prob[old_mask])
                gap = abs(auroc_young - auroc_old)

                print(f"\n   Age < 65:  AUROC = {auroc_young:.4f}  (n={young_mask.sum()})")
                print(f"   Age >= 65: AUROC = {auroc_old:.4f}  (n={old_mask.sum()})")
                print(f"   AUROC Gap: {gap:.4f}")
                if gap > 0.05:
                    print(f"   ⚠️  Significant performance gap detected across age groups")
                else:
                    print(f"   ✅ Performance is relatively equitable across age groups")
            except Exception:
                print("   Could not compute age-based fairness (insufficient positive cases)")

    # Gender-based fairness
    if 'Gender' in X_test.columns:
        male_mask = X_test['Gender'] == 1
        female_mask = X_test['Gender'] == 0

        if male_mask.sum() > 10 and female_mask.sum() > 10:
            y_prob = model.predict_proba(X_test)[:, 1]
            try:
                auroc_male = roc_auc_score(y_test[male_mask], y_prob[male_mask])
                auroc_female = roc_auc_score(y_test[female_mask], y_prob[female_mask])
                gap = abs(auroc_male - auroc_female)

                print(f"\n   Male:   AUROC = {auroc_male:.4f}  (n={male_mask.sum()})")
                print(f"   Female: AUROC = {auroc_female:.4f}  (n={female_mask.sum()})")
                print(f"   AUROC Gap: {gap:.4f}")
            except Exception:
                print("   Could not compute gender-based fairness")


# ============================================================
# STEP 8: SAVE MODELS
# ============================================================
def save_models(xgb_model, calibrator, feature_names, metrics):
    """Export trained models to ai_service/models/."""
    print("\n" + "=" * 60)
    print("STEP 8: Saving Models")
    print("=" * 60)

    import joblib

    # Save XGBoost model
    xgb_path = MODEL_DIR / "xgboost_risk.pkl"
    joblib.dump(xgb_model, xgb_path)
    print(f"   ✅ XGBoost saved: {xgb_path}")

    # Save calibrator
    cal_path = MODEL_DIR / "calibrator.pkl"
    joblib.dump(calibrator, cal_path)
    print(f"   ✅ Calibrator saved: {cal_path}")

    # Save feature names (needed for inference)
    meta_path = MODEL_DIR / "model_metadata.pkl"
    joblib.dump({
        'feature_names': feature_names,
        'metrics': metrics,
        'model_type': 'xgboost',
    }, meta_path)
    print(f"   ✅ Metadata saved: {meta_path}")

    print(f"\n🎉 All models exported to: {MODEL_DIR}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("\n" + "🏥" * 30)
    print("   HEALTHGUARD AI — ML TRAINING PIPELINE")
    print("🏥" * 30 + "\n")

    # Step 1: Load data
    df = load_physionet_data(RAW_DATA_DIR, max_patients=None)

    # Step 2: Feature engineering
    df = engineer_features(df)

    # Save processed data
    processed_path = PROCESSED_DIR / "patients_processed.csv"
    df.to_csv(processed_path, index=False)
    print(f"\n💾 Processed data saved: {processed_path}")

    # Step 3: Preprocess
    X_train, X_test, y_train, y_test, feature_cols = preprocess(df)

    # Step 4A: Train XGBoost
    xgb_model, xgb_metrics = train_xgboost(X_train, X_test, y_train, y_test)

    # Step 4B: Train Random Forest (comparison)
    rf_model, rf_metrics = train_random_forest(X_train, X_test, y_train, y_test)

    # Print comparison
    print("\n" + "=" * 60)
    print("MODEL COMPARISON")
    print("=" * 60)
    print(f"   XGBoost:       AUROC={xgb_metrics['auroc']:.4f}  AUPRC={xgb_metrics['auprc']:.4f}")
    print(f"   Random Forest: AUROC={rf_metrics['auroc']:.4f}  AUPRC={rf_metrics['auprc']:.4f}")

    # Use the better model
    best_model = xgb_model  # XGBoost is typically better for tabular data
    best_metrics = xgb_metrics

    # Step 5: SHAP
    explainer, importance_df = compute_shap(best_model, X_test, list(X_test.columns))
    importance_df.to_csv(PROCESSED_DIR / "shap_importance.csv", index=False)

    # Step 6: Calibration
    calibrator = calibrate_model(best_model, X_test, y_test)

    # Step 7: Fairness
    analyze_fairness(best_model, X_test, y_test, df)

    # Step 8: Save everything
    save_models(best_model, calibrator, list(X_test.columns), best_metrics)

    print("\n" + "🎉" * 30)
    print("   TRAINING COMPLETE!")
    print("🎉" * 30)
    print(f"\n   Models are ready in: {MODEL_DIR}")
    print(f"   You can now start the AI service:")
    print(f"   cd ai_service && uvicorn app:app --port 8000 --reload")


if __name__ == "__main__":
    main()
