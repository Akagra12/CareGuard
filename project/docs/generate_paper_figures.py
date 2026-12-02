import os
import json

os.environ["MPLCONFIGDIR"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".mpl_cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

DOCS_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(DOCS_DIR, ".."))
OUTPUT_DIR = os.path.join(DOCS_DIR, "figures")
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

GT_PATH = r"C:\Users\AKAGRA\.gemini\antigravity\brain\37bcc7bc-0bb5-4dd2-8949-b1302701a1dc\scratch\paper_ground_truth.json"
EVAL_PATH = os.path.join(ROOT_DIR, "ml_research", "outputs", "evaluation_metrics.json")

with open(GT_PATH, "r") as f:
    gt = json.load(f)
with open(EVAL_PATH, "r") as f:
    eval_metrics = json.load(f)

plt.rcParams.update({
    "font.sans-serif": "DejaVu Sans",
    "font.family": "sans-serif",
    "font.size": 9.5,
    "axes.labelsize": 10,
    "axes.titlesize": 11,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.8,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8
})

# ==============================================================================
# 1. FIG 1: System Architecture Diagram (fig_architecture.png)
# ==============================================================================
fig, ax = plt.subplots(figsize=(9.6, 5.2))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

boxes = [
    {
        "title": "TIER 1: CLIENT FRONTEND (React 19 / Vite 8 / Tailwind CSS)",
        "x": 0.03, "y": 0.75, "w": 0.94, "h": 0.21,
        "bg": "#E8F0FE", "border": "#1967D2",
        "items": [
            "- Structured Vitals & Labs Entry (with CSV batch upload) + Clinical Narrative Input",
            "- Decoupled Badges: Statistical Tier vs. Bedside Safety Status & Escalation Urgency",
            "- Grounded TreeSHAP Biomarker View, ClinicalBERT Saliency & SBAR Handover Modal"
        ]
    },
    {
        "title": "TIER 2: API GATEWAY (Node.js / Express)",
        "x": 0.03, "y": 0.43, "w": 0.45, "h": 0.25,
        "bg": "#E6F4EA", "border": "#137333",
        "items": [
            "- JWT Auth, Role Isolation & Rate Limiting",
            "- pythonBridge.js IPC (45s Resilient Timeout)",
            "- SBAR Formatter & Socket.IO Alert Dispatch",
            "- Payload Normalization & MAP Derivation"
        ]
    },
    {
        "title": "TIER 4: PERSISTENCE (MongoDB)",
        "x": 0.52, "y": 0.43, "w": 0.45, "h": 0.25,
        "bg": "#FEF7E0", "border": "#B06000",
        "items": [
            "- Patient Demographics & Custom Encounter IDs",
            "- Consultation Snapshots & Risk Predictions",
            "- Decoupled Safety & Escalation Audit Logs",
            "- Clinician SBAR Handover Records"
        ]
    },
    {
        "title": "TIER 3: AI INFERENCE MICROSERVICE (Python FastAPI / PyTorch / XGBoost / SHAP)",
        "x": 0.03, "y": 0.03, "w": 0.94, "h": 0.34,
        "bg": "#FCE8E6", "border": "#C5221F",
        "items": [
            "- Calibrated Ensemble & Cross-Attention Fusion (Isotonic Calibrated: LOW <0.15, MOD <0.35, HIGH >=0.35)",
            "- Independent Bedside Physiological Safety Engine (NORMAL / WARNING / CRITICAL)",
            "- Orthogonal Clinical Escalation Classifier (ROUTINE / TIMELY / URGENT)",
            "- Clause-Delimited Negation Parser for Anatomical Infection Focus Extraction",
            "- Cautious Sepsis-3 Shock Screening (R57.9 Alert; Withholds Unconfirmed R65.21)",
            "- Cached shap.TreeExplainer (Log-Odds + Clinical Units) & ClinicalBERT Integrated Gradients"
        ]
    }
]

for b in boxes:
    rect = plt.Rectangle(
        (b["x"], b["y"]), b["w"], b["h"],
        facecolor=b["bg"], edgecolor=b["border"], linewidth=1.6, zorder=2
    )
    ax.add_patch(rect)
    ax.text(
        b["x"] + 0.015, b["y"] + b["h"] - 0.030, b["title"],
        fontsize=9.2, fontweight="bold", color=b["border"], va="top", ha="left", zorder=3
    )
    y_text = b["y"] + b["h"] - 0.075
    step = 0.041
    for item in b["items"]:
        ax.text(
            b["x"] + 0.02, y_text, item,
            fontsize=8.2, color="#202124", va="top", ha="left", zorder=3
        )
        y_text -= step

arrowprops = dict(arrowstyle="-|>", color="#3C4043", lw=1.6, mutation_scale=13)
# Tier 1 <-> Tier 2
ax.annotate("", xy=(0.255, 0.68), xytext=(0.255, 0.75), arrowprops=arrowprops)
# Tier 1 <-> Tier 4 (history read)
ax.annotate("", xy=(0.745, 0.68), xytext=(0.745, 0.75), arrowprops=arrowprops)
# Tier 2 <-> Tier 4
ax.annotate("", xy=(0.52, 0.555), xytext=(0.48, 0.555), arrowprops=arrowprops)
# Tier 2 -> Tier 3
ax.annotate("", xy=(0.255, 0.37), xytext=(0.255, 0.43), arrowprops=arrowprops)
# Tier 3 -> Tier 4
ax.annotate("", xy=(0.745, 0.43), xytext=(0.745, 0.37), arrowprops=arrowprops)

fig1_path = os.path.join(OUTPUT_DIR, "fig_architecture.png")
plt.savefig(fig1_path, bbox_inches="tight", pad_inches=0.08)
plt.close()
print(f"[OK] Saved {fig1_path}")

# ==============================================================================
# 2. FIG 2: Clinical Logic Flowchart (fig_clinical_logic.png)
# ==============================================================================
fig, ax = plt.subplots(figsize=(10.2, 5.1))
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")

nodes = [
    {"text": "Patient Snapshot\nVitals, Labs,\nClinical Note", "x": 0.02, "y": 0.39, "w": 0.16, "h": 0.24, "bg": "#E8EAED", "border": "#3C4043"},
    {"text": "Statistical ML Path\nTabular + Text Fusion\nIsotonic Prob. p", "x": 0.24, "y": 0.69, "w": 0.22, "h": 0.24, "bg": "#E8F0FE", "border": "#1967D2"},
    {"text": "Clause Negation Parser\nSplit Punctuation / Clauses\nSuppress Negated Site\nFallback: Not Established", "x": 0.24, "y": 0.38, "w": 0.22, "h": 0.24, "bg": "#FEF7E0", "border": "#B06000"},
    {"text": "Bedside Safety Gate\nDeterministic Rules\nMAP, Lactate, SpO2,\nResp, Renal, Platelets", "x": 0.24, "y": 0.07, "w": 0.22, "h": 0.24, "bg": "#FCE8E6", "border": "#C5221F"},
    {"text": "Invariant Statistical Tier\np < 0.15 -> LOW\n0.15 <= p < 0.35 -> MOD\np >= 0.35 -> HIGH", "x": 0.52, "y": 0.69, "w": 0.22, "h": 0.24, "bg": "#E8F0FE", "border": "#1967D2"},
    {"text": "Cautious Shock Triage\nHypotension + Lact >= 2\n-> R57.9 Suspected Shock\n(No Unconfirmed R65.21)", "x": 0.52, "y": 0.38, "w": 0.22, "h": 0.24, "bg": "#FEF7E0", "border": "#B06000"},
    {"text": "Decoupled Safety & Action\nSafety: NORMAL, WARN, CRIT\nAction: ROUTINE, TIMELY,\nURGENT (Independent of p)", "x": 0.52, "y": 0.07, "w": 0.22, "h": 0.24, "bg": "#FCE8E6", "border": "#C5221F"},
    {"text": "Unified Clinical Output\n- Calibrated Score p\n- Critical Safety Banner\n- Grounded TreeSHAP\n- Differential + SBAR", "x": 0.79, "y": 0.25, "w": 0.19, "h": 0.50, "bg": "#E6F4EA", "border": "#137333"}
]

for n in nodes:
    rect = plt.Rectangle(
        (n["x"], n["y"]), n["w"], n["h"],
        facecolor=n["bg"], edgecolor=n["border"], linewidth=1.5, zorder=2
    )
    ax.add_patch(rect)
    ax.text(
        n["x"] + n["w"] / 2, n["y"] + n["h"] / 2, n["text"],
        ha="center", va="center", fontsize=8.1, color="#202124", linespacing=1.35, zorder=3
    )

# Connect input -> middle column
ax.annotate("", xy=(0.24, 0.81), xytext=(0.18, 0.55), arrowprops=arrowprops)
ax.annotate("", xy=(0.24, 0.50), xytext=(0.18, 0.51), arrowprops=arrowprops)
ax.annotate("", xy=(0.24, 0.19), xytext=(0.18, 0.47), arrowprops=arrowprops)

# Middle -> right-middle
ax.annotate("", xy=(0.52, 0.81), xytext=(0.46, 0.81), arrowprops=arrowprops)
ax.annotate("", xy=(0.52, 0.50), xytext=(0.46, 0.50), arrowprops=arrowprops)
ax.annotate("", xy=(0.52, 0.19), xytext=(0.46, 0.19), arrowprops=arrowprops)

# Right-middle -> output
ax.annotate("", xy=(0.79, 0.64), xytext=(0.74, 0.81), arrowprops=arrowprops)
ax.annotate("", xy=(0.79, 0.50), xytext=(0.74, 0.50), arrowprops=arrowprops)
ax.annotate("", xy=(0.79, 0.36), xytext=(0.74, 0.19), arrowprops=arrowprops)

fig2_path = os.path.join(OUTPUT_DIR, "fig_clinical_logic.png")
plt.savefig(fig2_path, bbox_inches="tight", pad_inches=0.08)
plt.close()
print(f"[OK] Saved {fig2_path}")

# ==============================================================================
# 3. FIG 3: Exact TreeSHAP Feature Attribution for PT-CRITICAL-03
# ==============================================================================
pt3 = gt["cases"]["PT-CRITICAL-03"]
pt3_shap = pt3["all_shap"]
pt3_feats = pt3["features"]

label_map = [
    ("Temp_last", f"Body Temperature ({pt3_feats['Temp_last']:.2f} \u00b0C)"),
    ("HR_last", f"Heart Rate ({pt3_feats['HR_last']:.0f} bpm)"),
    ("Creatinine_last", f"Serum Creatinine ({pt3_feats['Creatinine_last']:.1f} mg/dL)"),
    ("Resp_last", f"Respiratory Rate ({pt3_feats['Resp_last']:.0f} /min)"),
    ("Lactate_last", f"Serum Lactate ({pt3_feats['Lactate_last']:.1f} mmol/L)"),
    ("WBC_last", f"WBC Count ({pt3_feats['WBC_last']:.1f} K/\u00b5L)"),
    ("SBP_last", f"Systolic BP ({pt3_feats['SBP_last']:.0f} mmHg)"),
    ("Gender", f"Sex ({'Male' if pt3_feats['Gender'] == 1 else 'Female'})"),
    ("Age", f"Age ({pt3_feats['Age']:.0f} yrs)"),
    ("O2Sat_last", f"Oxygen Saturation ({pt3_feats['O2Sat_last']:.0f} %)")
]
# Sort descending by signed SHAP value
items = sorted([(lbl, pt3_shap[k]) for k, lbl in label_map], key=lambda x: x[1], reverse=True)
features_pt3 = [x[0] for x in items]
values_pt3 = [x[1] for x in items]

fig, ax = plt.subplots(figsize=(7.2, 4.3))
y_pos = np.arange(len(features_pt3))
colors = ["#C5221F" if v >= 0 else "#1967D2" for v in values_pt3]
ax.barh(y_pos, values_pt3, color=colors, height=0.64, edgecolor="#333333", linewidth=0.6)
ax.axvline(0, color="#333333", linestyle="--", linewidth=0.9)
ax.set_yticks(y_pos)
ax.set_yticklabels(features_pt3, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("TreeSHAP Value (XGBoost Log-Odds Contribution)")
ax.set_title(
    f"Grounded TreeSHAP Attribution for PT-CRITICAL-03\n"
    f"(Booster Base Value = {pt3['base_value']:.4f}, Multimodal Calibrated Prob = {pt3['score']*100:.1f}%)",
    fontsize=10.0, pad=10
)
ax.grid(axis="x", linestyle=":", alpha=0.6)

for i, v in enumerate(values_pt3):
    sign = "+" if v > 0 else ""
    offset = 0.02 if v >= 0 else -0.02
    ha = "left" if v >= 0 else "right"
    ax.text(v + offset, i, f"{sign}{v:.4f}", va="center", ha=ha, fontsize=8.0, fontweight="bold", color=colors[i])

ax.set_xlim(-0.75, 1.05)
plt.tight_layout()
fig3_path = os.path.join(OUTPUT_DIR, "fig_treeshap_pt03.png")
plt.savefig(fig3_path, bbox_inches="tight")
plt.close()
print(f"[OK] Saved {fig3_path}")

# ==============================================================================
# 4. FIG 4: Real Test-Set ROC & PR Curves (fig_roc_pr_curves.png)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.6))
curves = gt["curves"]

plot_specs = [
    ("lightgbm", "LightGBM", "#137333", "--", 1.6),
    ("xgboost", "XGBoost (Cal.)", "#C5221F", "-", 2.0),
    ("ensemble_4_model", "4-Model Stacking", "#E37400", "-.", 1.6),
    ("multimodal_fusion", "Multimodal (Text-Masked)", "#1967D2", "-", 1.7),
    ("ft_transformer", "FT-Transformer (Cal.)", "#9334E6", ":", 1.5),
    ("random_forest", "Random Forest (Cal.)", "#5F6368", "--", 1.3),
]

for key, name, col, ls, lw in plot_specs:
    c = curves[key]
    ax1.plot(c["fpr"], c["tpr"], color=col, linestyle=ls, lw=lw, label=f"{name} ({c['auroc']:.4f})")
    ax2.plot(c["rec"], c["prec"], color=col, linestyle=ls, lw=lw, label=f"{name} ({c['auprc']:.4f})")

ax1.plot([0, 1], [0, 1], color="#BDC1C6", linestyle=":", lw=1)
ax1.set_xlabel("False Positive Rate (1 - Specificity)")
ax1.set_ylabel("True Positive Rate (Sensitivity)")
ax1.set_title("(a) ROC Curves (Test N = 4,034)", fontsize=10)
ax1.legend(loc="lower right", fontsize=7.0, framealpha=0.92)
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.set_xlim([0.0, 1.0])
ax1.set_ylim([0.0, 1.03])

ax2.axhline(0.0726, color="#9AA0A6", linestyle=":", lw=1.1, label="Prevalence (0.0726)")
ax2.set_xlabel("Recall (Sensitivity)")
ax2.set_ylabel("Precision (PPV)")
ax2.set_title("(b) Precision-Recall Curves (Test N = 4,034)", fontsize=10)
ax2.legend(loc="upper right", fontsize=7.0, framealpha=0.92)
ax2.grid(True, linestyle=":", alpha=0.6)
ax2.set_xlim([0.0, 1.0])
ax2.set_ylim([0.0, 1.02])

plt.tight_layout()
fig4_path = os.path.join(OUTPUT_DIR, "fig_roc_pr_curves.png")
plt.savefig(fig4_path, bbox_inches="tight")
plt.close()
print(f"[OK] Saved {fig4_path}")

# ==============================================================================
# 5. FIG 5: Real Reliability Diagram (fig_calibration_reliability.png)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.5, 4.6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)

def extract_bins(key):
    bins = eval_metrics[key]["reliability_bins"]
    confs = [b["confidence"] for b in bins if b["count"] > 0]
    accs = [b["accuracy"] for b in bins if b["count"] > 0]
    counts = [b["count"] for b in bins]
    centers = [(b["range"][0] + b["range"][1]) / 2.0 for b in bins]
    return confs, accs, counts, centers

c_mm_cal, a_mm_cal, cnt_mm_cal, ctr_mm = extract_bins("multimodal_fusion")
c_xgb, a_xgb, _, _ = extract_bins("xgboost")
c_mm_raw, a_mm_raw, _, _ = extract_bins("multimodal_fusion_raw")
c_ft_raw, a_ft_raw, _, _ = extract_bins("ft_transformer_raw")

ax1.plot([0, 1], [0, 1], "k--", lw=1.1, label="Ideal Calibration")
ax1.plot(c_xgb, a_xgb, "^-", color="#137333", lw=1.7, markersize=5, label="XGBoost Isotonic (ECE = 0.0056)")
ax1.plot(c_mm_cal, a_mm_cal, "s-", color="#C5221F", lw=1.8, markersize=5, label="Multimodal Isotonic (ECE = 0.0089)")
ax1.plot(c_mm_raw, a_mm_raw, "o:", color="#1967D2", lw=1.4, markersize=4.5, label="Multimodal Raw (ECE = 0.2560)")
ax1.plot(c_ft_raw, a_ft_raw, "d:", color="#80868B", lw=1.3, markersize=4, label="FT-Transformer Raw (ECE = 0.2852)")
ax1.set_ylabel("Empirical Positive Fraction")
ax1.set_title("Reliability Diagram on PhysioNet 2019 Held-Out Test Set (N = 4,034)", fontsize=10.2)
ax1.legend(loc="upper left", fontsize=7.4, framealpha=0.92)
ax1.grid(True, linestyle=":", alpha=0.6)
ax1.set_ylim([-0.02, 1.05])

ax2.bar(ctr_mm, cnt_mm_cal, width=0.075, color="#5F6368", edgecolor="#333333", alpha=0.85)
ax2.set_xlabel("Mean Predicted Probability Bin")
ax2.set_ylabel("Samples")
ax2.set_yscale("log")
ax2.set_ylim([1, 6000])
ax2.set_xlim([0.0, 1.0])
ax2.grid(True, linestyle=":", alpha=0.6)

plt.tight_layout()
fig5_path = os.path.join(OUTPUT_DIR, "fig_calibration_reliability.png")
plt.savefig(fig5_path, bbox_inches="tight")
plt.close()
print(f"[OK] Saved {fig5_path}")

# ==============================================================================
# 6. FIG 6: Real Global Test-Set Feature Importance (fig_feature_importance.png)
# ==============================================================================
g_shap = gt["global_mean_abs_shap_test"]
g_names = {
    "Lactate_last": "Serum Lactate (mmol/L)",
    "Temp_last": "Body Temperature (\u00b0C)",
    "Creatinine_last": "Serum Creatinine (mg/dL)",
    "WBC_last": "White Blood Cell Count (K/\u00b5L)",
    "SBP_last": "Systolic Blood Pressure (mmHg)",
    "HR_last": "Heart Rate (bpm)",
    "Resp_last": "Respiratory Rate (/min)",
    "O2Sat_last": "Oxygen Saturation (%)",
    "Age": "Patient Age (years)",
    "Gender": "Patient Sex (binary)"
}
g_items = sorted([(g_names[k], v) for k, v in g_shap.items()], key=lambda x: x[1], reverse=True)
g_labels = [x[0] for x in g_items]
g_vals = [x[1] for x in g_items]

fig, ax = plt.subplots(figsize=(6.8, 3.8))
y_pos = np.arange(len(g_labels))
ax.barh(y_pos, g_vals, color="#1967D2", height=0.62, edgecolor="#333333", linewidth=0.7)
ax.set_yticks(y_pos)
ax.set_yticklabels(g_labels, fontsize=8.5)
ax.invert_yaxis()
ax.set_xlabel("Mean |TreeSHAP Value| Across Test Cohort (N = 4,034)")
ax.set_title("Global XGBoost Feature Importance via TreeSHAP", fontsize=10.4)
ax.grid(axis="x", linestyle=":", alpha=0.6)

for i, v in enumerate(g_vals):
    ax.text(v + 0.008, i, f"{v:.4f}", va="center", ha="left", fontsize=8.0, color="#202124", fontweight="bold")

ax.set_xlim(0, 0.63)
plt.tight_layout()
fig6_path = os.path.join(OUTPUT_DIR, "fig_feature_importance.png")
plt.savefig(fig6_path, bbox_inches="tight")
plt.close()
print(f"[OK] Saved {fig6_path}")

# ==============================================================================
# 7. FIG 7: Real CPU Latency Breakdown (fig_e2e_latency.png)
# ==============================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.3), gridspec_kw={"width_ratios": [1.35, 1.0]})

fast_stages = [
    "Tabular Ensemble (4 models)",
    "ClinicalBERT CLS Forward",
    "Cached TreeSHAP (XGB)",
    "Cross-Attention + Isotonic",
    "Tabular Feature Extract",
    "Safety + Negation + Staging"
]
fast_ms = [253.8, 112.7, 10.4, 3.4, 0.5, 0.4]
y1 = np.arange(len(fast_stages))
ax1.barh(y1, fast_ms, color="#137333", height=0.58, edgecolor="#333333", linewidth=0.7)
ax1.set_yticks(y1)
ax1.set_yticklabels(fast_stages, fontsize=8.0)
ax1.invert_yaxis()
ax1.set_xlabel("Warm CPU Time (ms)")
ax1.set_title("(a) Core Scoring & Rule Stages", fontsize=9.8)
ax1.grid(axis="x", linestyle=":", alpha=0.6)
for i, v in enumerate(fast_ms):
    ax1.text(v + 5, i, f"{v:.1f} ms", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#202124")
ax1.set_xlim(0, 325)

heavy_stages = [
    "Cold Artifact Load",
    "Multimodal Endpoint (w/ IG)",
    "Token Integrated Grad.",
    "Tabular Endpoint (/risk)"
]
heavy_s = [15.08, 2.33, 2.50, 0.30]
cols2 = ["#B06000", "#1967D2", "#5F6368", "#137333"]
y2 = np.arange(len(heavy_stages))
ax2.barh(y2, heavy_s, color=cols2, height=0.52, edgecolor="#333333", linewidth=0.7)
ax2.set_yticks(y2)
ax2.set_yticklabels(heavy_stages, fontsize=8.0)
ax2.invert_yaxis()
ax2.set_xlabel("CPU Wall Time (seconds)")
ax2.set_title("(b) End-to-End vs. Cold Start", fontsize=9.8)
ax2.grid(axis="x", linestyle=":", alpha=0.6)
for i, v in enumerate(heavy_s):
    ax2.text(v + 0.35, i, f"{v:.2f} s", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#202124")
ax2.set_xlim(0, 18.8)

plt.tight_layout()
fig7_path = os.path.join(OUTPUT_DIR, "fig_e2e_latency.png")
plt.savefig(fig7_path, bbox_inches="tight")
plt.close()
print(f"[OK] Saved {fig7_path}")
print("[COMPLETE] All 7 authentic figures generated in docs/figures/!")
