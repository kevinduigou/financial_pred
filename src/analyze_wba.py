"""
Analyse détaillée de WBA (Walgreens Boots Alliance) :
- Positionnement de ses features par rapport à l'univers S&P 500
- SHAP values individuelles (waterfall plot)
- Comparaison avec des cas similaires dans le dataset d'entraînement
"""
import sys, os, json
sys.path.insert(0, "/home/ubuntu/financial_pred/src")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import shap
import xgboost as xgb
from config import FEATURE_COLS, TARGET_COL

RESULTS_DIR = "/home/ubuntu/financial_pred/results"
MODELS_DIR  = "/home/ubuntu/financial_pred/models"
DATA_DIR    = "/home/ubuntu/financial_pred/data"

FEATURE_LABELS = {
    "oil_mom_50_200":       "WTI Momentum 50/200j",
    "mom_20_200":           "Stock Momentum 20/200j",
    "earnings_yield":       "Earnings Yield",
    "shares_growth_5y":     "Dilution actions 5 ans",
    "rev_growth_5y":        "Croissance CA 5 ans",
    "roic":                 "ROIC",
    "oil_mom_20_200":       "WTI Momentum 20/200j",
    "cf_growth_5y":         "Croissance FCF 5 ans",
    "fcf_yield":            "FCF Yield",
    "lt_liabilities_ratio": "Ratio dettes LT",
    "ni_growth_5y":         "Croissance BN 5 ans",
    "mom_50_200":           "Stock Momentum 50/200j",
    "mom_20_50":            "Stock Momentum 20/50j",
    "oil_mom_20_50":        "WTI Momentum 20/50j",
}

# ─── Charger modèle et données ────────────────────────────────────────────────
model = xgb.XGBRegressor()
model.load_model(os.path.join(MODELS_DIR, "xgboost_final.json"))

df_pred = pd.read_csv(os.path.join(RESULTS_DIR, "predictions_now.csv"))
df_train = pd.read_parquet(os.path.join(DATA_DIR, "dataset_raw.parquet"))
df_train_raw = df_train[(df_train["date"] >= "2013-01-01") & (df_train["date"] <= "2023-12-31")]

feature_cols = [c for c in FEATURE_COLS if c in df_pred.columns]

# Winsorisation (bornes du train)
X_all = df_pred[feature_cols].copy()
for col in feature_cols:
    if col in df_train_raw.columns:
        lo = df_train_raw[col].quantile(0.01)
        hi = df_train_raw[col].quantile(0.99)
        X_all[col] = X_all[col].clip(lo, hi)
X_all = X_all.fillna(0)

# Isoler WBA
wba_idx = df_pred[df_pred["ticker"] == "WBA"].index[0]
wba_row = df_pred.loc[wba_idx]
X_wba = X_all.loc[[wba_idx]]

# SHAP values pour tout l'univers
explainer = shap.TreeExplainer(model)
shap_values_all = explainer(X_all)
shap_wba = shap_values_all[df_pred.index.get_loc(wba_idx)]

print("=== WBA Features ===")
for col in feature_cols:
    raw_val = wba_row[col]
    shap_val = shap_wba.values[feature_cols.index(col)]
    # Percentile dans l'univers
    pct = (df_pred[col].dropna() < raw_val).mean() * 100
    label = FEATURE_LABELS.get(col, col)
    print(f"  {label:30s}: val={raw_val:+.4f}  SHAP={shap_val:+.4f}  pct={pct:.0f}e")

print(f"\nScore WBA: {wba_row['score']:+.4f}")
print(f"SHAP base value: {shap_wba.base_values:.4f}")
print(f"SHAP sum: {shap_wba.values.sum():.4f}")

# ─── Figure 1 : Waterfall SHAP individuel WBA ─────────────────────────────────
fig1, ax1 = plt.subplots(figsize=(12, 7))

shap_vals = shap_wba.values
base_val  = float(shap_wba.base_values)
labels    = [FEATURE_LABELS.get(c, c) for c in feature_cols]

# Trier par valeur absolue
order = np.argsort(np.abs(shap_vals))[::-1]
shap_sorted = shap_vals[order]
labels_sorted = [labels[i] for i in order]
feat_sorted   = [feature_cols[i] for i in order]
raw_sorted    = [float(wba_row[feature_cols[i]]) for i in order]

# Waterfall
cumulative = base_val
positions = []
for i, (sv, lbl, raw) in enumerate(zip(shap_sorted, labels_sorted, raw_sorted)):
    positions.append(cumulative)
    color = "#2ecc71" if sv >= 0 else "#e74c3c"
    ax1.barh(i, sv, left=cumulative, color=color, height=0.6,
             edgecolor="white", linewidth=0.5)
    # Valeur brute de la feature
    x_text = cumulative + sv + (0.003 if sv >= 0 else -0.003)
    ha = "left" if sv >= 0 else "right"
    ax1.text(x_text, i, f"{sv:+.4f}  (val={raw:.3f})",
             va="center", ha=ha, fontsize=8.5, color="#2c3e50")
    cumulative += sv

# Ligne de base et score final
ax1.axvline(x=base_val, color="#7f8c8d", linewidth=1.5, linestyle="--",
            label=f"Valeur de base = {base_val:.4f}")
ax1.axvline(x=cumulative, color="#2c3e50", linewidth=2.0, linestyle="-",
            label=f"Score final WBA = {cumulative:.4f}")

ax1.set_yticks(range(len(labels_sorted)))
ax1.set_yticklabels(labels_sorted, fontsize=9)
ax1.set_xlabel("Contribution SHAP (impact sur le score prédit)", fontsize=11)
ax1.set_title("WBA (Walgreens) — Décomposition SHAP du score\n"
              "Chaque barre montre la contribution d'une feature au score final",
              fontweight="bold", fontsize=13)
ax1.legend(fontsize=9, loc="lower right")
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)
ax1.axvline(x=0, color="black", linewidth=0.8, alpha=0.3)

# Zones colorées
ax1.axvspan(base_val, cumulative, alpha=0.05, color="#2ecc71" if cumulative > base_val else "#e74c3c")

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/wba_shap_waterfall.png", bbox_inches="tight", dpi=150)
print(f"\nSauvegardé : wba_shap_waterfall.png")

# ─── Figure 2 : Positionnement de WBA dans l'univers ─────────────────────────
fig2, axes = plt.subplots(2, 3, figsize=(16, 10))
fig2.suptitle("WBA — Positionnement dans l'univers S&P 500\n"
              "(ligne rouge = valeur WBA, histogramme = distribution de l'univers)",
              fontweight="bold", fontsize=13)

key_features = [
    ("earnings_yield",       "Earnings Yield",        "Valorisation"),
    ("fcf_yield",            "FCF Yield",             "Valorisation"),
    ("roic",                 "ROIC",                  "Rentabilité"),
    ("rev_growth_5y",        "Croissance CA 5 ans",   "Croissance"),
    ("lt_liabilities_ratio", "Ratio dettes LT",       "Bilan"),
    ("mom_20_200",           "Momentum 20/200j",      "Momentum"),
]

for ax, (col, label, category) in zip(axes.flat, key_features):
    vals = df_pred[col].dropna()
    wba_val = float(wba_row[col])
    pct = (vals < wba_val).mean() * 100

    ax.hist(vals, bins=40, color="#3498db", alpha=0.6, edgecolor="white")
    ax.axvline(x=wba_val, color="#e74c3c", linewidth=2.5,
               label=f"WBA = {wba_val:.3f}\n(P{pct:.0f} de l'univers)")

    # Zone médiane
    med = vals.median()
    ax.axvline(x=med, color="#7f8c8d", linewidth=1.2, linestyle="--",
               label=f"Médiane = {med:.3f}")

    shap_val = shap_wba.values[feature_cols.index(col)] if col in feature_cols else 0
    color_shap = "#2ecc71" if shap_val >= 0 else "#e74c3c"
    ax.set_title(f"{label}\n[SHAP = {shap_val:+.4f}]",
                 fontweight="bold", color=color_shap, fontsize=10)
    ax.set_xlabel(f"Valeur ({category})", fontsize=9)
    ax.set_ylabel("Nb actions", fontsize=9)
    ax.legend(fontsize=8, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/wba_positioning.png", bbox_inches="tight", dpi=150)
print(f"Sauvegardé : wba_positioning.png")

# ─── Figure 3 : Comparaison WBA vs cas similaires dans le train ───────────────
# Chercher dans le train des actions avec earnings_yield < -0.5 et score élevé
train_feat = [c for c in FEATURE_COLS if c in df_train_raw.columns]
X_train = df_train_raw[train_feat].copy()
for col in train_feat:
    lo = df_train_raw[col].quantile(0.01)
    hi = df_train_raw[col].quantile(0.99)
    X_train[col] = X_train[col].clip(lo, hi)
X_train = X_train.fillna(0)

df_train_raw2 = df_train_raw.copy()
df_train_raw2["pred_score"] = model.predict(X_train)

# Cas similaires : earnings_yield très négatif + score élevé
similar = df_train_raw2[
    (df_train_raw2["earnings_yield"] < -0.3) &
    (df_train_raw2["pred_score"] > 0.05)
].copy()

print(f"\nCas similaires dans le train (EY < -30% et score > 5%) : {len(similar)}")
if len(similar) > 0:
    cols_show = ["earnings_yield", "fcf_yield",
                 "rev_growth_5y", "pred_score"]
    # Ajouter ticker et date si disponibles
    for c in ["ticker", "date", TARGET_COL]:
        if c in similar.columns:
            cols_show.insert(0, c)
    print(similar[cols_show].head(15).to_string())

# Stats sur les cas similaires
if len(similar) > 10:
    target_col = [c for c in similar.columns if "excess" in c or "return" in c]
    if target_col:
        tc = target_col[0]
        print(f"\nRendement excédentaire réel de ces cas similaires :")
        print(f"  Médiane : {similar[tc].median():.2%}")
        print(f"  Moyenne : {similar[tc].mean():.2%}")
        print(f"  % positifs : {(similar[tc] > 0).mean():.1%}")
        print(f"  N = {len(similar)}")

print("\nAnalyse WBA terminée.")
