"""
Génération des graphiques d'impact des features via SHAP values.
"""
import sys
sys.path.insert(0, "/home/ubuntu/financial_pred/src")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import xgboost as xgb
import shap
import json
import os

RESULTS_DIR = "/home/ubuntu/financial_pred/results"
MODELS_DIR  = "/home/ubuntu/financial_pred/models"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size":   11,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "figure.dpi":  150,
    "axes.grid":   True,
    "grid.alpha":  0.3,
})

# ─── Labels lisibles ──────────────────────────────────────────────────────────
FEATURE_LABELS = {
    "oil_mom_50_200":      "WTI Momentum 50/200j",
    "mom_20_200":          "Stock Momentum 20/200j",
    "earnings_yield":      "Earnings Yield",
    "shares_growth_5y":    "Dilution actions 5 ans",
    "rev_growth_5y":       "Croissance CA 5 ans",
    "roic":                "ROIC",
    "oil_mom_20_200":      "WTI Momentum 20/200j",
    "cf_growth_5y":        "Croissance FCF 5 ans",
    "fcf_yield":           "FCF Yield",
    "lt_liabilities_ratio":"Ratio dettes LT",
    "ni_growth_5y":        "Croissance BN 5 ans",
    "mom_50_200":          "Stock Momentum 50/200j",
    "mom_20_50":           "Stock Momentum 20/50j",
    "oil_mom_20_50":       "WTI Momentum 20/50j",
}

FEATURE_GROUPS = {
    "oil_mom_50_200":      "Macro (Pétrole)",
    "oil_mom_20_200":      "Macro (Pétrole)",
    "oil_mom_20_50":       "Macro (Pétrole)",
    "mom_20_200":          "Momentum Actions",
    "mom_50_200":          "Momentum Actions",
    "mom_20_50":           "Momentum Actions",
    "earnings_yield":      "Valorisation",
    "fcf_yield":           "Valorisation",
    "roic":                "Qualité",
    "lt_liabilities_ratio":"Qualité",
    "rev_growth_5y":       "Croissance",
    "ni_growth_5y":        "Croissance",
    "cf_growth_5y":        "Croissance",
    "shares_growth_5y":    "Dilution",
}

GROUP_COLORS = {
    "Macro (Pétrole)":  "#e67e22",
    "Momentum Actions": "#3498db",
    "Valorisation":     "#2ecc71",
    "Qualité":          "#9b59b6",
    "Croissance":       "#1abc9c",
    "Dilution":         "#e74c3c",
}

# ─── Chargement du modèle et des données ──────────────────────────────────────
print("Chargement du modèle XGBoost final...")
model = xgb.XGBRegressor()
model.load_model(os.path.join(MODELS_DIR, "xgboost_final.json"))

print("Chargement du dataset...")
df = pd.read_parquet("/home/ubuntu/financial_pred/data/dataset_raw.parquet")

from config import FEATURE_COLS, TARGET_COL

feature_cols = [c for c in FEATURE_COLS if c in df.columns]

# Winsorisation (reproduire le preprocessing)
train_raw = df[(df["date"] >= "2013-01-01") & (df["date"] <= "2023-12-31")].dropna(subset=[TARGET_COL]).copy()
val_raw   = df[(df["date"] >= "2024-01-01") & (df["date"] <= "2024-12-31")].dropna(subset=[TARGET_COL]).copy()

for col in feature_cols:
    lo = train_raw[col].quantile(0.01)
    hi = train_raw[col].quantile(0.99)
    train_raw[col] = train_raw[col].clip(lo, hi)
    val_raw[col]   = val_raw[col].clip(lo, hi)

X_train = train_raw[feature_cols].fillna(0)
X_val   = val_raw[feature_cols].fillna(0)
y_val   = val_raw[TARGET_COL]

print(f"Train: {len(X_train)} obs | Val: {len(X_val)} obs | Features: {len(feature_cols)}")

# ─── Calcul des SHAP values ───────────────────────────────────────────────────
print("Calcul des SHAP values (TreeExplainer)...")
explainer    = shap.TreeExplainer(model)
shap_val_arr = explainer.shap_values(X_val)
shap_vals    = pd.DataFrame(shap_val_arr, columns=feature_cols, index=X_val.index)

print("SHAP values calculées.")

# ─── Noms lisibles ────────────────────────────────────────────────────────────
def label(f):
    return FEATURE_LABELS.get(f, f)

def group_color(f):
    g = FEATURE_GROUPS.get(f, "Autre")
    return GROUP_COLORS.get(g, "#7f8c8d")

# ─── Figure 1 : SHAP Summary Bar (mean |SHAP|) ───────────────────────────────
mean_abs_shap = shap_vals.abs().mean().sort_values(ascending=True)
labels_bar    = [label(f) for f in mean_abs_shap.index]
colors_bar    = [group_color(f) for f in mean_abs_shap.index]

fig1, ax1 = plt.subplots(figsize=(10, 7))
bars = ax1.barh(labels_bar, mean_abs_shap.values, color=colors_bar, edgecolor="white", height=0.7)
ax1.set_xlabel("Impact moyen sur la prédiction |SHAP value|", fontsize=12)
ax1.set_title("Impact Global des Features (SHAP — Validation 2024)", fontweight="bold", fontsize=14)

# Légende groupes
from matplotlib.patches import Patch
legend_elements = [Patch(facecolor=c, label=g) for g, c in GROUP_COLORS.items()]
ax1.legend(handles=legend_elements, loc="lower right", fontsize=9,
           framealpha=0.9, title="Catégorie", title_fontsize=9)

# Valeurs sur les barres
for bar, val in zip(bars, mean_abs_shap.values):
    ax1.text(val + 0.0002, bar.get_y() + bar.get_height()/2,
             f"{val:.4f}", va="center", ha="left", fontsize=9, color="#2c3e50")

ax1.set_xlim(0, mean_abs_shap.max() * 1.18)
plt.tight_layout()
out1 = os.path.join(RESULTS_DIR, "shap_bar.png")
plt.savefig(out1, bbox_inches="tight", dpi=150)
print(f"Sauvegardé : {out1}")

# ─── Figure 2 : SHAP Beeswarm (scatter par feature) ──────────────────────────
# Trier les features par |SHAP| décroissant
sorted_features = shap_vals.abs().mean().sort_values(ascending=False).index.tolist()
n_feat = len(sorted_features)

fig2, axes2 = plt.subplots(n_feat, 1, figsize=(11, n_feat * 0.9 + 1.5),
                            sharex=False)
fig2.suptitle("SHAP Beeswarm — Impact Individuel par Feature (Validation 2024)",
              fontweight="bold", fontsize=13, y=1.01)

# Colormap basée sur la valeur de la feature (normalisée)
cmap = plt.cm.RdYlGn

for i, feat in enumerate(sorted_features):
    ax = axes2[i]
    sv   = shap_vals[feat].values
    fv   = X_val[feat].values

    # Normaliser la valeur de la feature pour la couleur
    fv_norm = (fv - np.nanpercentile(fv, 5)) / (np.nanpercentile(fv, 95) - np.nanpercentile(fv, 5) + 1e-9)
    fv_norm = np.clip(fv_norm, 0, 1)
    colors_scatter = cmap(fv_norm)

    # Jitter vertical
    jitter = np.random.uniform(-0.35, 0.35, size=len(sv))
    sc = ax.scatter(sv, jitter, c=fv_norm, cmap=cmap, alpha=0.5, s=8,
                    vmin=0, vmax=1, rasterized=True)
    ax.axvline(x=0, color="black", linewidth=0.8, linestyle="--")
    ax.set_yticks([])
    ax.set_ylabel(label(feat), rotation=0, ha="right", va="center",
                  fontsize=9, labelpad=5)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylim(-1, 1)
    # Couleur de fond par groupe
    ax.set_facecolor(mcolors.to_rgba(group_color(feat), alpha=0.05))
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)

# Colorbar commune
fig2.subplots_adjust(right=0.88, hspace=0.15)
cbar_ax = fig2.add_axes([0.90, 0.15, 0.02, 0.7])
sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
sm.set_array([])
cbar = fig2.colorbar(sm, cax=cbar_ax)
cbar.set_label("Valeur de la feature\n(bas → haut)", fontsize=9)
cbar.set_ticks([0, 0.5, 1])
cbar.set_ticklabels(["Faible", "Médiane", "Élevée"])

axes2[-1].set_xlabel("Valeur SHAP (impact sur la prédiction)", fontsize=11)

out2 = os.path.join(RESULTS_DIR, "shap_beeswarm.png")
plt.savefig(out2, bbox_inches="tight", dpi=150)
print(f"Sauvegardé : {out2}")

# ─── Figure 3 : SHAP Dependence plots (top 6 features) ───────────────────────
top6 = shap_vals.abs().mean().sort_values(ascending=False).head(6).index.tolist()

fig3, axes3 = plt.subplots(2, 3, figsize=(16, 9))
fig3.suptitle("SHAP Dependence Plots — Top 6 Features (Validation 2024)",
              fontweight="bold", fontsize=13)

for ax, feat in zip(axes3.flat, top6):
    sv = shap_vals[feat].values
    fv = X_val[feat].values
    # Couleur par valeur SHAP
    sc = ax.scatter(fv, sv, c=sv, cmap="RdYlGn", alpha=0.4, s=10,
                    vmin=np.percentile(sv, 5), vmax=np.percentile(sv, 95),
                    rasterized=True)
    ax.axhline(y=0, color="black", linewidth=0.8, linestyle="--")
    # Ligne de tendance
    z = np.polyfit(fv[~np.isnan(fv)], sv[~np.isnan(fv)], 1)
    p = np.poly1d(z)
    x_line = np.linspace(np.nanpercentile(fv, 2), np.nanpercentile(fv, 98), 100)
    ax.plot(x_line, p(x_line), color="#2c3e50", linewidth=1.5, linestyle="-",
            label=f"Tendance")
    ax.set_title(label(feat), fontweight="bold", fontsize=11,
                 color=group_color(feat))
    ax.set_xlabel(f"Valeur de {label(feat)}", fontsize=9)
    ax.set_ylabel("Valeur SHAP", fontsize=9)
    fig3.colorbar(sc, ax=ax, shrink=0.8, label="SHAP")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

plt.tight_layout()
out3 = os.path.join(RESULTS_DIR, "shap_dependence.png")
plt.savefig(out3, bbox_inches="tight", dpi=150)
print(f"Sauvegardé : {out3}")

# ─── Figure 4 : Waterfall moyen (contribution nette de chaque feature) ───────
mean_shap = shap_vals.mean()
mean_shap_sorted = mean_shap.reindex(
    mean_shap.abs().sort_values(ascending=False).index
)

labels_wf = [label(f) for f in mean_shap_sorted.index]
vals_wf    = mean_shap_sorted.values
colors_wf  = ["#2ecc71" if v > 0 else "#e74c3c" for v in vals_wf]

fig4, ax4 = plt.subplots(figsize=(10, 7))
bars4 = ax4.barh(labels_wf[::-1], vals_wf[::-1], color=colors_wf[::-1],
                 edgecolor="white", height=0.7)
ax4.axvline(x=0, color="black", linewidth=1.0)
ax4.set_xlabel("Contribution nette moyenne (SHAP value signée)", fontsize=12)
ax4.set_title("Direction de l'Impact des Features (SHAP moyen signé — Validation 2024)",
              fontweight="bold", fontsize=13)

for bar, val in zip(bars4, vals_wf[::-1]):
    offset = 0.0002 if val >= 0 else -0.0002
    ha = "left" if val >= 0 else "right"
    ax4.text(val + offset, bar.get_y() + bar.get_height()/2,
             f"{val:+.4f}", va="center", ha=ha, fontsize=9)

from matplotlib.patches import Patch
legend_wf = [
    Patch(facecolor="#2ecc71", label="Impact positif (↑ rendement prédit)"),
    Patch(facecolor="#e74c3c", label="Impact négatif (↓ rendement prédit)"),
]
ax4.legend(handles=legend_wf, loc="lower right", fontsize=10)
ax4.spines["top"].set_visible(False)
ax4.spines["right"].set_visible(False)
plt.tight_layout()
out4 = os.path.join(RESULTS_DIR, "shap_waterfall_mean.png")
plt.savefig(out4, bbox_inches="tight", dpi=150)
print(f"Sauvegardé : {out4}")

print("\nTous les graphiques SHAP générés avec succès.")
