"""
Génération du graphique de classement des actions S&P 500 prédites.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from datetime import datetime

RESULTS_DIR = "/home/ubuntu/financial_pred/results"
TODAY = datetime.today().strftime("%d %B %Y")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 12,
    "figure.dpi": 150,
})

df = pd.read_csv(f"{RESULTS_DIR}/predictions_now.csv")
top30 = df.head(30).copy()
top30["rank_label"] = top30["rank"].astype(str)

# Secteurs approximatifs (basés sur la connaissance du S&P 500)
SECTORS = {
    "WBA": "Consommation", "ARE": "Immobilier", "MRNA": "Santé", "F": "Auto",
    "CNC": "Santé", "AMGN": "Santé", "BIIB": "Santé", "LKQ": "Auto",
    "SOLV": "Industrie", "CTLT": "Santé", "VTRS": "Santé", "GEHC": "Santé",
    "HSIC": "Santé", "DLTR": "Consommation", "NCLH": "Loisirs",
    "PWR": "Industrie", "NTRS": "Finance", "JPM": "Finance", "GRMN": "Techno",
    "CRM": "Techno", "DAY": "Industrie", "BBWI": "Consommation",
    "VTR": "Immobilier", "MAR": "Loisirs", "WYNN": "Loisirs",
    "GEV": "Industrie", "TYL": "Techno", "HST": "Immobilier",
    "TTWO": "Techno", "EPAM": "Techno",
}
SECTOR_COLORS = {
    "Finance": "#3498db", "Techno": "#9b59b6", "Santé": "#2ecc71",
    "Industrie": "#e67e22", "Consommation": "#e74c3c", "Immobilier": "#1abc9c",
    "Loisirs": "#f39c12", "Auto": "#95a5a6", "Autre": "#7f8c8d",
}

def get_color(ticker):
    sector = SECTORS.get(ticker, "Autre")
    return SECTOR_COLORS.get(sector, "#7f8c8d")

# ─── Figure principale : Top 30 ranking ───────────────────────────────────────
fig = plt.figure(figsize=(20, 16))
gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

# 1. Barres horizontales - Score du modèle (Top 30)
ax1 = fig.add_subplot(gs[0, :])
colors_bar = [get_color(t) for t in top30["ticker"]]
bars = ax1.barh(top30["ticker"][::-1], top30["score"][::-1],
                color=colors_bar[::-1], edgecolor="white", height=0.7)
ax1.axvline(x=0, color="black", linewidth=1.0, linestyle="--", alpha=0.5)
ax1.set_xlabel("Score du modèle (rendement excédentaire prédit à 1 an)", fontsize=11)
ax1.set_title(f"Top 30 — Actions S&P 500 prédites pour surperformer\n"
              f"Modèle XGBoost | Données au {TODAY}",
              fontweight="bold", fontsize=13)

# Valeurs sur les barres
for bar, (_, row) in zip(bars[::-1], top30.iterrows()):
    ax1.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
             f"{row['score']:+.3f}  ${row['price']:.2f}",
             va="center", ha="left", fontsize=8, color="#2c3e50")

# Légende secteurs
legend_patches = [mpatches.Patch(color=c, label=s) for s, c in SECTOR_COLORS.items()
                  if s in [SECTORS.get(t, "Autre") for t in top30["ticker"]]]
ax1.legend(handles=legend_patches, loc="lower right", fontsize=8,
           ncol=2, title="Secteur", title_fontsize=9, framealpha=0.9)
ax1.set_xlim(-0.02, top30["score"].max() * 1.25)
ax1.spines["top"].set_visible(False)
ax1.spines["right"].set_visible(False)

# 2. Scatter : Earnings Yield vs Score (top 30)
ax2 = fig.add_subplot(gs[1, 0])
sc = ax2.scatter(top30["earnings_yield"] * 100, top30["score"],
                 c=[get_color(t) for t in top30["ticker"]],
                 s=80, alpha=0.8, edgecolors="white", linewidth=0.5)
for _, row in top30.iterrows():
    ax2.annotate(row["ticker"],
                 (row["earnings_yield"] * 100, row["score"]),
                 fontsize=7, ha="center", va="bottom",
                 xytext=(0, 4), textcoords="offset points", color="#2c3e50")
ax2.axhline(y=0, color="gray", linewidth=0.8, linestyle="--")
ax2.axvline(x=0, color="gray", linewidth=0.8, linestyle="--")
ax2.set_xlabel("Earnings Yield (%)", fontsize=10)
ax2.set_ylabel("Score du modèle", fontsize=10)
ax2.set_title("Valorisation vs Score (Top 30)", fontweight="bold")
ax2.spines["top"].set_visible(False)
ax2.spines["right"].set_visible(False)

# 3. Scatter : Momentum 20/200j vs Score
ax3 = fig.add_subplot(gs[1, 1])
# Filtrer les NaN pour le momentum
top30_mom = top30.dropna(subset=["mom_20_200"])
sc3 = ax3.scatter(top30_mom["mom_20_200"] * 100, top30_mom["score"],
                  c=[get_color(t) for t in top30_mom["ticker"]],
                  s=80, alpha=0.8, edgecolors="white", linewidth=0.5)
for _, row in top30_mom.iterrows():
    ax3.annotate(row["ticker"],
                 (row["mom_20_200"] * 100, row["score"]),
                 fontsize=7, ha="center", va="bottom",
                 xytext=(0, 4), textcoords="offset points", color="#2c3e50")
ax3.axhline(y=0, color="gray", linewidth=0.8, linestyle="--")
ax3.axvline(x=0, color="gray", linewidth=0.8, linestyle="--")
ax3.set_xlabel("Momentum 20j/200j (%)", fontsize=10)
ax3.set_ylabel("Score du modèle", fontsize=10)
ax3.set_title("Momentum vs Score (Top 30)", fontweight="bold")
ax3.spines["top"].set_visible(False)
ax3.spines["right"].set_visible(False)

# Note de bas de page
fig.text(0.5, 0.01,
         "Note : Le modèle prédit le rendement excédentaire à 1 an par rapport au S&P 500. "
         "Ce n'est pas un conseil d'investissement. Basé sur données fondamentales et momentum.",
         ha="center", fontsize=8, style="italic", color="#7f8c8d")

plt.savefig(f"{RESULTS_DIR}/ranking_top30.png", bbox_inches="tight", dpi=150)
print(f"Sauvegardé : {RESULTS_DIR}/ranking_top30.png")

# ─── Figure 2 : Tableau détaillé Top 20 ──────────────────────────────────────
fig2, ax_t = plt.subplots(figsize=(18, 10))
ax_t.axis("off")
fig2.suptitle(f"Top 20 Actions S&P 500 — Prédictions Modèle XGBoost ({TODAY})",
              fontweight="bold", fontsize=14, y=0.98)

top20 = df.head(20).copy()

# Formater les colonnes
def fmt_pct(x):
    if pd.isna(x): return "N/A"
    return f"{x*100:+.1f}%"
def fmt_num(x, dec=2):
    if pd.isna(x): return "N/A"
    return f"{x:.{dec}f}"

table_data = []
for _, row in top20.iterrows():
    table_data.append([
        str(int(row["rank"])),
        row["ticker"],
        f"${row['price']:.2f}",
        f"{row['score']:+.4f}",
        fmt_pct(row["earnings_yield"]),
        fmt_pct(row["fcf_yield"]),
        fmt_pct(row["roic"]),
        fmt_pct(row["rev_growth_5y"]),
        fmt_pct(row["ni_growth_5y"]),
        fmt_pct(row["mom_20_200"]),
    ])

col_labels = ["Rang", "Ticker", "Prix", "Score\nModèle",
              "Earnings\nYield", "FCF\nYield", "ROIC",
              "Croiss.\nCA 5a", "Croiss.\nBN 5a", "Momentum\n20/200j"]

table = ax_t.table(
    cellText=table_data,
    colLabels=col_labels,
    loc="center",
    cellLoc="center",
)
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.0, 1.8)

# Style du tableau
for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_facecolor("#2c3e50")
        cell.set_text_props(color="white", fontweight="bold")
        cell.set_height(0.08)
    elif row % 2 == 0:
        cell.set_facecolor("#f0f4f8")
    else:
        cell.set_facecolor("#ffffff")
    # Colorer la colonne Score
    if col == 3 and row > 0:
        cell.set_facecolor("#d5f5e3")
        cell.set_text_props(fontweight="bold", color="#1a7a4a")
    # Colorer la colonne Rang
    if col == 0 and row > 0:
        cell.set_facecolor("#eaf2ff")
    cell.set_edgecolor("#dee2e6")

fig2.text(0.5, 0.02,
          "Avertissement : Ces prédictions sont basées sur un modèle quantitatif entraîné sur données historiques 2013-2023. "
          "Elles ne constituent pas un conseil en investissement. Les performances passées ne garantissent pas les résultats futurs.",
          ha="center", fontsize=8, style="italic", color="#e74c3c",
          wrap=True)

plt.savefig(f"{RESULTS_DIR}/ranking_table_top20.png", bbox_inches="tight", dpi=150)
print(f"Sauvegardé : {RESULTS_DIR}/ranking_table_top20.png")

# ─── Figure 3 : Distribution des scores ──────────────────────────────────────
fig3, axes3 = plt.subplots(1, 2, figsize=(14, 5))
fig3.suptitle("Distribution des Scores — S&P 500 complet", fontweight="bold", fontsize=12)

# Histogramme
ax_h = axes3[0]
ax_h.hist(df["score"], bins=40, color="#3498db", alpha=0.7, edgecolor="white")
ax_h.axvline(x=df["score"].quantile(0.9), color="#e74c3c", linestyle="--",
             linewidth=1.5, label=f"P90 = {df['score'].quantile(0.9):.3f}")
ax_h.axvline(x=df["score"].quantile(0.1), color="#e67e22", linestyle="--",
             linewidth=1.5, label=f"P10 = {df['score'].quantile(0.1):.3f}")
ax_h.axvline(x=0, color="black", linewidth=1.0)
ax_h.set_xlabel("Score du modèle (rendement excédentaire prédit)", fontsize=10)
ax_h.set_ylabel("Nombre d'actions", fontsize=10)
ax_h.set_title("Distribution des scores", fontweight="bold")
ax_h.legend(fontsize=9)
ax_h.spines["top"].set_visible(False)
ax_h.spines["right"].set_visible(False)

# Boxplot par décile
ax_b = axes3[1]
decile_data = [df[df["decile"] == d]["score"].values for d in range(1, 11)]
bp = ax_b.boxplot(decile_data, patch_artist=True, medianprops={"color": "white", "linewidth": 2})
colors_dec = plt.cm.RdYlGn(np.linspace(0.1, 0.9, 10))
for patch, color in zip(bp["boxes"], colors_dec):
    patch.set_facecolor(color)
ax_b.set_xlabel("Décile (1=Bottom, 10=Top)", fontsize=10)
ax_b.set_ylabel("Score du modèle", fontsize=10)
ax_b.set_title("Scores par décile", fontweight="bold")
ax_b.axhline(y=0, color="gray", linewidth=0.8, linestyle="--")
ax_b.spines["top"].set_visible(False)
ax_b.spines["right"].set_visible(False)

plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/score_distribution.png", bbox_inches="tight", dpi=150)
print(f"Sauvegardé : {RESULTS_DIR}/score_distribution.png")

print("\nTous les graphiques de classement générés avec succès.")
print(f"\nTop 5 actions prédites pour surperformer :")
for _, row in df.head(5).iterrows():
    print(f"  #{int(row['rank'])} {row['ticker']:6s} score={row['score']:+.4f}  prix=${row['price']:.2f}")
