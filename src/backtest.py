"""
Module de backtest et simulation de portefeuille.

Stratégies simulées :
1. Portefeuilles déciles (top 10% long / bottom 10% short)
2. Portefeuille long-short sector-neutral
3. Métriques : rendement annualisé, volatilité, Sharpe, max drawdown, hit rate, turnover
"""

import os
import logging
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from typing import Dict, List, Optional, Tuple

from config import RESULTS_DIR, TARGET_COL, FEATURE_COLS

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Métriques de portefeuille ────────────────────────────────────────────────

def annualized_return(returns: pd.Series, periods_per_year: float = 12) -> float:
    """
    Rendement annualisé à partir de rendements périodiques.
    
    Note : Pour des rendements excédentaires à 1 an (overlapping), chaque
    observation est déjà un rendement annuel. La moyenne est donc directement
    le rendement annuel moyen (pas besoin de multiplier par 12).
    """
    if len(returns) == 0:
        return np.nan
    # Les rendements sont des rendements excédentaires à 1 an
    # Chaque valeur est déjà un rendement annuel
    return returns.mean()


def annualized_volatility(returns: pd.Series, periods_per_year: float = 12) -> float:
    """
    Volatilité annualisée pour des rendements excédentaires à 1 an overlapping.
    
    Pour des rendements à 1 an mesurés mensuellement (overlapping sur 12 mois),
    la correction de Newey-West ou sqrt(12) est appropriée pour la volatilité.
    """
    if len(returns) < 2:
        return np.nan
    # Correction pour overlapping returns : std * sqrt(12)
    return returns.std() * np.sqrt(periods_per_year)


def sharpe_ratio(returns: pd.Series, rf: float = 0.0, periods_per_year: float = 12) -> float:
    """
    Ratio de Sharpe pour des rendements excédentaires à 1 an overlapping.
    Sharpe = mean(r) / (std(r) * sqrt(12))
    """
    ann_ret = annualized_return(returns, periods_per_year)
    ann_vol = annualized_volatility(returns, periods_per_year)
    if ann_vol == 0 or np.isnan(ann_vol):
        return np.nan
    return (ann_ret - rf) / ann_vol


def max_drawdown(returns: pd.Series) -> float:
    """
    Maximum drawdown à partir de rendements excédentaires à 1 an.
    Retourne le pire rendement annuel observé (proxy du max drawdown).
    """
    if len(returns) == 0:
        return np.nan
    # Pour des rendements à 1 an, le max drawdown est le pire rendement
    return returns.min()


def hit_rate(returns: pd.Series) -> float:
    """Proportion de périodes avec rendement positif."""
    if len(returns) == 0:
        return np.nan
    return (returns > 0).mean()


def compute_turnover(
    positions_t: pd.Series,
    positions_t1: pd.Series
) -> float:
    """
    Calcule le turnover entre deux périodes.
    Turnover = somme des changements absolus de positions / 2.
    """
    all_stocks = positions_t.index.union(positions_t1.index)
    p_t = positions_t.reindex(all_stocks, fill_value=0)
    p_t1 = positions_t1.reindex(all_stocks, fill_value=0)
    return (p_t - p_t1).abs().sum() / 2


# ─── Construction des portefeuilles ──────────────────────────────────────────

def build_decile_portfolios(
    df: pd.DataFrame,
    n_deciles: int = 10
) -> pd.DataFrame:
    """
    Construit les portefeuilles déciles à chaque date de rebalancement.

    Args:
        df: DataFrame avec colonnes [date, symbol, y_pred, target_excess_return]
        n_deciles: Nombre de déciles

    Returns:
        DataFrame avec colonnes [date, decile, return_mean, n_stocks]
    """
    rows = []
    for date, group in df.groupby("date"):
        group = group.dropna(subset=["y_pred", TARGET_COL])
        if len(group) < n_deciles * 2:
            continue

        group = group.copy()
        # Utiliser rank-based pour éviter les problèmes de bins dupliqués
        group["decile"] = pd.qcut(
            group["y_pred"].rank(method="first"),
            q=n_deciles,
            labels=range(1, n_deciles + 1)
        )

        for decile, dg in group.groupby("decile"):
            rows.append({
                "date": date,
                "decile": int(decile),
                "return_mean": dg[TARGET_COL].mean(),
                "n_stocks": len(dg),
            })

    return pd.DataFrame(rows)


def build_long_short_portfolio(
    df: pd.DataFrame,
    top_pct: float = 0.1,
    bottom_pct: float = 0.1,
    sector_neutral: bool = False
) -> pd.DataFrame:
    """
    Construit un portefeuille long-short.

    Args:
        df: DataFrame avec [date, symbol, y_pred, target_excess_return, sector (optionnel)]
        top_pct: Fraction des stocks dans le portefeuille long
        bottom_pct: Fraction des stocks dans le portefeuille short
        sector_neutral: Si True, construit un portefeuille sector-neutral

    Returns:
        DataFrame avec [date, long_return, short_return, ls_return, n_long, n_short]
    """
    rows = []
    prev_long = pd.Series(dtype=float)
    prev_short = pd.Series(dtype=float)
    turnovers = []

    for date, group in df.groupby("date"):
        group = group.dropna(subset=["y_pred", TARGET_COL])
        if len(group) < 20:
            continue

        if sector_neutral and "sector" in group.columns:
            long_stocks = []
            short_stocks = []
            for sector, sg in group.groupby("sector"):
                n = len(sg)
                n_long = max(1, int(n * top_pct))
                n_short = max(1, int(n * bottom_pct))
                sg_sorted = sg.sort_values("y_pred", ascending=False)
                long_stocks.append(sg_sorted.head(n_long))
                short_stocks.append(sg_sorted.tail(n_short))
            long_df = pd.concat(long_stocks) if long_stocks else pd.DataFrame()
            short_df = pd.concat(short_stocks) if short_stocks else pd.DataFrame()
        else:
            n = len(group)
            n_long = max(1, int(n * top_pct))
            n_short = max(1, int(n * bottom_pct))
            group_sorted = group.sort_values("y_pred", ascending=False)
            long_df = group_sorted.head(n_long)
            short_df = group_sorted.tail(n_short)

        if long_df.empty or short_df.empty:
            continue

        long_ret = long_df[TARGET_COL].mean()
        short_ret = short_df[TARGET_COL].mean()
        ls_ret = long_ret - short_ret

        # Turnover
        curr_long = pd.Series(
            1 / len(long_df),
            index=long_df["symbol"].values
        )
        curr_short = pd.Series(
            1 / len(short_df),
            index=short_df["symbol"].values
        )
        if len(prev_long) > 0:
            to_long = compute_turnover(curr_long, prev_long)
            to_short = compute_turnover(curr_short, prev_short)
            turnovers.append({"date": date, "turnover": (to_long + to_short) / 2})
        prev_long = curr_long
        prev_short = curr_short

        rows.append({
            "date": date,
            "long_return": long_ret,
            "short_return": short_ret,
            "ls_return": ls_ret,
            "n_long": len(long_df),
            "n_short": len(short_df),
        })

    portfolio_df = pd.DataFrame(rows)
    turnover_df = pd.DataFrame(turnovers) if turnovers else pd.DataFrame(columns=["date", "turnover"])

    return portfolio_df, turnover_df


# ─── Métriques de performance ─────────────────────────────────────────────────

def compute_portfolio_metrics(
    portfolio_df: pd.DataFrame,
    return_col: str = "ls_return",
    name: str = "Long-Short"
) -> Dict:
    """
    Calcule les métriques de performance d'un portefeuille.
    """
    returns = portfolio_df[return_col].dropna()

    if len(returns) == 0:
        return {"name": name, "error": "Pas de données"}

    ann_ret = annualized_return(returns)
    ann_vol = annualized_volatility(returns)
    sharpe = sharpe_ratio(returns)
    mdd = max_drawdown(returns)
    hr = hit_rate(returns)

    metrics = {
        "name": name,
        "n_periods": len(returns),
        "annualized_return": round(ann_ret, 4),
        "annualized_volatility": round(ann_vol, 4),
        "sharpe_ratio": round(sharpe, 4) if not np.isnan(sharpe) else None,
        "max_drawdown": round(mdd, 4),
        "hit_rate": round(hr, 4),
        "mean_monthly_return": round(returns.mean(), 4),
        "median_monthly_return": round(returns.median(), 4),
    }

    logger.info(
        f"[{name}] Ann.Ret={ann_ret:.2%} | Vol={ann_vol:.2%} | "
        f"Sharpe={sharpe:.2f} | MDD={mdd:.2%} | Hit={hr:.2%}"
    )
    return metrics


# ─── Visualisations ───────────────────────────────────────────────────────────

def plot_decile_returns(
    decile_df: pd.DataFrame,
    save_path: Optional[str] = None
) -> None:
    """Graphique des rendements moyens par décile."""
    mean_by_decile = decile_df.groupby("decile")["return_mean"].mean()

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#d73027" if v < 0 else "#1a9850" for v in mean_by_decile.values]
    bars = ax.bar(mean_by_decile.index, mean_by_decile.values * 100, color=colors, edgecolor="black", linewidth=0.5)

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Décile (1 = prédiction la plus faible, 10 = la plus forte)", fontsize=11)
    ax.set_ylabel("Rendement excédentaire moyen (%)", fontsize=11)
    ax.set_title("Rendement excédentaire moyen par décile de prédiction", fontsize=13, fontweight="bold")
    ax.set_xticks(range(1, 11))
    ax.grid(axis="y", alpha=0.3)

    for bar, val in zip(bars, mean_by_decile.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.001 * 100,
                f"{val*100:.2f}%", ha="center", va="bottom", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Graphique déciles sauvegardé : {save_path}")
    plt.close()


def plot_cumulative_returns(
    portfolio_df: pd.DataFrame,
    save_path: Optional[str] = None
) -> None:
    """Graphique des rendements cumulés long, short et long-short."""
    df = portfolio_df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date")

    cum_long = (1 + df["long_return"]).cumprod() - 1
    cum_short = (1 + df["short_return"]).cumprod() - 1
    cum_ls = (1 + df["ls_return"]).cumprod() - 1

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(df["date"], cum_long * 100, label="Long (top 10%)", color="#1a9850", linewidth=1.5)
    ax.plot(df["date"], cum_short * 100, label="Short (bottom 10%)", color="#d73027", linewidth=1.5)
    ax.plot(df["date"], cum_ls * 100, label="Long-Short", color="#2171b5", linewidth=2, linestyle="--")
    ax.axhline(0, color="black", linewidth=0.8, linestyle=":")

    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Rendement cumulé (%)", fontsize=11)
    ax.set_title("Rendements cumulés du portefeuille long-short", fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    plt.xticks(rotation=45)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Graphique rendements cumulés sauvegardé : {save_path}")
    plt.close()


def plot_monthly_ic(
    monthly_ic: pd.Series,
    save_path: Optional[str] = None
) -> None:
    """Graphique de l'IC mensuel."""
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))

    # IC mensuel
    colors = ["#1a9850" if v > 0 else "#d73027" for v in monthly_ic.values]
    ax1.bar(monthly_ic.index, monthly_ic.values, color=colors, alpha=0.7, width=20)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.axhline(monthly_ic.mean(), color="blue", linewidth=1.5, linestyle="--",
                label=f"IC moyen = {monthly_ic.mean():.4f}")
    ax1.set_title("Information Coefficient (IC) mensuel", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Spearman IC", fontsize=11)
    ax1.legend(fontsize=10)
    ax1.grid(alpha=0.3)

    # IC cumulé
    cum_ic = monthly_ic.cumsum()
    ax2.plot(monthly_ic.index, cum_ic.values, color="#2171b5", linewidth=1.5)
    ax2.axhline(0, color="black", linewidth=0.8)
    ax2.set_title("IC cumulé", fontsize=13, fontweight="bold")
    ax2.set_ylabel("IC cumulé", fontsize=11)
    ax2.set_xlabel("Date", fontsize=11)
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Graphique IC mensuel sauvegardé : {save_path}")
    plt.close()


def plot_feature_importance(
    fi_df: pd.DataFrame,
    save_path: Optional[str] = None
) -> None:
    """Graphique de l'importance des features."""
    fig, ax = plt.subplots(figsize=(10, 7))
    fi_sorted = fi_df.sort_values("importance")
    colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(fi_sorted)))

    bars = ax.barh(fi_sorted["feature"], fi_sorted["importance_pct"],
                   color=colors, edgecolor="black", linewidth=0.5)

    ax.set_xlabel("Importance (%)", fontsize=11)
    ax.set_title("Importance des features (XGBoost)", fontsize=13, fontweight="bold")
    ax.grid(axis="x", alpha=0.3)

    for bar, val in zip(bars, fi_sorted["importance_pct"]):
        ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%", va="center", fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info(f"Graphique feature importance sauvegardé : {save_path}")
    plt.close()


# ─── Pipeline complet de backtest ─────────────────────────────────────────────

def run_backtest(
    df_val: pd.DataFrame,
    y_pred_val: np.ndarray,
    monthly_ic: pd.Series,
    feature_importance: pd.DataFrame,
    split_name: str = "validation"
) -> Dict:
    """
    Pipeline complet de backtest et visualisation.

    Args:
        df_val: DataFrame de validation avec target
        y_pred_val: Prédictions du modèle
        monthly_ic: IC mensuel
        feature_importance: DataFrame d'importance des features
        split_name: Nom du split pour les fichiers

    Returns:
        Dictionnaire de toutes les métriques
    """
    os.makedirs(RESULTS_DIR, exist_ok=True)

    df_eval = df_val.copy()
    df_eval["y_pred"] = y_pred_val

    all_results = {}

    # 1. Portefeuilles déciles
    logger.info("Construction des portefeuilles déciles...")
    decile_df = build_decile_portfolios(df_eval, n_deciles=10)
    decile_df.to_csv(os.path.join(RESULTS_DIR, f"{split_name}_decile_returns.csv"), index=False)

    # Métriques par décile
    decile_metrics = {}
    for decile in range(1, 11):
        dec_data = decile_df[decile_df["decile"] == decile]
        if not dec_data.empty:
            returns = dec_data["return_mean"]
            decile_metrics[f"decile_{decile}"] = {
                "ann_return": round(annualized_return(returns), 4),
                "sharpe": round(sharpe_ratio(returns), 4) if not np.isnan(sharpe_ratio(returns)) else None,
                "mean_return": round(returns.mean(), 4),
            }
    all_results["decile_metrics"] = decile_metrics

    # 2. Portefeuille long-short (top/bottom 10%)
    logger.info("Construction du portefeuille long-short...")
    ls_portfolio, turnover_df = build_long_short_portfolio(df_eval, top_pct=0.1, bottom_pct=0.1)
    ls_metrics = compute_portfolio_metrics(ls_portfolio, "ls_return", "Long-Short (10%)")
    if not turnover_df.empty:
        ls_metrics["mean_turnover"] = round(turnover_df["turnover"].mean(), 4)
    all_results["long_short_metrics"] = ls_metrics
    ls_portfolio.to_csv(os.path.join(RESULTS_DIR, f"{split_name}_ls_portfolio.csv"), index=False)

    # 3. Portefeuille sector-neutral (si colonne sector disponible)
    if "sector" in df_eval.columns:
        logger.info("Construction du portefeuille sector-neutral...")
        sn_portfolio, sn_turnover = build_long_short_portfolio(
            df_eval, top_pct=0.1, bottom_pct=0.1, sector_neutral=True
        )
        sn_metrics = compute_portfolio_metrics(sn_portfolio, "ls_return", "Sector-Neutral L/S")
        if not sn_turnover.empty:
            sn_metrics["mean_turnover"] = round(sn_turnover["turnover"].mean(), 4)
        all_results["sector_neutral_metrics"] = sn_metrics

    # 4. Métriques long et short séparément
    long_metrics = compute_portfolio_metrics(ls_portfolio, "long_return", "Long only (top 10%)")
    short_metrics = compute_portfolio_metrics(ls_portfolio, "short_return", "Short only (bottom 10%)")
    all_results["long_metrics"] = long_metrics
    all_results["short_metrics"] = short_metrics

    # 5. Visualisations
    logger.info("Génération des visualisations...")

    plot_decile_returns(
        decile_df,
        save_path=os.path.join(RESULTS_DIR, f"{split_name}_decile_returns.png")
    )

    if not ls_portfolio.empty:
        plot_cumulative_returns(
            ls_portfolio,
            save_path=os.path.join(RESULTS_DIR, f"{split_name}_cumulative_returns.png")
        )

    if len(monthly_ic) > 0:
        plot_monthly_ic(
            monthly_ic,
            save_path=os.path.join(RESULTS_DIR, f"{split_name}_monthly_ic.png")
        )

    if not feature_importance.empty:
        plot_feature_importance(
            feature_importance,
            save_path=os.path.join(RESULTS_DIR, "feature_importance.png")
        )

    # 6. Sauvegarder les résultats
    import json
    with open(os.path.join(RESULTS_DIR, f"{split_name}_backtest_results.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    logger.info(f"Backtest terminé. Résultats sauvegardés dans {RESULTS_DIR}")
    return all_results


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    print("Module backtest chargé avec succès")
