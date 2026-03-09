"""
Module de feature engineering point-in-time pour le pipeline de prédiction S&P 500.

Construit un dataset mensuel (date, stock) avec les features suivantes :
- Valuation : earnings_yield, fcf_yield
- Qualité   : roic, lt_liabilities_ratio
- Croissance: rev_growth_5y, ni_growth_5y, cf_growth_5y
- Dilution  : shares_growth_5y
- Momentum  : mom_20_50, mom_50_200, mom_20_200
- Macro     : oil_mom_20_50, oil_mom_50_200, oil_mom_20_200

Règle point-in-time :
  Les fondamentaux sont disponibles à : acceptedDate + 30 jours
  Fallback : date_fin_trimestre + 45 jours (trimestriel) / + 90 jours (annuel)
"""

import os
import logging
import numpy as np
import pandas as pd
from typing import Optional, Dict, List, Tuple
from scipy import stats

from config import (
    DATA_DIR, FEATURE_COLS, TARGET_COL,
    SP500_SYMBOL, WTI_SYMBOL,
    TRAIN_START, VAL_END, FORWARD_DAYS, REBAL_FREQ
)
from data_ingestion import (
    get_price_history, get_income_statements, get_balance_sheets,
    get_cash_flow_statements, get_market_cap_history
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Utilitaires ─────────────────────────────────────────────────────────────

def winsorize(series: pd.Series, limits: Tuple[float, float] = (0.01, 0.01)) -> pd.Series:
    """Winsorise une série aux percentiles donnés."""
    lo = series.quantile(limits[0])
    hi = series.quantile(1 - limits[1])
    return series.clip(lo, hi)


def cross_sectional_zscore(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    """
    Calcule les z-scores cross-sectionnels par date.
    Winsorise d'abord, puis normalise.
    """
    result = df.copy()
    for col in cols:
        if col not in df.columns:
            continue
        def _zscore_group(group):
            s = winsorize(group[col].dropna())
            if s.std() == 0 or len(s) < 5:
                return group[col]
            z = (group[col] - s.mean()) / s.std()
            return z
        result[col] = df.groupby("date", group_keys=False).apply(_zscore_group).reset_index(level=0, drop=True)
    return result


# ─── Fondamentaux TTM ─────────────────────────────────────────────────────────

def compute_ttm(df_q: pd.DataFrame, col: str) -> pd.Series:
    """
    Calcule la somme TTM (Trailing Twelve Months) sur les 4 derniers trimestres.
    """
    return df_q[col].rolling(4, min_periods=4).sum()


def get_available_fundamentals(
    symbol: str,
    rebal_date: pd.Timestamp
) -> Optional[Dict]:
    """
    Retourne les fondamentaux disponibles à la date de rebalancement.
    Applique la règle point-in-time : acceptedDate + 30 jours.
    """
    income = get_income_statements(symbol, period="quarter")
    balance = get_balance_sheets(symbol, period="quarter")
    cashflow = get_cash_flow_statements(symbol, period="quarter")

    if income is None or balance is None or cashflow is None:
        return None
    if income.empty or balance.empty or cashflow.empty:
        return None

    # Règle point-in-time : données disponibles = acceptedDate + 30 jours
    def _pit_filter(df: pd.DataFrame) -> pd.DataFrame:
        if "acceptedDate" in df.columns and df["acceptedDate"].notna().any():
            df = df.copy()
            df["available_date"] = df["acceptedDate"] + pd.Timedelta(days=30)
        else:
            # Fallback : date + 45 jours pour trimestriel
            df = df.copy()
            df["available_date"] = df["date"] + pd.Timedelta(days=45)
        return df[df["available_date"] <= rebal_date]

    income_avail = _pit_filter(income)
    balance_avail = _pit_filter(balance)
    cashflow_avail = _pit_filter(cashflow)

    if income_avail.empty or balance_avail.empty or cashflow_avail.empty:
        return None

    # Dernière observation disponible
    inc = income_avail.iloc[-1]
    bal = balance_avail.iloc[-1]
    cf = cashflow_avail.iloc[-1]

    # TTM : 4 derniers trimestres disponibles
    def _ttm(df_avail: pd.DataFrame, col: str) -> Optional[float]:
        if col not in df_avail.columns:
            return None
        vals = df_avail[col].dropna().tail(4)
        if len(vals) < 4:
            return None
        return vals.sum()

    # TTM il y a 5 ans (20 trimestres)
    def _ttm_5y(df_avail: pd.DataFrame, col: str) -> Optional[float]:
        if col not in df_avail.columns:
            return None
        # Chercher les données d'il y a ~5 ans (20 trimestres)
        n = len(df_avail)
        if n < 24:  # Besoin d'au moins 24 trimestres (20 + 4 pour TTM)
            return None
        # Prendre les 4 trimestres autour de t-20
        idx_end = max(0, n - 20)
        idx_start = max(0, idx_end - 4)
        vals = df_avail[col].dropna().iloc[idx_start:idx_end + 4]
        if len(vals) < 4:
            return None
        return vals.tail(4).sum()

    result = {
        # TTM actuels
        "revenue_ttm": _ttm(income_avail, "revenue"),
        "net_income_ttm": _ttm(income_avail, "netIncome"),
        "operating_income_ttm": _ttm(income_avail, "operatingIncome"),
        "ocf_ttm": _ttm(cashflow_avail, "operatingCashFlow"),
        "fcf_ttm": _ttm(cashflow_avail, "freeCashFlow"),
        # TTM il y a 5 ans
        "revenue_5y": _ttm_5y(income_avail, "revenue"),
        "net_income_5y": _ttm_5y(income_avail, "netIncome"),
        "ocf_5y": _ttm_5y(cashflow_avail, "operatingCashFlow"),
        # Bilan (dernière observation)
        "total_assets": bal.get("totalAssets"),
        "total_non_current_liabilities": bal.get("totalNonCurrentLiabilities"),
        "long_term_debt": bal.get("longTermDebt"),
        "total_equity": bal.get("totalEquity"),
        "total_debt": bal.get("totalDebt"),
        # Shares outstanding (weighted average)
        "shares_current": inc.get("weightedAverageShsOut"),
    }

    # Shares il y a 5 ans
    if "weightedAverageShsOut" in income_avail.columns:
        n = len(income_avail)
        if n >= 20:
            result["shares_5y"] = income_avail["weightedAverageShsOut"].iloc[max(0, n - 20)]
        else:
            result["shares_5y"] = None
    else:
        result["shares_5y"] = None

    return result


# ─── Features de momentum ─────────────────────────────────────────────────────

def compute_momentum_features(
    prices: pd.DataFrame,
    rebal_date: pd.Timestamp
) -> Dict[str, Optional[float]]:
    """
    Calcule les features de momentum SMA à la date de rebalancement.
    """
    # Données disponibles jusqu'à la date de rebalancement
    hist = prices[prices["date"] <= rebal_date].copy()
    if len(hist) < 200:
        return {k: None for k in ["mom_20_50", "mom_50_200", "mom_20_200"]}

    close = hist["close"].values

    sma20 = close[-20:].mean() if len(close) >= 20 else None
    sma50 = close[-50:].mean() if len(close) >= 50 else None
    sma200 = close[-200:].mean() if len(close) >= 200 else None

    def safe_log_ratio(a, b):
        if a is None or b is None or b <= 0 or a <= 0:
            return None
        return np.log(a / b)

    return {
        "mom_20_50": safe_log_ratio(sma20, sma50),
        "mom_50_200": safe_log_ratio(sma50, sma200),
        "mom_20_200": safe_log_ratio(sma20, sma200),
    }


def compute_oil_features(
    oil_prices: pd.DataFrame,
    rebal_date: pd.Timestamp
) -> Dict[str, Optional[float]]:
    """
    Calcule les features macro WTI à la date de rebalancement.
    """
    hist = oil_prices[oil_prices["date"] <= rebal_date].copy()
    if len(hist) < 200:
        return {k: None for k in ["oil_mom_20_50", "oil_mom_50_200", "oil_mom_20_200"]}

    close = hist["close"].values

    sma20 = close[-20:].mean() if len(close) >= 20 else None
    sma50 = close[-50:].mean() if len(close) >= 50 else None
    sma200 = close[-200:].mean() if len(close) >= 200 else None

    def safe_log_ratio(a, b):
        if a is None or b is None or b <= 0 or a <= 0:
            return None
        return np.log(a / b)

    return {
        "oil_mom_20_50": safe_log_ratio(sma20, sma50),
        "oil_mom_50_200": safe_log_ratio(sma50, sma200),
        "oil_mom_20_200": safe_log_ratio(sma20, sma200),
    }


# ─── Features fondamentales ───────────────────────────────────────────────────

def compute_fundamental_features(
    fund: Dict,
    market_cap: Optional[float]
) -> Dict[str, Optional[float]]:
    """
    Calcule les features fondamentales à partir des données point-in-time.
    """
    features = {}

    def safe_div(a, b):
        if a is None or b is None or b == 0:
            return None
        return a / b

    def safe_log_growth(current, past, years=5):
        if current is None or past is None:
            return None
        if current <= 0 or past <= 0:
            return None
        return (1 / years) * np.log(current / past)

    # ── Valuation ──
    features["earnings_yield"] = safe_div(fund.get("net_income_ttm"), market_cap)
    features["fcf_yield"] = safe_div(fund.get("fcf_ttm"), market_cap)

    # ── Qualité ──
    # ROIC = operating_income / invested_capital
    # invested_capital = total_equity + total_debt
    invested_capital = None
    if fund.get("total_equity") is not None and fund.get("total_debt") is not None:
        invested_capital = fund["total_equity"] + fund["total_debt"]
    features["roic"] = safe_div(fund.get("operating_income_ttm"), invested_capital)

    # Long-term liabilities ratio
    lt_liab = fund.get("total_non_current_liabilities") or fund.get("long_term_debt")
    features["lt_liabilities_ratio"] = safe_div(lt_liab, fund.get("total_assets"))

    # ── Croissance 5 ans ──
    features["rev_growth_5y"] = safe_log_growth(
        fund.get("revenue_ttm"), fund.get("revenue_5y")
    )
    features["ni_growth_5y"] = safe_log_growth(
        fund.get("net_income_ttm"), fund.get("net_income_5y")
    )
    features["cf_growth_5y"] = safe_log_growth(
        fund.get("ocf_ttm"), fund.get("ocf_5y")
    )

    # ── Dilution ──
    features["shares_growth_5y"] = safe_log_growth(
        fund.get("shares_current"), fund.get("shares_5y")
    )

    return features


# ─── Target variable ──────────────────────────────────────────────────────────

def compute_target(
    prices: pd.DataFrame,
    sp500_prices: pd.DataFrame,
    rebal_date: pd.Timestamp,
    forward_days: int = FORWARD_DAYS
) -> Optional[float]:
    """
    Calcule le rendement excédentaire log à 1 an.
    target = log(P_{t+252}/P_t) - log(M_{t+252}/M_t)
    """
    # Prix du stock à t et t+252
    stock_t = prices[prices["date"] <= rebal_date]
    if stock_t.empty:
        return None
    p_t = stock_t.iloc[-1]["close"]
    t_date = stock_t.iloc[-1]["date"]

    # Chercher le prix ~252 jours après
    future_prices = prices[prices["date"] > t_date]
    if len(future_prices) < forward_days - 20:  # tolérance de 20 jours
        return None
    # Prendre le prix le plus proche de t+252
    target_idx = min(forward_days - 1, len(future_prices) - 1)
    p_t252 = future_prices.iloc[target_idx]["close"]

    # Prix S&P 500 à t et t+252
    sp_t = sp500_prices[sp500_prices["date"] <= rebal_date]
    if sp_t.empty:
        return None
    m_t = sp_t.iloc[-1]["close"]

    future_sp = sp500_prices[sp500_prices["date"] > sp_t.iloc[-1]["date"]]
    if len(future_sp) < forward_days - 20:
        return None
    m_t252 = future_sp.iloc[target_idx]["close"]

    if p_t <= 0 or p_t252 <= 0 or m_t <= 0 or m_t252 <= 0:
        return None

    stock_log_ret = np.log(p_t252 / p_t)
    market_log_ret = np.log(m_t252 / m_t)
    return stock_log_ret - market_log_ret


# ─── Construction du dataset ──────────────────────────────────────────────────

def build_dataset(
    tickers: List[str],
    start: str = TRAIN_START,
    end: str = VAL_END,
    use_cache: bool = True
) -> pd.DataFrame:
    """
    Construit le dataset point-in-time mensuel complet.

    Pour chaque (ticker, date_rebalancement) :
    - Calcule toutes les features
    - Calcule la target (rendement excédentaire à 1 an)

    Returns:
        DataFrame avec colonnes : date, symbol, features..., target
    """
    cache_path = os.path.join(DATA_DIR, "dataset_raw.parquet")
    if use_cache and os.path.exists(cache_path):
        logger.info("Dataset chargé depuis le cache")
        return pd.read_parquet(cache_path)

    # Dates de rebalancement (fin de mois)
    rebal_dates = pd.date_range(start=start, end=end, freq=REBAL_FREQ)
    logger.info(f"Dates de rebalancement : {len(rebal_dates)} mois ({rebal_dates[0].date()} → {rebal_dates[-1].date()})")

    # Charger les données de marché globales
    logger.info("Chargement des prix S&P 500...")
    sp500_prices = get_price_history(SP500_SYMBOL)
    logger.info("Chargement des prix WTI...")
    oil_prices = get_price_history(WTI_SYMBOL)

    if sp500_prices is None:
        raise ValueError("Impossible de récupérer les prix S&P 500")

    rows = []
    total = len(tickers) * len(rebal_dates)
    processed = 0

    for ticker in tickers:
        # Charger les données du ticker
        prices = get_price_history(ticker)
        if prices is None or prices.empty:
            logger.debug(f"Pas de prix pour {ticker}")
            continue

        mcap_hist = get_market_cap_history(ticker)

        for rebal_date in rebal_dates:
            processed += 1
            if processed % 5000 == 0:
                logger.info(f"Progression : {processed}/{total} ({100*processed/total:.1f}%)")

            row = {"date": rebal_date, "symbol": ticker}

            # ── Market cap à la date de rebalancement ──
            market_cap = None
            if mcap_hist is not None and not mcap_hist.empty:
                mc_avail = mcap_hist[mcap_hist["date"] <= rebal_date]
                if not mc_avail.empty:
                    market_cap = mc_avail.iloc[-1]["marketCap"]

            # ── Features fondamentales ──
            fund = get_available_fundamentals(ticker, rebal_date)
            if fund is not None:
                fund_features = compute_fundamental_features(fund, market_cap)
                row.update(fund_features)
            else:
                for col in ["earnings_yield", "fcf_yield", "roic", "lt_liabilities_ratio",
                            "rev_growth_5y", "ni_growth_5y", "cf_growth_5y", "shares_growth_5y"]:
                    row[col] = None

            # ── Features momentum ──
            mom_features = compute_momentum_features(prices, rebal_date)
            row.update(mom_features)

            # ── Features macro (WTI) ──
            if oil_prices is not None:
                oil_features = compute_oil_features(oil_prices, rebal_date)
                row.update(oil_features)
            else:
                for col in ["oil_mom_20_50", "oil_mom_50_200", "oil_mom_20_200"]:
                    row[col] = None

            # ── Target ──
            target = compute_target(prices, sp500_prices, rebal_date)
            row[TARGET_COL] = target

            rows.append(row)

    df = pd.DataFrame(rows)
    logger.info(f"Dataset brut : {len(df)} observations, {df[TARGET_COL].notna().sum()} avec target")

    # Sauvegarder
    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_parquet(cache_path, index=False)
    logger.info(f"Dataset sauvegardé : {cache_path}")

    return df


def normalize_features(
    df: pd.DataFrame,
    winsor_limits: Optional[Tuple[float, float]] = (0.01, 0.99),
    fit_stats: Optional[Dict] = None
) -> Tuple[pd.DataFrame, Dict]:
    """
    Normalise les features par winsorisation uniquement.
    La winsorisation est fitée sur les données fournies (ou sur fit_stats si donné).
    
    Note : Le z-score cross-sectionnel introduit un biais de distribution entre
    train et validation. XGBoost étant basé sur des arbres, il n'a pas besoin
    de normalisation de l'échelle. La winsorisation suffit pour éliminer les outliers.
    """
    feature_cols = [c for c in FEATURE_COLS if c in df.columns]
    logger.info(f"Winsorisation de {len(feature_cols)} features...")

    result = df.copy()
    stats_out = {}

    for col in feature_cols:
        if col not in df.columns:
            continue
        if fit_stats is not None and col in fit_stats:
            lo, hi = fit_stats[col]["lo"], fit_stats[col]["hi"]
        else:
            valid = df[col].dropna()
            lo = valid.quantile(winsor_limits[0])
            hi = valid.quantile(winsor_limits[1])
        result[col] = result[col].clip(lo, hi)
        stats_out[col] = {"lo": lo, "hi": hi}

    return result, stats_out


def prepare_ml_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Prépare le dataset pour l'entraînement ML.
    Retourne (df_train, df_val) après normalisation.
    
    La winsorisation est fitée sur le train et appliquée sur val
    pour éviter tout data leakage.
    """
    from config import TRAIN_START, TRAIN_END, VAL_START, VAL_END

    # Filtrer les observations avec target disponible
    df_clean = df[df[TARGET_COL].notna()].copy()
    logger.info(f"Observations avec target : {len(df_clean)}")

    # Split train/val AVANT normalisation
    df_train_raw = df_clean[
        (df_clean["date"] >= TRAIN_START) & (df_clean["date"] <= TRAIN_END)
    ].copy()
    df_val_raw = df_clean[
        (df_clean["date"] >= VAL_START) & (df_clean["date"] <= VAL_END)
    ].copy()

    # Fit la winsorisation sur le train uniquement
    df_train, winsor_stats = normalize_features(df_train_raw)
    # Appliquer les mêmes bornes sur la validation
    df_val, _ = normalize_features(df_val_raw, fit_stats=winsor_stats)

    logger.info(f"Train : {len(df_train)} obs | Val : {len(df_val)} obs")
    return df_train, df_val


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from data_ingestion import get_sp500_tickers

    tickers = get_sp500_tickers()
    # Test avec 20 tickers
    df = build_dataset(tickers[:20], use_cache=False)
    print(df.head())
    print(df.describe())
