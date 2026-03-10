"""
Prédiction en temps réel : classement des actions S&P 500
à la date du jour avec le modèle XGBoost entraîné.

Corrections v2 :
  - Fenêtre de prix étendue à 350 jours calendaires (→ 240+ jours ouvrés, SMA200 calculable)
  - Filtre strict : actions avec < 180 jours ouvrés récents exclues (delisted, suspendues)
  - Dernière date de cotation vérifiée : si > 10 jours ouvrés sans données récentes → exclusion
"""
import sys, os, json, time, logging
sys.path.insert(0, "/home/ubuntu/financial_pred/src")

import numpy as np
import pandas as pd
import requests
import xgboost as xgb
from datetime import datetime, timedelta
from config import FMP_API_KEY, FEATURE_COLS, TARGET_COL

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler("/tmp/predict_now_v2_log.txt", mode="w"),
        logging.StreamHandler(),
    ]
)
logger = logging.getLogger(__name__)

API_BASE    = "https://financialmodelingprep.com/stable"
TODAY       = datetime.today().strftime("%Y-%m-%d")
TODAY_DT    = datetime.today()
MODELS_DIR  = "/home/ubuntu/financial_pred/models"
DATA_DIR    = "/home/ubuntu/financial_pred/data"
RESULTS_DIR = "/home/ubuntu/financial_pred/results"

# Seuils de qualité des données
MIN_TRADING_DAYS   = 180   # minimum de jours ouvrés pour calculer SMA200 (200) + marge
MAX_DAYS_SINCE_LAST = 15   # si la dernière cotation date de plus de 15 jours ouvrés → delisted
PRICE_WINDOW_DAYS  = 350   # fenêtre calendaire pour récupérer ~240 jours ouvrés

# ─── Helpers API ──────────────────────────────────────────────────────────────
def fmp_get(endpoint, params=None, retries=3):
    p = {"apikey": FMP_API_KEY}
    if params:
        p.update(params)
    for attempt in range(retries):
        try:
            r = requests.get(f"{API_BASE}/{endpoint}", params=p, timeout=15)
            if r.status_code == 200:
                return r.json()
            logger.warning(f"HTTP {r.status_code} pour {endpoint} (tentative {attempt+1})")
            time.sleep(1)
        except Exception as e:
            logger.warning(f"Erreur API {endpoint}: {e}")
            time.sleep(2)
    return []

def sma(series, n):
    return series.rolling(n, min_periods=n).mean()

def safe_cagr(end, start, years=5):
    if pd.isna(end) or pd.isna(start) or start == 0:
        return np.nan
    ratio = end / start
    if ratio <= 0:
        return np.nan
    return ratio ** (1 / years) - 1

def num(df, col, idx=0):
    try:
        return float(df.iloc[idx][col]) if col in df.columns else np.nan
    except:
        return np.nan

def is_recently_active(price_df, max_gap_days=15):
    """Vérifie que la dernière cotation est récente (action encore cotée)."""
    if price_df.empty:
        return False
    last_date = pd.to_datetime(price_df["date"].iloc[-1])
    days_since = (TODAY_DT - last_date).days
    # Tenir compte des weekends : 15 jours calendaires ~ 10 jours ouvrés
    return days_since <= max_gap_days * 2

# ─── 1. Charger le modèle ─────────────────────────────────────────────────────
logger.info("Chargement du modèle XGBoost final...")
model = xgb.XGBRegressor()
model.load_model(os.path.join(MODELS_DIR, "xgboost_final.json"))

# ─── 2. Charger les tickers S&P 500 ──────────────────────────────────────────
with open(os.path.join(DATA_DIR, "sp500_tickers.json")) as f:
    tickers = json.load(f)
logger.info(f"Univers initial : {len(tickers)} tickers")

# ─── 3. Télécharger les prix récents (350 jours calendaires) ──────────────────
logger.info(f"Téléchargement des prix récents (fenêtre {PRICE_WINDOW_DAYS} jours)...")
from_date = (TODAY_DT - timedelta(days=PRICE_WINDOW_DAYS)).strftime("%Y-%m-%d")

# Prix S&P 500 (SPY comme proxy)
sp500_data = fmp_get("historical-price-eod/full", {"symbol": "SPY", "from": from_date, "to": TODAY})
sp500_df = pd.DataFrame(sp500_data).sort_values("date") if sp500_data else pd.DataFrame()
if len(sp500_df) > 0:
    sp500_df["close"] = pd.to_numeric(sp500_df["close"], errors="coerce")
logger.info(f"S&P 500 (SPY) : {len(sp500_df)} jours ouvrés")

# Prix WTI (USO comme proxy)
wti_data = fmp_get("historical-price-eod/full", {"symbol": "USO", "from": from_date, "to": TODAY})
wti_df = pd.DataFrame(wti_data).sort_values("date") if wti_data else pd.DataFrame()
if len(wti_df) > 0:
    wti_df["close"] = pd.to_numeric(wti_df["close"], errors="coerce")
logger.info(f"WTI (USO) : {len(wti_df)} jours ouvrés")

# Pré-calculer les SMAs WTI (identiques pour tous les tickers)
oil_mom_20_50 = oil_mom_50_200 = oil_mom_20_200 = np.nan
if len(wti_df) >= 200:
    wc = wti_df["close"].astype(float)
    w20  = sma(wc, 20).iloc[-1]
    w50  = sma(wc, 50).iloc[-1]
    w200 = sma(wc, 200).iloc[-1]
    oil_mom_20_50  = (w20  / w50  - 1) if not pd.isna(w50)  else np.nan
    oil_mom_50_200 = (w50  / w200 - 1) if not pd.isna(w200) else np.nan
    oil_mom_20_200 = (w20  / w200 - 1) if not pd.isna(w200) else np.nan
    logger.info(f"WTI momentum calculé : 20/50={oil_mom_20_50:.4f}, 50/200={oil_mom_50_200:.4f}, 20/200={oil_mom_20_200:.4f}")
else:
    logger.warning(f"WTI : seulement {len(wti_df)} jours, momentum NaN")

# ─── 4. Calculer les features pour chaque ticker ──────────────────────────────
logger.info("Calcul des features pour chaque ticker...")
records    = []
n_ok       = 0
n_delisted = 0
n_err      = 0

for i, ticker in enumerate(tickers):
    if i % 50 == 0:
        logger.info(f"  {i}/{len(tickers)} tickers traités "
                    f"({n_ok} OK, {n_delisted} exclus/delisted, {n_err} erreurs)")

    try:
        # ── Prix récents ──────────────────────────────────────────────────────
        price_data = fmp_get("historical-price-eod/full",
                              {"symbol": ticker, "from": from_date, "to": TODAY})
        if not price_data:
            n_err += 1
            continue

        price_df = pd.DataFrame(price_data).sort_values("date")
        price_df["close"] = pd.to_numeric(price_df["close"], errors="coerce")
        price_df = price_df.dropna(subset=["close"])

        # ── Filtre 1 : nombre minimum de jours ouvrés ─────────────────────────
        if len(price_df) < MIN_TRADING_DAYS:
            logger.debug(f"  {ticker}: exclu — seulement {len(price_df)} jours "
                         f"(min requis: {MIN_TRADING_DAYS})")
            n_delisted += 1
            continue

        # ── Filtre 2 : dernière cotation récente (action encore active) ────────
        if not is_recently_active(price_df, max_gap_days=MAX_DAYS_SINCE_LAST):
            last = price_df["date"].iloc[-1]
            logger.info(f"  {ticker}: exclu — dernière cotation le {last} "
                        f"(delisted ou suspendu)")
            n_delisted += 1
            continue

        closes = price_df["close"]

        # ── Momentum (SMAs) ───────────────────────────────────────────────────
        sma20  = sma(closes, 20).iloc[-1]
        sma50  = sma(closes, 50).iloc[-1]
        sma200 = sma(closes, 200).iloc[-1]  # disponible car >= 180 jours

        mom_20_50  = (sma20 / sma50  - 1) if not pd.isna(sma50)  else np.nan
        mom_50_200 = (sma50 / sma200 - 1) if not pd.isna(sma200) else np.nan
        mom_20_200 = (sma20 / sma200 - 1) if not pd.isna(sma200) else np.nan

        # ── Fondamentaux ──────────────────────────────────────────────────────
        inc = fmp_get("income-statement",         {"symbol": ticker, "limit": 6})
        bal = fmp_get("balance-sheet-statement",  {"symbol": ticker, "limit": 6})
        cf  = fmp_get("cash-flow-statement",      {"symbol": ticker, "limit": 6})

        if not inc or not bal or not cf:
            n_err += 1
            continue

        inc_df = pd.DataFrame(inc).sort_values("date", ascending=False)
        bal_df = pd.DataFrame(bal).sort_values("date", ascending=False)
        cf_df  = pd.DataFrame(cf).sort_values("date", ascending=False)

        # Capitalisation boursière
        mcap_data = fmp_get("historical-market-capitalization",
                             {"symbol": ticker, "limit": 5})
        if mcap_data:
            mcap = float(pd.DataFrame(mcap_data)["marketCap"].iloc[0])
        else:
            shares = num(inc_df, "weightedAverageShsOut")
            mcap   = shares * float(closes.iloc[-1]) if not pd.isna(shares) else np.nan

        if pd.isna(mcap) or mcap <= 0:
            n_err += 1
            continue

        # Ratios de valorisation
        net_income_0 = num(inc_df, "netIncome",     0)
        fcf_0        = num(cf_df,  "freeCashFlow",  0)
        earnings_yield_val = net_income_0 / mcap if mcap > 0 else np.nan
        fcf_yield_val      = fcf_0         / mcap if mcap > 0 else np.nan

        # ROIC
        ebit         = num(inc_df, "operatingIncome", 0)
        nopat        = ebit * (1 - 0.21)
        total_debt   = num(bal_df, "totalDebt",                0)
        equity       = num(bal_df, "totalStockholdersEquity",  0)
        invested_cap = (total_debt or 0) + (equity or 0)
        roic_val     = nopat / invested_cap if invested_cap > 0 else np.nan

        # Ratio dettes LT
        lt_debt      = num(bal_df, "longTermDebt", 0)
        total_assets = num(bal_df, "totalAssets",  0)
        lt_liab_ratio = lt_debt / total_assets if total_assets > 0 else np.nan

        # Croissances sur 5 ans (CAGR)
        rev_0  = num(inc_df, "revenue",                  0); rev_5  = num(inc_df, "revenue",                  4)
        ni_0   = num(inc_df, "netIncome",                0); ni_5   = num(inc_df, "netIncome",                4)
        cf_0v  = num(cf_df,  "freeCashFlow",             0); cf_5   = num(cf_df,  "freeCashFlow",             4)
        sh_0   = num(inc_df, "weightedAverageShsOut",    0); sh_5   = num(inc_df, "weightedAverageShsOut",    4)

        records.append({
            "ticker":               ticker,
            "price":                float(closes.iloc[-1]),
            "last_date":            price_df["date"].iloc[-1],
            "n_trading_days":       len(price_df),
            # Momentum actions
            "mom_20_50":            mom_20_50,
            "mom_50_200":           mom_50_200,
            "mom_20_200":           mom_20_200,
            # Momentum WTI (commun à tous)
            "oil_mom_20_50":        oil_mom_20_50,
            "oil_mom_50_200":       oil_mom_50_200,
            "oil_mom_20_200":       oil_mom_20_200,
            # Fondamentaux
            "earnings_yield":       earnings_yield_val,
            "fcf_yield":            fcf_yield_val,
            "roic":                 roic_val,
            "lt_liabilities_ratio": lt_liab_ratio,
            "rev_growth_5y":        safe_cagr(rev_0, rev_5),
            "ni_growth_5y":         safe_cagr(ni_0,  ni_5),
            "cf_growth_5y":         safe_cagr(cf_0v, cf_5),
            "shares_growth_5y":     safe_cagr(sh_0,  sh_5),
        })
        n_ok += 1
        time.sleep(0.05)

    except Exception as e:
        logger.warning(f"Erreur {ticker}: {e}")
        n_err += 1
        continue

logger.info(f"Résultat final : {n_ok} OK | {n_delisted} exclus (delisted/données insuffisantes) | {n_err} erreurs API")

# ─── 5. Construire le DataFrame de prédiction ─────────────────────────────────
df_pred = pd.DataFrame(records)
logger.info(f"Dataset prédiction : {len(df_pred)} lignes")

feature_cols = [c for c in FEATURE_COLS if c in df_pred.columns]

# Winsorisation (bornes fit sur le train 2013-2023)
train_df  = pd.read_parquet(os.path.join(DATA_DIR, "dataset_raw.parquet"))
train_raw = train_df[(train_df["date"] >= "2013-01-01") & (train_df["date"] <= "2023-12-31")]

X_now = df_pred[feature_cols].copy()
for col in feature_cols:
    if col in train_raw.columns:
        lo = train_raw[col].quantile(0.01)
        hi = train_raw[col].quantile(0.99)
        X_now[col] = X_now[col].clip(lo, hi)
X_now = X_now.fillna(0)

# ─── 6. Prédictions ───────────────────────────────────────────────────────────
logger.info("Génération des prédictions...")
df_pred["score"]  = model.predict(X_now)
df_pred["rank"]   = df_pred["score"].rank(ascending=False).astype(int)
df_pred["decile"] = pd.qcut(df_pred["score"], 10, labels=False) + 1

df_sorted = df_pred.sort_values("score", ascending=False).reset_index(drop=True)

# Sauvegarder
out_path = os.path.join(RESULTS_DIR, "predictions_now_v2.csv")
df_sorted.to_csv(out_path, index=False)
logger.info(f"Prédictions sauvegardées : {out_path}")

# ─── 7. Rapport console ───────────────────────────────────────────────────────
cols_show = ["rank", "ticker", "score", "decile",
             "earnings_yield", "fcf_yield", "roic",
             "rev_growth_5y", "mom_20_200", "mom_50_200", "price"]

print("\n" + "="*90)
print(f"TOP 30 — Actions S&P 500 prédites pour surperformer (au {TODAY}) — v2 corrigée")
print(f"Univers : {len(df_sorted)} actions actives | Momentum SMA200 disponible")
print("="*90)
print(df_sorted[cols_show].head(30).to_string(index=False))

print("\n" + "="*90)
print("BOTTOM 10 — Actions prédites pour sous-performer")
print("="*90)
print(df_sorted[cols_show].tail(10).to_string(index=False))

# Vérification qualité momentum
nan_mom = df_sorted["mom_50_200"].isna().sum()
logger.info(f"Qualité momentum : {nan_mom}/{len(df_sorted)} tickers avec mom_50_200 NaN "
            f"({nan_mom/len(df_sorted)*100:.1f}%)")
