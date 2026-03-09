"""
Module d'ingestion de données via l'API Financial Modeling Prep (FMP).

Fonctions principales :
- get_sp500_tickers()          : liste des constituants actuels du S&P 500
- get_price_history()          : prix EOD pour un symbole
- get_income_statements()      : états de résultats (trimestriels)
- get_balance_sheets()         : bilans (trimestriels)
- get_cash_flow_statements()   : flux de trésorerie (trimestriels)
- get_market_cap_history()     : capitalisation boursière historique
- get_shares_outstanding()     : actions en circulation (via shares-float)
- download_all_data()          : pipeline complet de téléchargement
"""

import os
import time
import json
import logging
import requests
import pandas as pd
from datetime import datetime
from typing import Optional, List, Dict, Any

from config import (
    FMP_API_KEY, FMP_BASE_URL, API_CALLS_PER_MINUTE,
    DATA_DIR, SP500_SYMBOL, WTI_SYMBOL,
    TRAIN_START, VAL_END
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ─── Rate limiter simple ──────────────────────────────────────────────────────
_call_times: List[float] = []

def _rate_limited_get(url: str, params: Dict[str, Any], timeout: int = 20) -> Optional[Any]:
    """Effectue un GET avec rate limiting (max 300 appels/min)."""
    global _call_times
    now = time.time()
    # Supprimer les appels de plus de 60 secondes
    _call_times = [t for t in _call_times if now - t < 60]
    if len(_call_times) >= API_CALLS_PER_MINUTE:
        sleep_time = 60 - (now - _call_times[0]) + 0.1
        if sleep_time > 0:
            logger.debug(f"Rate limit atteint, pause de {sleep_time:.1f}s")
            time.sleep(sleep_time)
    params["apikey"] = FMP_API_KEY
    try:
        r = requests.get(url, params=params, timeout=timeout)
        _call_times.append(time.time())
        if r.status_code == 200:
            return r.json()
        elif r.status_code == 402:
            logger.warning(f"Endpoint restreint : {url}")
            return None
        else:
            logger.warning(f"HTTP {r.status_code} pour {url}: {r.text[:200]}")
            return None
    except Exception as e:
        logger.error(f"Erreur requête {url}: {e}")
        return None


# ─── Univers S&P 500 ──────────────────────────────────────────────────────────

def get_sp500_tickers() -> List[str]:
    """
    Récupère les constituants actuels du S&P 500.
    Note : utilise les constituants actuels (fallback) → survivorship bias documenté.
    """
    cache_path = os.path.join(DATA_DIR, "sp500_tickers.json")
    if os.path.exists(cache_path):
        with open(cache_path) as f:
            tickers = json.load(f)
        logger.info(f"Tickers S&P 500 chargés depuis cache : {len(tickers)} symboles")
        return tickers

    # Essai endpoint stable
    data = _rate_limited_get(f"{FMP_BASE_URL}/sp500-constituent", {})
    if data and isinstance(data, list) and len(data) > 0:
        tickers = [item["symbol"] for item in data if "symbol" in item]
    else:
        # Fallback : liste statique des 503 constituants actuels du S&P 500
        logger.warning("Endpoint sp500-constituent restreint — utilisation de la liste statique")
        tickers = _get_static_sp500_tickers()

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(cache_path, "w") as f:
        json.dump(tickers, f)
    logger.info(f"Tickers S&P 500 sauvegardés : {len(tickers)} symboles")
    return tickers


def _get_static_sp500_tickers() -> List[str]:
    """Liste statique des constituants actuels du S&P 500 (mars 2026)."""
    return [
        "MMM", "AOS", "ABT", "ABBV", "ACN", "ADBE", "AMD", "AES", "AFL", "A",
        "APD", "ABNB", "AKAM", "ALB", "ARE", "ALGN", "ALLE", "LNT", "ALL", "GOOGL",
        "GOOG", "MO", "AMZN", "AMCR", "AEE", "AEP", "AXP", "AIG", "AMT", "AWK",
        "AMP", "AME", "AMGN", "APH", "ADI", "ANSS", "AON", "APA", "AAPL", "AMAT",
        "APTV", "ACGL", "ADM", "ANET", "AJG", "AIZ", "T", "ATO", "ADSK", "ADP",
        "AZO", "AVB", "AVY", "AXON", "BKR", "BALL", "BAC", "BK", "BBWI", "BAX",
        "BDX", "BRK-B", "BBY", "BIO", "TECH", "BIIB", "BLK", "BX", "BA", "BCO",
        "BSX", "BMY", "AVGO", "BR", "BRO", "BF-B", "BLDR", "BG", "CDNS", "CZR",
        "CPT", "CPB", "COF", "CAH", "KMX", "CCL", "CARR", "CTLT", "CAT", "CBOE",
        "CBRE", "CDW", "CE", "COR", "CNC", "CNX", "CDAY", "CF", "CRL", "SCHW",
        "CHTR", "CVX", "CMG", "CB", "CHD", "CI", "CINF", "CTAS", "CSCO", "C",
        "CFG", "CLX", "CME", "CMS", "KO", "CTSH", "CL", "CMCSA", "CMA", "CAG",
        "COP", "ED", "STZ", "CEG", "COO", "CPRT", "GLW", "CPAY", "CTVA", "CSGP",
        "COST", "CTRA", "CCI", "CSX", "CMI", "CVS", "DHR", "DRI", "DVA", "DAY",
        "DE", "DAL", "XRAY", "DVN", "DXCM", "FANG", "DLR", "DFS", "DG", "DLTR",
        "D", "DPZ", "DOV", "DOW", "DHI", "DTE", "DUK", "DD", "EMN", "ETN",
        "EBAY", "ECL", "EIX", "EW", "EA", "ELV", "LLY", "EMR", "ENPH", "ETR",
        "EOG", "EPAM", "EQT", "EFX", "EQIX", "EQR", "ESS", "EL", "ETSY", "EG",
        "EVRST", "ES", "EXC", "EXPE", "EXPD", "EXR", "XOM", "FFIV", "FDS", "FICO",
        "FAST", "FRT", "FDX", "FIS", "FITB", "FSLR", "FE", "FI", "FMC", "F",
        "FTNT", "FTV", "FOXA", "FOX", "BEN", "FCX", "GRMN", "IT", "GE", "GEHC",
        "GEV", "GEN", "GNRC", "GD", "GIS", "GM", "GPC", "GILD", "GPN", "GL",
        "GDDY", "GS", "HAL", "HIG", "HAS", "HCA", "DOC", "HSIC", "HSY", "HES",
        "HPE", "HLT", "HOLX", "HD", "HON", "HRL", "HST", "HWM", "HPQ", "HUBB",
        "HUM", "HBAN", "HII", "IBM", "IEX", "IDXX", "ITW", "INCY", "IR", "PODD",
        "INTC", "ICE", "IFF", "IP", "IPG", "INTU", "ISRG", "IVZ", "INVH", "IQV",
        "IRM", "JBHT", "JBL", "JKHY", "J", "JNJ", "JCI", "JPM", "JNPR", "K",
        "KVUE", "KDP", "KEY", "KEYS", "KMB", "KIM", "KMI", "KLAC", "KHC", "KR",
        "LHX", "LH", "LRCX", "LW", "LVS", "LDOS", "LEN", "LIN", "LYV", "LKQ",
        "LMT", "L", "LOW", "LULU", "LYB", "MTB", "MRO", "MPC", "MKTX", "MAR",
        "MMC", "MLM", "MAS", "MA", "MTCH", "MKC", "MCD", "MCK", "MDT", "MRK",
        "META", "MET", "MTD", "MGM", "MCHP", "MU", "MSFT", "MAA", "MRNA", "MHK",
        "MOH", "TAP", "MDLZ", "MPWR", "MNST", "MCO", "MS", "MOS", "MSI", "MSCI",
        "NDAQ", "NTAP", "NFLX", "NEM", "NWSA", "NWS", "NEE", "NKE", "NI", "NDSN",
        "NSC", "NTRS", "NOC", "NCLH", "NRG", "NUE", "NVDA", "NVR", "NXPI", "ORLY",
        "OXY", "ODFL", "OMC", "ON", "OKE", "ORCL", "OTIS", "PCAR", "PKG", "PANW",
        "PARA", "PH", "PAYX", "PAYC", "PYPL", "PNR", "PEP", "PFE", "PCG", "PM",
        "PSX", "PNW", "PXD", "PNC", "POOL", "PPG", "PPL", "PFG", "PG", "PGR",
        "PLD", "PRU", "PEG", "PTC", "PSA", "PHM", "QRVO", "PWR", "QCOM", "DGX",
        "RL", "RJF", "RTX", "O", "REG", "REGN", "RF", "RSG", "RMD", "RVTY",
        "ROK", "ROL", "ROP", "ROST", "RCL", "SPGI", "CRM", "SBAC", "SLB", "STX",
        "SRE", "NOW", "SHW", "SPG", "SWKS", "SJM", "SNA", "SOLV", "SO", "LUV",
        "SWK", "SBUX", "STT", "STLD", "STE", "SYK", "SMCI", "SYF", "SNPS", "SYY",
        "TMUS", "TROW", "TTWO", "TPR", "TRGP", "TGT", "TEL", "TDY", "TFX", "TER",
        "TSLA", "TXN", "TXT", "TMO", "TJX", "TSCO", "TT", "TDG", "TRV", "TRMB",
        "TFC", "TYL", "TSN", "USB", "UBER", "UDR", "ULTA", "UNP", "UAL", "UPS",
        "URI", "UNH", "UHS", "VLO", "VTR", "VLTO", "VRSN", "VRSK", "VZ", "VRTX",
        "VTRS", "VICI", "V", "VMC", "WRB", "GWW", "WAB", "WBA", "WMT", "DIS",
        "WBD", "WM", "WAT", "WEC", "WFC", "WELL", "WST", "WDC", "WRK", "WY",
        "WMB", "WTW", "WYNN", "XEL", "XYL", "YUM", "ZBRA", "ZBH", "ZTS"
    ]


# ─── Prix historiques ─────────────────────────────────────────────────────────

def get_price_history(
    symbol: str,
    start: str = TRAIN_START,
    end: str = VAL_END,
    use_cache: bool = True
) -> Optional[pd.DataFrame]:
    """
    Récupère les prix EOD pour un symbole donné.
    Retourne un DataFrame avec colonnes : date, open, high, low, close, volume.
    """
    cache_path = os.path.join(DATA_DIR, "prices", f"{symbol.replace('^','')}.parquet")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if use_cache and os.path.exists(cache_path):
        df = pd.read_parquet(cache_path)
        return df

    params = {
        "symbol": symbol,
        "from": start,
        "to": end,
    }
    data = _rate_limited_get(
        f"{FMP_BASE_URL}/historical-price-eod/full",
        params
    )
    if not data or not isinstance(data, list):
        logger.warning(f"Pas de données de prix pour {symbol}")
        return None

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df.to_parquet(cache_path, index=False)
    logger.info(f"Prix {symbol} : {len(df)} jours ({df['date'].min().date()} → {df['date'].max().date()})")
    return df


# ─── Fondamentaux ─────────────────────────────────────────────────────────────

def get_income_statements(
    symbol: str,
    period: str = "quarter",
    limit: int = 60,
    use_cache: bool = True
) -> Optional[pd.DataFrame]:
    """Récupère les états de résultats (trimestriels ou annuels)."""
    cache_path = os.path.join(DATA_DIR, "fundamentals", f"{symbol}_income_{period}.parquet")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if use_cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    data = _rate_limited_get(
        f"{FMP_BASE_URL}/income-statement",
        {"symbol": symbol, "period": period, "limit": limit}
    )
    if not data or not isinstance(data, list):
        return None

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df["filingDate"] = pd.to_datetime(df["filingDate"])
    df["acceptedDate"] = pd.to_datetime(df["acceptedDate"])
    df = df.sort_values("date").reset_index(drop=True)
    df.to_parquet(cache_path, index=False)
    return df


def get_balance_sheets(
    symbol: str,
    period: str = "quarter",
    limit: int = 60,
    use_cache: bool = True
) -> Optional[pd.DataFrame]:
    """Récupère les bilans (trimestriels ou annuels)."""
    cache_path = os.path.join(DATA_DIR, "fundamentals", f"{symbol}_balance_{period}.parquet")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if use_cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    data = _rate_limited_get(
        f"{FMP_BASE_URL}/balance-sheet-statement",
        {"symbol": symbol, "period": period, "limit": limit}
    )
    if not data or not isinstance(data, list):
        return None

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df["filingDate"] = pd.to_datetime(df["filingDate"])
    df["acceptedDate"] = pd.to_datetime(df["acceptedDate"])
    df = df.sort_values("date").reset_index(drop=True)
    df.to_parquet(cache_path, index=False)
    return df


def get_cash_flow_statements(
    symbol: str,
    period: str = "quarter",
    limit: int = 60,
    use_cache: bool = True
) -> Optional[pd.DataFrame]:
    """Récupère les flux de trésorerie (trimestriels ou annuels)."""
    cache_path = os.path.join(DATA_DIR, "fundamentals", f"{symbol}_cashflow_{period}.parquet")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if use_cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    data = _rate_limited_get(
        f"{FMP_BASE_URL}/cash-flow-statement",
        {"symbol": symbol, "period": period, "limit": limit}
    )
    if not data or not isinstance(data, list):
        return None

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df["filingDate"] = pd.to_datetime(df["filingDate"])
    df["acceptedDate"] = pd.to_datetime(df["acceptedDate"])
    df = df.sort_values("date").reset_index(drop=True)
    df.to_parquet(cache_path, index=False)
    return df


def get_market_cap_history(
    symbol: str,
    start: str = TRAIN_START,
    end: str = VAL_END,
    use_cache: bool = True
) -> Optional[pd.DataFrame]:
    """Récupère la capitalisation boursière historique."""
    cache_path = os.path.join(DATA_DIR, "market_cap", f"{symbol}.parquet")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)

    if use_cache and os.path.exists(cache_path):
        return pd.read_parquet(cache_path)

    data = _rate_limited_get(
        f"{FMP_BASE_URL}/historical-market-capitalization",
        {"symbol": symbol, "from": start, "to": end}
    )
    if not data or not isinstance(data, list):
        return None

    df = pd.DataFrame(data)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").reset_index(drop=True)
    df.to_parquet(cache_path, index=False)
    return df


def get_shares_outstanding(
    symbol: str,
    use_cache: bool = True
) -> Optional[pd.DataFrame]:
    """
    Récupère les actions en circulation via shares-float.
    Note : FMP ne fournit pas d'historique granulaire des shares outstanding,
    on utilise le champ weightedAverageShsOut des états financiers.
    """
    # Utiliser les données des états de résultats (plus fiables pour l'historique)
    df = get_income_statements(symbol, period="quarter", use_cache=use_cache)
    if df is None or df.empty:
        return None
    # Extraire les colonnes pertinentes
    cols = ["date", "filingDate", "acceptedDate", "weightedAverageShsOut", "weightedAverageShsOutDil"]
    available = [c for c in cols if c in df.columns]
    return df[available].copy()


# ─── Pipeline complet ─────────────────────────────────────────────────────────

def download_all_data(tickers: List[str], max_tickers: Optional[int] = None) -> Dict[str, Any]:
    """
    Télécharge toutes les données nécessaires pour le pipeline.

    Args:
        tickers: Liste des symboles à télécharger
        max_tickers: Limite optionnelle pour les tests

    Returns:
        Dictionnaire de statut par ticker
    """
    if max_tickers:
        tickers = tickers[:max_tickers]

    logger.info(f"Début du téléchargement pour {len(tickers)} tickers")
    status = {}

    # 1. Prix de l'indice S&P 500
    logger.info("Téléchargement des prix S&P 500...")
    sp500_prices = get_price_history(SP500_SYMBOL)
    if sp500_prices is not None:
        logger.info(f"S&P 500 : {len(sp500_prices)} jours")

    # 2. Prix WTI
    logger.info("Téléchargement des prix WTI...")
    wti_prices = get_price_history(WTI_SYMBOL)
    if wti_prices is not None:
        logger.info(f"WTI : {len(wti_prices)} jours")

    # 3. Données par ticker
    for i, ticker in enumerate(tickers):
        if i % 50 == 0:
            logger.info(f"Progression : {i}/{len(tickers)} tickers traités")

        ticker_status = {}
        try:
            # Prix
            prices = get_price_history(ticker)
            ticker_status["prices"] = prices is not None and len(prices) > 0

            # Fondamentaux trimestriels
            income = get_income_statements(ticker, period="quarter")
            ticker_status["income"] = income is not None and len(income) > 0

            balance = get_balance_sheets(ticker, period="quarter")
            ticker_status["balance"] = balance is not None and len(balance) > 0

            cashflow = get_cash_flow_statements(ticker, period="quarter")
            ticker_status["cashflow"] = cashflow is not None and len(cashflow) > 0

            # Market cap
            mcap = get_market_cap_history(ticker)
            ticker_status["market_cap"] = mcap is not None and len(mcap) > 0

            status[ticker] = ticker_status

        except Exception as e:
            logger.error(f"Erreur pour {ticker}: {e}")
            status[ticker] = {"error": str(e)}

    # Sauvegarder le statut
    status_path = os.path.join(DATA_DIR, "download_status.json")
    with open(status_path, "w") as f:
        json.dump(status, f, indent=2)

    success = sum(1 for v in status.values() if isinstance(v, dict) and v.get("prices", False))
    logger.info(f"Téléchargement terminé : {success}/{len(tickers)} tickers avec données de prix")
    return status


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    tickers = get_sp500_tickers()
    logger.info(f"Univers S&P 500 : {len(tickers)} tickers")

    # Test avec les 10 premiers tickers
    status = download_all_data(tickers, max_tickers=10)
    print(json.dumps(status, indent=2))
