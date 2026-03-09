"""
Configuration du projet de prédiction de rendement S&P 500.
"""

import os

# ─── API ──────────────────────────────────────────────────────────────────────
FMP_API_KEY = "VOTRE_CLE_API_ICI"
FMP_BASE_URL = "https://financialmodelingprep.com/stable"
API_CALLS_PER_MINUTE = 300

# ─── Univers & Période ────────────────────────────────────────────────────────
# Univers : S&P 500 actuel (fallback — survivorship bias documenté)
TRAIN_START = "2013-01-01"
TRAIN_END   = "2023-12-31"
VAL_START   = "2024-01-01"
VAL_END     = "2025-12-31"

# ─── Modèle ───────────────────────────────────────────────────────────────────
FORWARD_DAYS = 252          # Horizon de prédiction (1 an de trading)
REBAL_FREQ   = "BME"        # Business Month End (pandas)

# ─── Chemins ──────────────────────────────────────────────────────────────────
BASE_DIR    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR    = os.path.join(BASE_DIR, "data")
MODELS_DIR  = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# ─── Symboles de référence ────────────────────────────────────────────────────
SP500_SYMBOL = "^GSPC"   # Indice S&P 500
WTI_SYMBOL   = "OUSX"    # WTI Crude Oil (FMP)

# ─── Features ─────────────────────────────────────────────────────────────────
FEATURE_COLS = [
    "earnings_yield",
    "fcf_yield",
    "roic",
    "lt_liabilities_ratio",
    "rev_growth_5y",
    "ni_growth_5y",
    "cf_growth_5y",
    "shares_growth_5y",
    "mom_20_50",
    "mom_50_200",
    "mom_20_200",
    "oil_mom_20_50",
    "oil_mom_50_200",
    "oil_mom_20_200",
]

TARGET_COL = "target_excess_return"
