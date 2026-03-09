"""
Script principal d'orchestration du pipeline de prédiction S&P 500.

Étapes :
1. Téléchargement des données (FMP API)
2. Construction du dataset point-in-time
3. Feature engineering et normalisation
4. Entraînement XGBoost + Grid Search
5. Évaluation et backtest de portefeuille
6. Génération du rapport final
"""

import os
import sys
import json
import logging
import argparse
import numpy as np
import pandas as pd

# Ajouter le répertoire src au path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    DATA_DIR, MODELS_DIR, RESULTS_DIR,
    FEATURE_COLS, TARGET_COL,
    TRAIN_START, TRAIN_END, VAL_START, VAL_END
)
from data_ingestion import get_sp500_tickers, download_all_data
from feature_engineering import build_dataset, normalize_features, prepare_ml_dataset
from model_training import (
    run_training_pipeline, prepare_xy, compute_metrics,
    compute_monthly_ic, get_feature_importance, load_model
)
from backtest import run_backtest

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "pipeline.log"))
    ]
)
logger = logging.getLogger(__name__)


def run_pipeline(
    max_tickers: int = None,
    run_grid_search: bool = True,
    use_cache: bool = True,
    download_only: bool = False
):
    """
    Pipeline complet de prédiction.

    Args:
        max_tickers: Limite le nombre de tickers (None = tous)
        run_grid_search: Effectue la recherche par grille
        use_cache: Utilise les données en cache si disponibles
        download_only: Arrête après le téléchargement
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    logger.info("=" * 70)
    logger.info("PIPELINE DE PRÉDICTION S&P 500 — XGBoost")
    logger.info("=" * 70)

    # ─── Étape 1 : Univers ────────────────────────────────────────────────────
    logger.info("\n[ÉTAPE 1] Récupération de l'univers S&P 500")
    tickers = get_sp500_tickers()
    logger.info(f"Univers : {len(tickers)} tickers")
    if max_tickers:
        tickers = tickers[:max_tickers]
        logger.info(f"Limité à {max_tickers} tickers pour ce run")

    # ─── Étape 2 : Téléchargement des données ─────────────────────────────────
    logger.info("\n[ÉTAPE 2] Téléchargement des données via FMP API")
    status = download_all_data(tickers, max_tickers=None)
    success_count = sum(1 for v in status.values() if isinstance(v, dict) and v.get("prices", False))
    logger.info(f"Données téléchargées : {success_count}/{len(tickers)} tickers avec prix")

    if download_only:
        logger.info("Mode download_only : pipeline arrêté après téléchargement")
        return

    # ─── Étape 3 : Construction du dataset ────────────────────────────────────
    logger.info("\n[ÉTAPE 3] Construction du dataset point-in-time")
    df_raw = build_dataset(tickers, use_cache=use_cache)
    logger.info(f"Dataset brut : {len(df_raw)} observations")
    logger.info(f"Features disponibles : {[c for c in FEATURE_COLS if c in df_raw.columns]}")

    # Statistiques du dataset
    missing_pct = df_raw[FEATURE_COLS].isna().mean() * 100
    logger.info("Taux de valeurs manquantes par feature :")
    for col, pct in missing_pct.items():
        logger.info(f"  {col}: {pct:.1f}%")

    # ─── Étape 4 : Préparation ML ─────────────────────────────────────────────
    logger.info("\n[ÉTAPE 4] Normalisation et split train/val")
    df_train, df_val = prepare_ml_dataset(df_raw)

    logger.info(f"Train : {len(df_train)} obs ({df_train['date'].min().date()} → {df_train['date'].max().date()})")
    logger.info(f"Val   : {len(df_val)} obs ({df_val['date'].min().date()} → {df_val['date'].max().date()})")

    # Sauvegarder les datasets
    df_train.to_parquet(os.path.join(DATA_DIR, "dataset_train.parquet"), index=False)
    df_val.to_parquet(os.path.join(DATA_DIR, "dataset_val.parquet"), index=False)

    # ─── Étape 5 : Entraînement ───────────────────────────────────────────────
    logger.info("\n[ÉTAPE 5] Entraînement XGBoost")
    feature_cols = [c for c in FEATURE_COLS if c in df_train.columns]
    model, all_metrics = run_training_pipeline(
        df_train, df_val,
        run_grid_search=run_grid_search,
        feature_cols=feature_cols
    )

    # ─── Étape 6 : Évaluation finale ──────────────────────────────────────────
    logger.info("\n[ÉTAPE 6] Évaluation finale sur la validation")
    X_val, y_val = prepare_xy(df_val, feature_cols)
    y_pred_val = model.predict(X_val)

    # IC mensuel
    monthly_ic = compute_monthly_ic(df_val, y_pred_val)
    monthly_ic.to_csv(os.path.join(RESULTS_DIR, "monthly_ic_validation.csv"))

    # Feature importance
    fi_df = get_feature_importance(model, feature_cols)

    # ─── Étape 7 : Backtest ───────────────────────────────────────────────────
    logger.info("\n[ÉTAPE 7] Simulation de portefeuille (backtest)")
    backtest_results = run_backtest(
        df_val, y_pred_val, monthly_ic, fi_df,
        split_name="validation"
    )

    # Backtest sur train également
    X_train, y_train = prepare_xy(df_train, feature_cols)
    y_pred_train = model.predict(X_train)
    monthly_ic_train = compute_monthly_ic(df_train, y_pred_train)
    backtest_train = run_backtest(
        df_train, y_pred_train, monthly_ic_train, fi_df,
        split_name="train"
    )

    # ─── Rapport final ────────────────────────────────────────────────────────
    logger.info("\n[ÉTAPE 8] Génération du rapport final")

    final_report = {
        "pipeline_config": {
            "n_tickers": len(tickers),
            "train_period": f"{TRAIN_START} → {TRAIN_END}",
            "val_period": f"{VAL_START} → {VAL_END}",
            "features": feature_cols,
            "n_features": len(feature_cols),
            "run_grid_search": run_grid_search,
        },
        "dataset_stats": {
            "total_observations": len(df_raw),
            "train_observations": len(df_train),
            "val_observations": len(df_val),
            "missing_pct": missing_pct.to_dict(),
        },
        "model_metrics": all_metrics.get("baseline", {}),
        "backtest_validation": backtest_results,
        "backtest_train": backtest_train,
        "feature_importance": fi_df.to_dict("records"),
    }

    report_path = os.path.join(RESULTS_DIR, "final_report.json")
    with open(report_path, "w") as f:
        json.dump(final_report, f, indent=2, default=str)

    logger.info(f"\nRapport final sauvegardé : {report_path}")
    logger.info("=" * 70)
    logger.info("PIPELINE TERMINÉ AVEC SUCCÈS")
    logger.info("=" * 70)

    # Résumé des résultats clés
    val_metrics = all_metrics.get("baseline", {}).get("val", {})
    ls_metrics = backtest_results.get("long_short_metrics", {})
    logger.info("\n=== RÉSUMÉ DES RÉSULTATS ===")
    logger.info(f"IC moyen (validation)  : {val_metrics.get('mean_monthly_ic', 'N/A')}")
    logger.info(f"ICIR (validation)      : {val_metrics.get('icir', 'N/A')}")
    logger.info(f"Sharpe L/S             : {ls_metrics.get('sharpe_ratio', 'N/A')}")
    logger.info(f"Rendement ann. L/S     : {ls_metrics.get('annualized_return', 'N/A')}")
    logger.info(f"Max Drawdown L/S       : {ls_metrics.get('max_drawdown', 'N/A')}")

    return final_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline de prédiction S&P 500")
    parser.add_argument("--max-tickers", type=int, default=None,
                        help="Nombre maximum de tickers (None = tous)")
    parser.add_argument("--no-grid-search", action="store_true",
                        help="Désactiver le grid search")
    parser.add_argument("--no-cache", action="store_true",
                        help="Forcer le re-téléchargement des données")
    parser.add_argument("--download-only", action="store_true",
                        help="Télécharger les données seulement")
    args = parser.parse_args()

    run_pipeline(
        max_tickers=args.max_tickers,
        run_grid_search=not args.no_grid_search,
        use_cache=not args.no_cache,
        download_only=args.download_only,
    )
