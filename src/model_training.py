"""
Module d'entraînement XGBoost et d'optimisation des hyperparamètres.

Pipeline :
1. Préparation des données (X, y)
2. Entraînement XGBoost avec early stopping
3. Grid search sur les hyperparamètres
4. Sélection du meilleur modèle (Spearman IC)
5. Sauvegarde du modèle
"""

import os
import json
import logging
import numpy as np
import pandas as pd
import xgboost as xgb
from itertools import product
from typing import Dict, List, Optional, Tuple, Any
from scipy import stats
from sklearn.metrics import mean_squared_error, mean_absolute_error

from config import (
    FEATURE_COLS, TARGET_COL, MODELS_DIR, RESULTS_DIR,
    TRAIN_START, TRAIN_END, VAL_START, VAL_END
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

RANDOM_SEED = 42


# ─── Préparation des données ──────────────────────────────────────────────────

def prepare_xy(
    df: pd.DataFrame,
    feature_cols: Optional[List[str]] = None
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Extrait X (features) et y (target) du DataFrame.
    Remplace les NaN par 0 (XGBoost peut gérer les NaN nativement,
    mais on préfère une imputation explicite par 0 après z-score).
    """
    if feature_cols is None:
        feature_cols = [c for c in FEATURE_COLS if c in df.columns]

    X = df[feature_cols].copy()
    y = df[TARGET_COL].copy()

    # Imputation : 0 = valeur neutre après z-score
    X = X.fillna(0)

    return X, y


# ─── Métriques financières ────────────────────────────────────────────────────

def compute_ic(y_true: pd.Series, y_pred: np.ndarray) -> float:
    """Information Coefficient (Spearman rank correlation)."""
    if len(y_true) < 5:
        return np.nan
    corr, _ = stats.spearmanr(y_true, y_pred, nan_policy="omit")
    return corr if not np.isnan(corr) else 0.0


def compute_monthly_ic(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    feature_cols: Optional[List[str]] = None
) -> pd.Series:
    """
    Calcule l'IC mensuel (Spearman) entre prédictions et réalisations.
    """
    df_eval = df.copy()
    df_eval["y_pred"] = y_pred

    monthly_ic = []
    for date, group in df_eval.groupby("date"):
        if len(group) < 5:
            continue
        ic = compute_ic(group[TARGET_COL], group["y_pred"].values)
        monthly_ic.append({"date": date, "ic": ic})

    return pd.DataFrame(monthly_ic).set_index("date")["ic"]


def compute_metrics(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    split_name: str = "validation"
) -> Dict[str, float]:
    """
    Calcule l'ensemble des métriques statistiques.
    """
    y_true = df[TARGET_COL].values

    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    ic_overall = compute_ic(pd.Series(y_true), y_pred)

    monthly_ic = compute_monthly_ic(df, y_pred)
    mean_ic = monthly_ic.mean()
    ic_std = monthly_ic.std()
    icir = mean_ic / ic_std if ic_std > 0 else 0.0

    metrics = {
        "split": split_name,
        "n_obs": len(y_true),
        "rmse": round(rmse, 6),
        "mae": round(mae, 6),
        "ic_overall": round(ic_overall, 4),
        "mean_monthly_ic": round(mean_ic, 4),
        "ic_std": round(ic_std, 4),
        "icir": round(icir, 4),
        "ic_positive_pct": round((monthly_ic > 0).mean(), 4),
    }
    logger.info(f"[{split_name}] RMSE={rmse:.4f} | MAE={mae:.4f} | IC={ic_overall:.4f} | "
                f"Mean IC={mean_ic:.4f} | ICIR={icir:.4f}")
    return metrics


# ─── Entraînement XGBoost ─────────────────────────────────────────────────────

def train_xgboost(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    params: Optional[Dict] = None,
    feature_cols: Optional[List[str]] = None
) -> Tuple[xgb.XGBRegressor, Dict]:
    """
    Entraîne un modèle XGBoost avec early stopping.

    Args:
        df_train: DataFrame d'entraînement
        df_val: DataFrame de validation
        params: Hyperparamètres XGBoost (utilise les valeurs par défaut si None)
        feature_cols: Liste des features à utiliser

    Returns:
        (model, metrics_dict)
    """
    if feature_cols is None:
        feature_cols = [c for c in FEATURE_COLS if c in df_train.columns]

    X_train, y_train = prepare_xy(df_train, feature_cols)
    X_val, y_val = prepare_xy(df_val, feature_cols)

    default_params = {
        "objective": "reg:squarederror",
        "max_depth": 3,
        "learning_rate": 0.05,
        "n_estimators": 1000,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "min_child_weight": 5,
        "random_state": RANDOM_SEED,
        "n_jobs": -1,
        "verbosity": 0,
        "early_stopping_rounds": 50,
    }
    if params:
        default_params.update(params)

    model = xgb.XGBRegressor(**default_params)

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )

    best_iter = model.best_iteration
    logger.info(f"XGBoost entraîné : {best_iter} itérations (early stopping)")

    # Prédictions
    y_pred_train = model.predict(X_train)
    y_pred_val = model.predict(X_val)

    metrics = {
        "train": compute_metrics(df_train, y_pred_train, "train"),
        "val": compute_metrics(df_val, y_pred_val, "validation"),
        "best_iteration": best_iter,
        "params": default_params,
        "n_features": len(feature_cols),
        "feature_cols": feature_cols,
    }

    return model, metrics


# ─── Grid Search ─────────────────────────────────────────────────────────────

def grid_search(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    feature_cols: Optional[List[str]] = None,
    search_space: Optional[Dict] = None
) -> Tuple[xgb.XGBRegressor, Dict, pd.DataFrame]:
    """
    Effectue une recherche par grille sur les hyperparamètres XGBoost.
    Critère de sélection : Spearman IC sur la validation.

    Returns:
        (best_model, best_params, results_df)
    """
    if feature_cols is None:
        feature_cols = [c for c in FEATURE_COLS if c in df_train.columns]

    if search_space is None:
        search_space = {
            "max_depth": [2, 3, 4],
            "learning_rate": [0.03, 0.05, 0.1],
            "min_child_weight": [3, 5, 10],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.6, 0.8, 1.0],
        }

    # Générer toutes les combinaisons
    keys = list(search_space.keys())
    values = list(search_space.values())
    combinations = list(product(*values))
    total = len(combinations)
    logger.info(f"Grid search : {total} combinaisons d'hyperparamètres")

    X_train, y_train = prepare_xy(df_train, feature_cols)
    X_val, y_val = prepare_xy(df_val, feature_cols)

    results = []
    best_ic = -np.inf
    best_model = None
    best_params = None

    for i, combo in enumerate(combinations):
        params = dict(zip(keys, combo))
        if i % 20 == 0:
            logger.info(f"Grid search : {i}/{total} combinaisons testées")

        try:
            model_params = {
                "objective": "reg:squarederror",
                "n_estimators": 500,
                "random_state": RANDOM_SEED,
                "n_jobs": -1,
                "verbosity": 0,
                "early_stopping_rounds": 30,
                **params
            }
            model = xgb.XGBRegressor(**model_params)
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )

            y_pred_val = model.predict(X_val)
            ic = compute_ic(y_val, y_pred_val)
            rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))

            result = {**params, "ic": ic, "rmse": rmse, "best_iter": model.best_iteration}
            results.append(result)

            if ic > best_ic:
                best_ic = ic
                best_model = model
                best_params = params
                logger.info(f"Nouveau meilleur IC : {ic:.4f} avec {params}")

        except Exception as e:
            logger.warning(f"Erreur pour params {params}: {e}")
            results.append({**params, "ic": np.nan, "rmse": np.nan, "best_iter": 0})

    results_df = pd.DataFrame(results).sort_values("ic", ascending=False)

    # Sauvegarder les résultats
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results_df.to_csv(os.path.join(RESULTS_DIR, "grid_search_results.csv"), index=False)
    logger.info(f"Meilleurs hyperparamètres : {best_params} (IC={best_ic:.4f})")

    return best_model, best_params, results_df


# ─── Feature importance ───────────────────────────────────────────────────────

def get_feature_importance(
    model: xgb.XGBRegressor,
    feature_cols: List[str]
) -> pd.DataFrame:
    """
    Extrait et formate l'importance des features.
    """
    importance = model.feature_importances_
    df_imp = pd.DataFrame({
        "feature": feature_cols,
        "importance": importance,
    }).sort_values("importance", ascending=False)
    df_imp["importance_pct"] = df_imp["importance"] / df_imp["importance"].sum() * 100
    return df_imp


# ─── Sauvegarde / chargement ──────────────────────────────────────────────────

def save_model(
    model: xgb.XGBRegressor,
    metrics: Dict,
    name: str = "xgboost_final"
) -> str:
    """Sauvegarde le modèle et ses métriques."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    model_path = os.path.join(MODELS_DIR, f"{name}.json")
    metrics_path = os.path.join(MODELS_DIR, f"{name}_metrics.json")

    model.save_model(model_path)

    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    logger.info(f"Modèle sauvegardé : {model_path}")
    return model_path


def load_model(name: str = "xgboost_final") -> xgb.XGBRegressor:
    """Charge un modèle sauvegardé."""
    model_path = os.path.join(MODELS_DIR, f"{name}.json")
    model = xgb.XGBRegressor()
    model.load_model(model_path)
    return model


# ─── Pipeline complet ─────────────────────────────────────────────────────────

def run_training_pipeline(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    run_grid_search: bool = True,
    feature_cols: Optional[List[str]] = None
) -> Tuple[xgb.XGBRegressor, Dict]:
    """
    Pipeline complet d'entraînement :
    1. Entraînement avec paramètres par défaut
    2. Grid search optionnel
    3. Entraînement final avec les meilleurs paramètres
    4. Sauvegarde

    Returns:
        (best_model, all_metrics)
    """
    if feature_cols is None:
        feature_cols = [c for c in FEATURE_COLS if c in df_train.columns]

    logger.info(f"Pipeline d'entraînement avec {len(feature_cols)} features")
    logger.info(f"Train : {len(df_train)} obs | Val : {len(df_val)} obs")

    all_metrics = {}

    # 1. Entraînement baseline
    logger.info("=== Entraînement baseline ===")
    baseline_model, baseline_metrics = train_xgboost(df_train, df_val, feature_cols=feature_cols)
    all_metrics["baseline"] = baseline_metrics
    save_model(baseline_model, baseline_metrics, "xgboost_baseline")

    best_model = baseline_model
    best_metrics = baseline_metrics

    # 2. Grid search
    if run_grid_search:
        logger.info("=== Grid Search ===")
        gs_model, gs_params, gs_results = grid_search(df_train, df_val, feature_cols=feature_cols)

        if gs_model is not None and gs_params is not None:
            # Ré-entraîner avec les meilleurs params et plus d'estimateurs
            logger.info("=== Entraînement final avec meilleurs hyperparamètres ===")
            final_params = {**gs_params, "n_estimators": 1000}
            final_model, final_metrics = train_xgboost(
                df_train, df_val, params=final_params, feature_cols=feature_cols
            )
            all_metrics["grid_search_best"] = final_metrics
            all_metrics["grid_search_results_top10"] = gs_results.head(10).to_dict("records")

            # Comparer avec baseline
            baseline_ic = baseline_metrics["val"]["mean_monthly_ic"]
            final_ic = final_metrics["val"]["mean_monthly_ic"]
            if final_ic >= baseline_ic:
                logger.info(f"Grid search améliore l'IC : {baseline_ic:.4f} → {final_ic:.4f}")
                best_model = final_model
                best_metrics = final_metrics
            else:
                logger.info(f"Baseline conservé (IC baseline={baseline_ic:.4f} >= IC grid={final_ic:.4f})")

    # 3. Feature importance
    fi = get_feature_importance(best_model, feature_cols)
    all_metrics["feature_importance"] = fi.to_dict("records")
    fi.to_csv(os.path.join(RESULTS_DIR, "feature_importance.csv"), index=False)
    logger.info("Feature importance :\n" + fi.to_string())

    # 4. Sauvegarder le meilleur modèle
    save_model(best_model, best_metrics, "xgboost_final")

    # 5. Sauvegarder toutes les métriques
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "training_metrics.json"), "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)

    return best_model, all_metrics


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from feature_engineering import prepare_ml_dataset
    import pandas as pd

    dataset_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dataset_normalized.parquet")
    if os.path.exists(dataset_path):
        df = pd.read_parquet(dataset_path)
        df_train, df_val = prepare_ml_dataset(df)
        model, metrics = run_training_pipeline(df_train, df_val, run_grid_search=False)
        print(json.dumps(metrics["baseline"]["val"], indent=2))
