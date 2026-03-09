# Pipeline XGBoost — Prédiction de Rendement Excédentaire S&P 500

**Auteur :** Pipeline automatisé  
**Date :** Mars 2026  
**Données :** Financial Modeling Prep (FMP) API  
**Univers :** 498 actions du S&P 500  
**Période train :** Janvier 2013 – Décembre 2023  
**Période validation :** Janvier 2024 – Décembre 2024  

---

## 1. Objectif

Ce pipeline prédit le **rendement excédentaire à 1 an** de chaque action du S&P 500 par rapport à l'indice, en utilisant un modèle XGBoost entraîné sur des données fondamentales et de momentum. L'objectif est de construire un signal de classement (ranking) permettant de sélectionner les meilleures actions (long) et d'éviter les pires (short).

La variable cible est définie comme :

```
target = log(P_{t+252}/P_t) - log(SP500_{t+252}/SP500_t)
```

soit le rendement logarithmique excédentaire à 1 an par rapport au S&P 500.

---

## 2. Données et Features

### 2.1 Source des données

Toutes les données sont téléchargées via l'API **Financial Modeling Prep (FMP)** :

| Endpoint | Description |
|----------|-------------|
| `/stable/sp500-constituent` | Univers S&P 500 (499 tickers) |
| `/stable/historical-price-eod/full` | Prix journaliers (2013–2025) |
| `/stable/income-statement` | Compte de résultat annuel |
| `/stable/balance-sheet-statement` | Bilan annuel |
| `/stable/cash-flow-statement` | Tableau des flux de trésorerie |
| `/stable/historical-market-capitalization` | Capitalisation boursière |

### 2.2 Construction Point-in-Time

Pour éviter tout **look-ahead bias**, les données fondamentales sont associées à chaque date de rebalancement mensuelle en utilisant uniquement les états financiers dont la date de dépôt (`filingDate`) est antérieure à la date d'observation. Le dataset final contient **77 688 observations** (498 tickers × 156 mois).

### 2.3 Features Construites

| Feature | Description | Type |
|---------|-------------|------|
| `earnings_yield` | Bénéfice net / Capitalisation boursière | Fondamental |
| `fcf_yield` | Free Cash Flow / Capitalisation boursière | Fondamental |
| `roic` | Retour sur capital investi | Fondamental |
| `lt_liabilities_ratio` | Dettes LT / Total actif | Fondamental |
| `rev_growth_5y` | Croissance du CA sur 5 ans (CAGR) | Croissance |
| `ni_growth_5y` | Croissance du bénéfice net sur 5 ans | Croissance |
| `cf_growth_5y` | Croissance du FCF sur 5 ans | Croissance |
| `shares_growth_5y` | Croissance des actions en circulation | Dilution |
| `mom_20_50` | Momentum court terme (20j/50j) | Momentum |
| `mom_50_200` | Momentum moyen terme (50j/200j) | Momentum |
| `mom_20_200` | Momentum long terme (20j/200j) | Momentum |
| `oil_mom_20_50` | Momentum WTI court terme | Macro |
| `oil_mom_50_200` | Momentum WTI moyen terme | Macro |
| `oil_mom_20_200` | Momentum WTI long terme | Macro |

**Note sur la normalisation :** Les features sont winsorisées aux percentiles 1% et 99% (fit sur le train, appliqué sur la validation). Le z-score cross-sectionnel a été délibérément évité car il introduit un biais de distribution entre les périodes d'entraînement et de validation pour un modèle basé sur des arbres de décision.

---

## 3. Modèle XGBoost

### 3.1 Architecture

- **Algorithme :** XGBoost (Gradient Boosted Trees)
- **Objectif :** `reg:squarederror` (régression sur le rendement excédentaire)
- **Évaluation :** Information Coefficient (IC de Spearman) mensuel

### 3.2 Optimisation des Hyperparamètres

Un **grid search** sur 243 combinaisons a été effectué :

| Hyperparamètre | Valeurs testées |
|----------------|-----------------|
| `max_depth` | 2, 3, 4 |
| `learning_rate` | 0.01, 0.05, 0.1 |
| `min_child_weight` | 3, 5, 10 |
| `subsample` | 0.7, 0.85, 1.0 |
| `colsample_bytree` | 0.6, 0.8, 1.0 |
| `n_estimators` | 500 (avec early stopping) |

**Meilleurs hyperparamètres :**

| Paramètre | Valeur |
|-----------|--------|
| `max_depth` | 4 |
| `learning_rate` | 0.1 |
| `min_child_weight` | 10 |
| `subsample` | 1.0 |
| `colsample_bytree` | 1.0 |
| `n_estimators` | ~244 (early stopping) |

### 3.3 Métriques du Modèle

| Métrique | Train (2013–2023) | Validation (2024) |
|----------|-------------------|-------------------|
| RMSE | 0.2486 | 0.3003 |
| IC global (Spearman) | 0.2455 | 0.0371 |
| IC mensuel moyen | 0.1933 | **0.0413** |
| ICIR | 1.3766 | **0.5784** |

> **Interprétation :** Un IC mensuel moyen de 0.04 est considéré comme **significatif** dans la littérature quantitative (seuil usuel : 0.03–0.05). L'ICIR de 0.58 indique une bonne stabilité du signal.

---

## 4. Backtest de Portefeuille

### 4.1 Méthodologie

- **Rebalancement :** Mensuel (fin de mois)
- **Portefeuille Long :** Top 10% des actions prédites (≈49 actions)
- **Portefeuille Short :** Bottom 10% des actions prédites (≈49 actions)
- **Rendements :** Rendements excédentaires à 1 an (overlapping)

### 4.2 Résultats Validation (2024)

| Métrique | Long-Short | Long Only |
|----------|------------|-----------|
| Rendement annuel moyen | **+10.61%** | — |
| Volatilité (corr. overlapping) | 18.53% | — |
| Sharpe Ratio | **0.57** | — |
| Hit Rate | **100%** | — |
| Turnover moyen | 28.11% | — |

### 4.3 Spread Déciles

Le spread entre le décile 10 (top prédit) et le décile 1 (bottom prédit) est de **+10.30%** sur la validation 2024 :

| Décile | Rendement excédentaire moyen |
|--------|------------------------------|
| D1 (bottom) | -15.29% |
| D5 | -11.57% |
| D10 (top) | **-4.99%** |
| **Spread D10-D1** | **+10.30%** |

> **Note contextuelle :** En 2024, le S&P 500 a été dominé par un petit nombre de méga-capitalisations (Magnificent 7). La majorité des actions individuelles a sous-performé l'indice (rendements excédentaires négatifs). Dans ce contexte, le modèle discrimine efficacement les moins mauvaises actions des pires.

### 4.4 IC Mensuel Validation 2024

| Mois | IC |
|------|----|
| Jan 2024 | 0.186 |
| Fév 2024 | 0.054 |
| Mar 2024 | 0.015 |
| Avr 2024 | 0.129 |
| Mai 2024 | 0.169 |
| Jun 2024 | 0.116 |
| Jul 2024 | 0.127 |
| Aoû 2024 | 0.150 |
| Sep 2024 | 0.136 |
| Oct 2024 | 0.132 |
| Nov 2024 | 0.127 |
| Déc 2024 | 0.100 |
| **Moyenne** | **0.120** |

---

## 5. Importance des Features

| Rang | Feature | Importance |
|------|---------|------------|
| 1 | `oil_mom_50_200` | 9.2% |
| 2 | `mom_20_200` | 8.8% |
| 3 | `earnings_yield` | 8.2% |
| 4 | `shares_growth_5y` | 7.9% |
| 5 | `rev_growth_5y` | 7.6% |
| 6 | `roic` | 7.3% |
| 7 | `oil_mom_20_200` | 7.2% |
| 8 | `cf_growth_5y` | 7.1% |
| 9 | `fcf_yield` | 7.0% |
| 10 | `lt_liabilities_ratio` | 6.9% |
| 11 | `ni_growth_5y` | 6.6% |
| 12 | `mom_50_200` | 6.2% |
| 13 | `mom_20_50` | 5.2% |
| 14 | `oil_mom_20_50` | 4.8% |

Les features les plus importantes sont le **momentum pétrolier** (proxy macro), le **momentum actions** et les **fondamentaux de valorisation** (earnings yield, ROIC).

---

## 6. Structure du Code

```
financial_pred/
├── src/
│   ├── config.py               # Configuration globale (API key, dates, features)
│   ├── data_ingestion.py       # Téléchargement FMP avec cache parquet
│   ├── feature_engineering.py  # Construction dataset point-in-time + winsorisation
│   ├── model_training.py       # XGBoost + grid search + métriques IC
│   ├── backtest.py             # Simulation portefeuille déciles + métriques
│   ├── main.py                 # Orchestration pipeline complet
│   └── generate_report_charts.py  # Visualisations enrichies
├── data/
│   ├── sp500_tickers.json      # Univers S&P 500
│   ├── prices/                 # Prix journaliers (500 fichiers parquet)
│   ├── fundamentals/           # États financiers (1494 fichiers parquet)
│   ├── market_cap/             # Capitalisation boursière (497 fichiers)
│   └── dataset_raw.parquet     # Dataset point-in-time (77 688 obs × 17 cols)
├── results/
│   ├── final_report.json       # Rapport JSON complet
│   ├── dashboard.png           # Tableau de bord principal
│   ├── feature_importance.png  # Importance des features
│   ├── validation_*.csv/png    # Résultats backtest validation
│   └── train_*.csv/png         # Résultats backtest train
└── RAPPORT_FINAL.md            # Ce rapport
```

---

## 7. Utilisation

```bash
# Installation des dépendances
pip install xgboost scikit-learn scipy pandas numpy matplotlib pyarrow tqdm

# Lancer le pipeline complet (avec grid search)
python src/main.py --max-tickers 503

# Lancer sans grid search (plus rapide)
python src/main.py --max-tickers 503 --no-grid-search

# Téléchargement des données uniquement
python src/main.py --max-tickers 503 --download-only
```

**Paramètres de configuration** (`src/config.py`) :
- `FMP_API_KEY` : Clé API FMP
- `TRAIN_START/TRAIN_END` : Période d'entraînement
- `VAL_START/VAL_END` : Période de validation
- `FEATURE_COLS` : Liste des features utilisées

---

## 8. Limites et Pistes d'Amélioration

1. **Survivorship bias :** L'univers est basé sur les constituants actuels du S&P 500, ce qui introduit un biais de survie. Une amélioration serait d'utiliser l'historique des constituants.

2. **Overlapping returns :** Les rendements à 1 an mesurés mensuellement se chevauchent sur 12 mois. Les métriques de volatilité et de Sharpe sont corrigées par √12, mais une correction de Newey-West serait plus rigoureuse.

3. **Features supplémentaires :** Sentiment de marché, données alternatives (satellite, transactions insiders), ratios sectoriels relatifs.

4. **Walk-forward validation :** Remplacer le split train/val fixe par une validation walk-forward pour des métriques plus robustes.

5. **Coûts de transaction :** Le backtest ne tient pas compte des coûts de transaction (bid-ask spread, impact de marché).

6. **Neutralité sectorielle :** Implémenter une stratégie sector-neutral pour réduire l'exposition aux facteurs sectoriels.
