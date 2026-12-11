# T20 Score Predictor

An end-to-end machine learning and MLOps system for predicting the final first-innings score of an international T20 cricket match from the live match state.

## Project Overview

This project combines ball-by-ball data preprocessing, cricket domain feature engineering, leakage-free model benchmarking, reproducible pipeline orchestration, experiment tracking, and API-backed web serving into a unified workflow.

Raw match records are transformed into match-state and momentum features, evaluated across eight regression algorithms using match-grouped validation, tuned with LightGBM, registered in MLflow, and served through a validated FastAPI REST backend with an interactive Streamlit interface.

## Problem Statement

Estimating the final total of an ongoing T20 innings depends on multiple interacting match factors:

- Current score and overs completed (balls remaining)
- Wickets remaining in hand
- Current run rate (CRR) relative to recent scoring momentum (last 5 overs)
- Match phase (powerplay, middle overs, and death overs)
- Batting and bowling team matchups

This system translates live innings state variables into an objective, data-driven score prediction and expected score range.

## Data Processing and Feature Engineering

### 1. Data Preprocessing (`src/data/Data_Preprocessing.py`)
- Loads consolidated raw match data (`data/raw/dataset_level_new.pkl`).
- Excludes Duckworth-Lewis / rain-shortened (`info.outcome.method`) and `no result` matches.
- Filters to men's international 20-over matches (`info.gender == "male"`, `info.overs == 20`).
- Parses first-innings deliveries (match ID, teams, ball, batter, bowler, total runs, dismissal indicator, city, venue).
- Filters matches to 10 international teams: Afghanistan, Australia, Bangladesh, England, India, New Zealand, Pakistan, South Africa, Sri Lanka, and West Indies.
- Saves the processed ball-by-ball dataset to `data/processed/dataset_level2.pkl`.

### 2. Feature Engineering (`src/features/Feature_Engineering.py`)
- Imputes missing city values from venue names and retains cities with more than 600 recorded deliveries.
- Filters to complete first innings (`>= 114` balls bowled or all 10 wickets lost).
- Computes live match-state features and domain interactions (21 model input features: 2 categorical + 19 numeric):
  - **Categorical features:** `batting_team`, `bowling_team`
  - **Core state features:** `current_score`, `balls_left`, `wickets_left`, `crr`, `last_five` (rolling 30-ball run sum)
  - **Engineered interaction features:** `balls_bowled_feat`, `innings_progress`, `wickets_lost`, `last_five_rpo`, `momentum_diff`, `run_rate_ratio`, `expected_remaining_crr`, `expected_remaining_last5`, `projected_crr_score`, `projected_last5_score`, `wickets_x_balls_left`, `balls_per_wicket_left`, `is_death_overs`, `runs_per_wicket`
- Sets the regression target `runs_x` as the final first-innings total and drops rows without a full 30-ball lookback window (`last_five` NaNs).
- Saves the feature-ready dataset to `data/interim/dataset_level3_feature_ready.pkl`.

## Modeling Approach and Validation

### Leakage-Free Splitting and Preprocessing (`src/models/_training_utils.py`)
- **Match-Grouped Split:** Uses `GroupShuffleSplit` grouped by `match_id` (`test_size: 0.1`, `random_state: 1`) so deliveries from the same match never appear in both training and test sets.
- **Match-Grouped Cross-Validation:** Hyperparameter search uses 5-fold `GroupKFold` grouped by `match_id`.
- **Pipeline Preprocessing:** A `ColumnTransformer` applies `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` to `batting_team` and `bowling_team`, with optional `StandardScaler` on numeric features for scale-sensitive algorithms (Ridge, SVR, KNN).

### Multi-Model Baseline Benchmarking (`src/models/compare_models.py`)
Eight regression algorithms were benchmarked on the unseen-match test split (`56,385` training rows, `6,178` test rows; SVR trained on a `10,075`-row match-grouped subsample for computational tractability) and ranked by Test R2 (with Test MAE as tie-breaker):

| Rank | Algorithm | Test R2 | Test MAE | Test RMSE | Single Infer (ms) | Model Size (MB) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | LightGBM (`lightgbm`) | 0.6467 | 14.37 | 19.24 | 6.79 | 0.28 |
| 2 | Ridge Regression (`ridge`) | 0.6446 | 14.19 | 19.30 | 6.54 | 0.002 |
| 3 | HistGradientBoosting (`hist_gradient_boosting`) | 0.6334 | 14.64 | 19.60 | 9.55 | 0.35 |
| 4 | CatBoost (`catboost`) | 0.6145 | 15.19 | 20.10 | 3.55 | 1.07 |
| 5 | SVR (`svr`) | 0.5914 | 15.70 | 20.69 | 4.52 | 1.86 |
| 6 | XGBoost (`xgboost`) | 0.5805 | 15.60 | 20.97 | 3.26 | 0.44 |
| 7 | Random Forest (`random_forest`) | 0.5435 | 16.04 | 21.87 | 21.77 | 154.57 |
| 8 | KNN (`knn`) | 0.3166 | 20.53 | 26.76 | 8.98 | 10.33 |

### Selected LightGBM Pipeline (`src/models/Training_Model.py`)
Based on the benchmark leaderboard, `LGBMRegressor` was selected as the primary model and tuned via `GridSearchCV` (5-fold `GroupKFold`, configured in `params.yaml`) on the engineered feature set (`52,966` training rows, `5,975` test rows):

- **Best 5-Fold CV R2:** `0.7151` (`± 0.0505`)
- **Train R2 / MAE / RMSE:** `0.7696` / `12.33` / `16.60`
- **Test R2 / MAE / RMSE:** `0.7796` / `11.72` / `15.78`
- **Single-Row Inference Latency:** `5.95 ms`
- **Serialized Model Size:** `0.36 MB`

## DVC Pipeline and MLOps Workflow

The workflow is orchestrated as a four-stage DVC pipeline defined in `dvc.yaml`:

1. **Data_Preprocessing** (`src/data/Data_Preprocessing.py`) -> `data/processed/dataset_level2.pkl`
2. **Feature_Engineering** (`src/features/Feature_Engineering.py`) -> `data/interim/dataset_level3_feature_ready.pkl`
3. **Training_Model** (`src/models/Training_Model.py --dagshub`) -> `model/pipe.pkl`, `model/lightgbm_pipe.pkl`, `reports/lightgbm_best_params.json`, `reports/lightgbm_metrics.json`
4. **Register_Model** (`src/models/register_model.py --model lightgbm --dagshub`) -> Logs parameters, metrics, and pipeline artifact to MLflow, registers `T20-Score-Predictor`, and transitions the latest version to `Staging`.

Experiment runs, hyperparameters, evaluation metrics, and model artifacts are tracked via MLflow (configured for DagsHub remote tracking with automatic fallback to local `sqlite:///mlruns/mlflow.db`).

## Backend API and Frontend Application

### FastAPI Service (`fast_api/main.py`)
- Loads `model/pipe.pkl` (or falls back to the winning algorithm in `reports/model_comparison.json`).
- **Endpoints:**
  - `GET /`: API overview and available endpoints.
  - `GET /health`: Service health check returning loaded model status and active algorithm.
  - `POST /predict`: Accepts validated `MatchInput` (`batting_team`, `bowling_team`, `current_score`, `overs`, `wickets_left`, `last_five_overs_runs`), verifies team distinctness, `over.ball` notation (`ball <= 6`), and `last_five_overs_runs <= current_score`, computes all 19 numeric features, clamps predictions to `>= current_score`, and returns `predicted_score` with a `±10` run `score_range`.

### Streamlit Dashboard (`frontend/app.py`)
- Provides interactive selection for batting/bowling teams, current score, overs completed, wickets left, and last 5 overs runs.
- Displays live derived statistics (balls left, current run rate), predicted final score, projected score range, runs to add, required run rate, and pacing insights.

## Tech Stack

- **Data Processing and Modeling:** Python, Pandas, NumPy, Scikit-learn, LightGBM, XGBoost, CatBoost
- **MLOps and Experimentation:** DVC, MLflow, DagsHub, PyYAML
- **Serving and UI:** FastAPI, Uvicorn, Pydantic, Streamlit, Requests

## Setup and Usage

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the DVC Pipeline
```bash
dvc repro
```

To run the multi-model baseline comparison:
```bash
python src/models/compare_models.py
```

### 3. Start the FastAPI Backend
```bash
uvicorn fast_api.main:app --reload --port 8000
```

### 4. Start the Streamlit Frontend
In a separate terminal:
```bash
streamlit run frontend/app.py
```

## Project Structure

```text
.
├── dvc.yaml                           # Four-stage DVC pipeline definition
├── dvc.lock                           # Locked DVC stage dependency and output hashes
├── params.yaml                        # Split, CV, LightGBM, and GridSearchCV parameters
├── requirements.txt                   # Python dependencies
├── data/
│   ├── raw/                           # Raw match pickle files
│   ├── processed/                     # Cleaned ball-by-ball dataset (dataset_level2.pkl)
│   └── interim/                       # Feature-ready dataset (dataset_level3_feature_ready.pkl)
├── src/
│   ├── data/
│   │   └── Data_Preprocessing.py      # Match filtering and delivery extraction
│   ├── features/
│   │   └── Feature_Engineering.py     # Cricket state and interaction feature generation
│   ├── models/
│   │   ├── _training_utils.py         # Leakage-free splitting, CV, MLflow, and evaluation helpers
│   │   ├── Training_Model.py          # Tuned LightGBM training and artifact promotion
│   │   ├── register_model.py          # MLflow Model Registry registration and stage transition
│   │   ├── compare_models.py          # Multi-model benchmarking and leaderboard generation
│   │   ├── LightGBM.py                # LightGBM benchmark specification
│   │   ├── Ridge.py                   # Ridge regression benchmark specification
│   │   ├── Hist_Gradient_Boosting.py  # HistGradientBoosting benchmark specification
│   │   ├── CatBoost.py                # CatBoost benchmark specification
│   │   ├── SVR.py                     # Support Vector Regression benchmark specification
│   │   ├── XGBoost.py                 # XGBoost benchmark specification
│   │   ├── Random_Forest.py           # Random Forest benchmark specification
│   │   └── KNN.py                     # K-Nearest Neighbors benchmark specification
│   └── visualization/
│       └── Pipeline Structure.jpeg    # Pipeline architecture diagram
├── fast_api/
│   ├── main.py                        # FastAPI prediction service
│   └── README.md                      # API usage documentation
├── frontend/
│   └── app.py                         # Streamlit interactive web interface
├── model/                             # Serialized scikit-learn pipeline artifacts (.pkl)
├── reports/
│   ├── model_comparison.csv           # Ranked baseline model comparison metrics
│   ├── model_comparison.json          # Structured comparison leaderboard and winner metadata
│   ├── *_metrics.json                 # Per-model evaluation metrics
│   ├── *_best_params.json             # Per-model tuned hyperparameters
│   ├── lightgbm_top_trials.json       # Top cross-validation trials for tuned LightGBM
│   └── figures/
│       └── model_comparison.png       # Visual comparison of benchmarked models
└── notebooks/                         # Exploratory analysis notebooks
```
