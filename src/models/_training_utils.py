import json
import os
import pickle
import time
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import yaml
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    GridSearchCV,
    GroupKFold,
    GroupShuffleSplit,
    RandomizedSearchCV,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

CATEGORICAL_FEATURES = ["batting_team", "bowling_team"]
NUMERIC_FEATURES = [
    "current_score",
    "balls_left",
    "wickets_left",
    "crr",
    "last_five",
    "balls_bowled_feat",
    "innings_progress",
    "wickets_lost",
    "last_five_rpo",
    "momentum_diff",
    "run_rate_ratio",
    "expected_remaining_crr",
    "expected_remaining_last5",
    "projected_crr_score",
    "projected_last5_score",
    "wickets_x_balls_left",
    "balls_per_wicket_left",
    "is_death_overs",
    "runs_per_wicket",
]
ALL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def init_mlflow(experiment_name: str = "Tracker", use_dagshub: bool = False) -> str:
    """Configure MLflow tracking, falling back to local storage when offline."""
    if use_dagshub or os.environ.get("USE_DAGSHUB") == "1":
        try:
            import dagshub

            dagshub.init(
                repo_owner="Rohitpatil1304",
                repo_name="Score_Predictor-Machine-Learning-and-MLops-",
                mlflow=True,
            )
            mlflow.set_tracking_uri(
                "https://dagshub.com/Rohitpatil1304/Score_Predictor-Machine-Learning-and-MLops-.mlflow"
            )
            mlflow.set_experiment(experiment_name)
            return "dagshub"
        except Exception as exc:
            print(f"Warning: DagsHub MLflow init failed ({exc}); using local ./mlruns.")

    os.makedirs("mlruns", exist_ok=True)
    local_uri = "sqlite:///mlruns/mlflow.db"
    mlflow.set_tracking_uri(local_uri)
    mlflow.set_experiment(experiment_name)
    return local_uri


def load_dataset_and_split(
    test_size: float,
    random_state: int,
    data_path: str = "data/interim/dataset_level3_feature_ready.pkl",
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.Series,
    pd.Series,
    pd.Series | None,
    pd.Series | None,
    str,
]:
    """Load feature dataset and split by match_id when available to prevent leakage."""
    df = pd.read_pickle(data_path)
    if "balls_bowled_feat" not in df.columns:
        df["balls_bowled_feat"] = 120 - df["balls_left"]
    if "innings_progress" not in df.columns:
        df["innings_progress"] = df["balls_bowled_feat"] / 120.0
    if "wickets_lost" not in df.columns:
        df["wickets_lost"] = 10 - df["wickets_left"]
    if "last_five_rpo" not in df.columns:
        df["last_five_rpo"] = df["last_five"] / 5.0
    if "momentum_diff" not in df.columns:
        df["momentum_diff"] = df["last_five_rpo"] - df["crr"]
    if "run_rate_ratio" not in df.columns:
        df["run_rate_ratio"] = np.where(df["crr"] > 0, df["last_five_rpo"] / df["crr"], 1.0)
    if "expected_remaining_crr" not in df.columns:
        df["expected_remaining_crr"] = df["crr"] * (df["balls_left"] / 6.0)
    if "expected_remaining_last5" not in df.columns:
        df["expected_remaining_last5"] = df["last_five_rpo"] * (df["balls_left"] / 6.0)
    if "projected_crr_score" not in df.columns:
        df["projected_crr_score"] = df["current_score"] + df["expected_remaining_crr"]
    if "projected_last5_score" not in df.columns:
        df["projected_last5_score"] = df["current_score"] + df["expected_remaining_last5"]
    if "wickets_x_balls_left" not in df.columns:
        df["wickets_x_balls_left"] = df["wickets_left"] * df["balls_left"]
    if "balls_per_wicket_left" not in df.columns:
        df["balls_per_wicket_left"] = df["balls_left"] / np.maximum(1, df["wickets_left"])
    if "is_death_overs" not in df.columns:
        df["is_death_overs"] = (df["balls_left"] <= 30).astype(int)
    if "runs_per_wicket" not in df.columns:
        df["runs_per_wicket"] = df["current_score"] / np.maximum(1, df["wickets_lost"])

    X = df[ALL_FEATURES].copy()
    y = df["runs_x"].copy()

    if "match_id" in df.columns:
        groups = df["match_id"]
        splitter = GroupShuffleSplit(
            n_splits=1,
            test_size=test_size,
            random_state=random_state,
        )
        train_idx, test_idx = next(splitter.split(X, y, groups=groups))
        return (
            X.iloc[train_idx].reset_index(drop=True),
            X.iloc[test_idx].reset_index(drop=True),
            y.iloc[train_idx].reset_index(drop=True),
            y.iloc[test_idx].reset_index(drop=True),
            groups.iloc[train_idx].reset_index(drop=True),
            groups.iloc[test_idx].reset_index(drop=True),
            "group_match_id",
        )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
    )
    return (
        X_train.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_test.reset_index(drop=True),
        None,
        None,
        "random_row",
    )


def _subsample_by_group(
    X: pd.DataFrame,
    y: pd.Series,
    groups: pd.Series | None,
    max_rows: int,
    random_state: int,
) -> tuple[pd.DataFrame, pd.Series, pd.Series | None]:
    """Subsample training rows while keeping whole matches intact."""
    if len(X) <= max_rows:
        return X, y, groups

    rng = np.random.default_rng(random_state)
    if groups is None:
        idx = np.sort(rng.choice(len(X), size=max_rows, replace=False))
        return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True), None

    unique_groups = groups.unique()
    rng.shuffle(unique_groups)
    selected_groups = []
    running_rows = 0
    group_counts = groups.value_counts().to_dict()
    for gid in unique_groups:
        selected_groups.append(gid)
        running_rows += group_counts[gid]
        if running_rows >= max_rows:
            break

    mask = groups.isin(selected_groups)
    return (
        X.loc[mask].reset_index(drop=True),
        y.loc[mask].reset_index(drop=True),
        groups.loc[mask].reset_index(drop=True),
    )


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Build column transformer with one-hot teams and optional numeric scaling."""
    numeric_transformer: Any = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                CATEGORICAL_FEATURES,
            ),
            ("num", numeric_transformer, NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def _measure_single_latency_ms(
    model: Pipeline,
    X_sample: pd.DataFrame,
    n_repeats: int = 100,
) -> float:
    """Measure average single-row inference latency in milliseconds."""
    row = X_sample.iloc[[0]]
    model.predict(row)  # warm-up
    start = time.perf_counter()
    for _ in range(n_repeats):
        model.predict(row)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    return elapsed_ms / n_repeats


def _log_sklearn_model(model: Pipeline, model_path: str, artifact_name: str = "best_model") -> None:
    """Log pipeline to MLflow with fallback for remote MLflow 2.x servers (e.g., DagsHub)."""
    try:
        mlflow.sklearn.log_model(
            model,
            name=artifact_name,
            serialization_format="cloudpickle",
        )
    except Exception:
        try:
            mlflow.sklearn.log_model(
                model,
                artifact_path=artifact_name,
                serialization_format="cloudpickle",
            )
        except Exception as exc:
            print(f"Warning: mlflow.sklearn.log_model failed ({exc}); logging .pkl artifact.")
            if os.path.exists(model_path):
                mlflow.log_artifact(model_path, artifact_path=artifact_name)


def train_model(
    model_name: str,
    estimator: Any,
    param_grid: dict[str, list[Any]],
    scale_numeric: bool = False,
    max_train_rows: int | None = None,
    notes: str = "",
    use_dagshub: bool = False,
    save_predictions: bool = True,
    n_iter: int | None = None,
) -> dict[str, Any]:
    """Train, tune, evaluate, log, and serialize one regression pipeline."""
    init_mlflow(experiment_name="Tracker", use_dagshub=use_dagshub)

    with open("params.yaml", "r") as file:
        train_params = yaml.safe_load(file)["train"]

    (
        X_train,
        X_test,
        y_train,
        y_test,
        groups_train,
        groups_test,
        split_mode,
    ) = load_dataset_and_split(
        test_size=train_params["test_size"],
        random_state=train_params["random_state"],
    )

    if max_train_rows is not None and len(X_train) > max_train_rows:
        X_train, y_train, groups_train = _subsample_by_group(
            X_train,
            y_train,
            groups_train,
            max_rows=max_train_rows,
            random_state=train_params["random_state"],
        )

    cv: Any = (
        GroupKFold(n_splits=train_params["cv_folds"])
        if groups_train is not None
        else train_params["cv_folds"]
    )

    pipe = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("model", estimator),
        ]
    )
    prefixed_grid = {f"model__{key}": value for key, value in param_grid.items()}
    is_baseline = len(prefixed_grid) == 0
    total_combos = 1
    for values in prefixed_grid.values():
        total_combos *= len(values)
    use_randomized = (not is_baseline) and (n_iter is not None) and (total_combos > n_iter)
    total_trials = n_iter if use_randomized else total_combos
    search_type = (
        "BaselineFit"
        if is_baseline
        else ("RandomizedSearchCV" if use_randomized else "GridSearchCV")
    )

    print(
        f"\nTraining {model_name} | mode={search_type} | split={split_mode} | "
        f"train_rows={len(X_train)} | test_rows={len(X_test)} | "
        f"scale_numeric={scale_numeric} | trials={total_trials}"
    )

    with mlflow.start_run(run_name=f"{model_name}_{search_type}"):
        mlflow.log_params(
            {
                "model": model_name,
                # "search_type": "GridSearchCV",
                "search_type": search_type,
                "cv_folds": 0 if is_baseline else train_params["cv_folds"],
                "total_trials": total_trials,
                "split_mode": split_mode,
                "scale_numeric": scale_numeric,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
            }
        )

        if is_baseline:
            fit_start = time.perf_counter()
            pipe.fit(X_train, y_train)
            fit_time_sec = time.perf_counter() - fit_start
            best_model = pipe
            best_params: dict[str, Any] = {}
            best_cv_r2 = 0.0
            best_cv_r2_std = 0.0
            top_trials: list[dict[str, Any]] = []
        else:
            if use_randomized:
                search = RandomizedSearchCV(
                    estimator=pipe,
                    param_distributions=prefixed_grid,
                    n_iter=n_iter,
                    scoring="r2",
                    cv=cv,
                    n_jobs=4,
                    verbose=1,
                    random_state=train_params["random_state"],
                    return_train_score=True,
                    refit=True,
                )
            else:
                search = GridSearchCV(
                    estimator=pipe,
                    param_grid=prefixed_grid,
                    scoring="r2",
                    cv=cv,
                    # n_jobs=-1,
                    n_jobs=4,
                    verbose=1,
                    return_train_score=True,
                    refit=True,
                )

            fit_start = time.perf_counter()
            if groups_train is not None:
                search.fit(X_train, y_train, groups=groups_train)
            else:
                search.fit(X_train, y_train)
            fit_time_sec = time.perf_counter() - fit_start

            best_model = search.best_estimator_
            best_params = search.best_params_
            best_cv_r2 = float(search.best_score_)
            best_cv_r2_std = float(search.cv_results_["std_test_score"][search.best_index_])

            cv_results = search.cv_results_
            ranked_indices = np.argsort(cv_results["rank_test_score"])[:5]
            top_trials = [
                {
                    "rank": int(cv_results["rank_test_score"][idx]),
                    "mean_cv_r2": float(cv_results["mean_test_score"][idx]),
                    "std_cv_r2": float(cv_results["std_test_score"][idx]),
                    "mean_train_r2": float(cv_results["mean_train_score"][idx]),
                    "params": cv_results["params"][idx],
                }
                for idx in ranked_indices
            ]

        y_train_pred = best_model.predict(X_train)

        batch_start = time.perf_counter()
        y_test_pred = best_model.predict(X_test)
        batch_infer_ms = (time.perf_counter() - batch_start) * 1000.0
        single_infer_ms = _measure_single_latency_ms(best_model, X_test)

        train_r2 = float(r2_score(y_train, y_train_pred))
        train_mae = float(mean_absolute_error(y_train, y_train_pred))
        train_rmse = float(root_mean_squared_error(y_train, y_train_pred))

        test_r2 = float(r2_score(y_test, y_test_pred))
        test_mae = float(mean_absolute_error(y_test, y_test_pred))
        test_rmse = float(root_mean_squared_error(y_test, y_test_pred))

        model_dir = "model"
        reports_dir = "reports"
        os.makedirs(model_dir, exist_ok=True)
        os.makedirs(reports_dir, exist_ok=True)

        model_path = os.path.join(model_dir, f"{model_name}_pipe.pkl")
        with open(model_path, "wb") as file:
            pickle.dump(best_model, file)
        model_size_mb = os.path.getsize(model_path) / (1024 * 1024)

        metrics = {
            "model": model_name,
            "split_mode": split_mode,
            "scale_numeric": scale_numeric,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "best_cv_r2": best_cv_r2,
            "best_cv_r2_std": best_cv_r2_std,
            "train_r2": train_r2,
            "train_mae": train_mae,
            "train_rmse": train_rmse,
            "test_r2": test_r2,
            "test_mae": test_mae,
            "test_rmse": test_rmse,
            "fit_time_sec": float(fit_time_sec),
            "batch_infer_ms": float(batch_infer_ms),
            "single_infer_ms": float(single_infer_ms),
            "model_size_mb": float(model_size_mb),
            "notes": notes,
        }

        mlflow.log_metrics(
            {
                "best_cv_r2": best_cv_r2,
                "best_cv_r2_std": best_cv_r2_std,
                "train_r2": train_r2,
                "train_mae": train_mae,
                "train_rmse": train_rmse,
                "test_r2": test_r2,
                "test_mae": test_mae,
                "test_rmse": test_rmse,
                "fit_time_sec": fit_time_sec,
                "single_infer_ms": single_infer_ms,
                "model_size_mb": model_size_mb,
            }
        )
        # mlflow.log_params(grid.best_params_)
        if best_params:
            mlflow.log_params(best_params)
        _log_sklearn_model(best_model, model_path=model_path, artifact_name="best_model")

    with open(
        os.path.join(reports_dir, f"{model_name}_best_params.json"), "w"
    ) as file:
        # json.dump(grid.best_params_, file, indent=4)
        json.dump(best_params, file, indent=4)

    with open(os.path.join(reports_dir, f"{model_name}_metrics.json"), "w") as file:
        json.dump(metrics, file, indent=4)

    if top_trials:
        with open(os.path.join(reports_dir, f"{model_name}_top_trials.json"), "w") as file:
            json.dump(top_trials, file, indent=4)
        print("\nTop hyperparameter combinations (by CV R2):")
        for trial in top_trials[:3]:
            print(
                f"  Rank {trial['rank']}: CV R2={trial['mean_cv_r2']:.4f} "
                f"(+/-{trial['std_cv_r2']:.4f}) | Train R2={trial['mean_train_r2']:.4f} | "
                f"Params={trial['params']}"
            )

    if save_predictions:
        preds_dir = os.path.join(reports_dir, "predictions")
        os.makedirs(preds_dir, exist_ok=True)
        preds_df = X_test.copy()
        if groups_test is not None:
            preds_df["match_id"] = groups_test.values
        preds_df["y_true"] = y_test.values
        preds_df["y_pred"] = y_test_pred
        preds_df.to_pickle(os.path.join(preds_dir, f"{model_name}_test_preds.pkl"))

    print(
        f"{model_name} complete | CV R2={best_cv_r2:.4f} (+/-{best_cv_r2_std:.4f}) | "
        f"Test R2={test_r2:.4f} | Test MAE={test_mae:.2f} | "
        f"Test RMSE={test_rmse:.2f} | Fit={fit_time_sec:.1f}s"
    )
    return metrics
