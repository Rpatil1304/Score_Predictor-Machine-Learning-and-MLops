import argparse
import json
import os
from typing import Callable

import pandas as pd

try:
    from .CatBoost import get_model_spec as catboost_spec
    from .Hist_Gradient_Boosting import get_model_spec as hist_gb_spec
    from .KNN import get_model_spec as knn_spec
    from .LightGBM import get_model_spec as lightgbm_spec
    from .Random_Forest import get_model_spec as random_forest_spec
    from .Ridge import get_model_spec as ridge_spec
    from .SVR import get_model_spec as svr_spec
    from .XGBoost import get_model_spec as xgboost_spec
    from ._training_utils import train_model
except ImportError:
    from CatBoost import get_model_spec as catboost_spec
    from Hist_Gradient_Boosting import get_model_spec as hist_gb_spec
    from KNN import get_model_spec as knn_spec
    from LightGBM import get_model_spec as lightgbm_spec
    from Random_Forest import get_model_spec as random_forest_spec
    from Ridge import get_model_spec as ridge_spec
    from SVR import get_model_spec as svr_spec
    from XGBoost import get_model_spec as xgboost_spec
    from _training_utils import train_model

MODEL_REGISTRY: dict[str, Callable[[], dict]] = {
    "ridge": ridge_spec,
    "knn": knn_spec,
    "svr": svr_spec,
    "random_forest": random_forest_spec,
    "hist_gradient_boosting": hist_gb_spec,
    "lightgbm": lightgbm_spec,
    "catboost": catboost_spec,
    "xgboost": xgboost_spec,
}

REQUIRED_METRIC_KEYS = {"model", "best_cv_r2", "test_r2", "test_mae", "test_rmse"}


def load_existing_metrics(reports_dir: str = "reports") -> dict[str, dict]:
    """Load complete per-model metrics files from previous runs."""
    existing: dict[str, dict] = {}
    for model_name in MODEL_REGISTRY:
        metrics_path = os.path.join(reports_dir, f"{model_name}_metrics.json")
        if not os.path.exists(metrics_path):
            continue
        try:
            with open(metrics_path, "r") as file:
                data = json.load(file)
            if isinstance(data, dict) and REQUIRED_METRIC_KEYS.issubset(data.keys()):
                existing[model_name] = data
        except (OSError, json.JSONDecodeError):
            continue
    return existing


def save_comparison_reports(results: list[dict], reports_dir: str = "reports") -> pd.DataFrame:
    """Sort benchmark results and persist CSV/JSON comparison reports."""
    os.makedirs(reports_dir, exist_ok=True)
    df = pd.DataFrame(results).sort_values(
        by=["test_r2", "test_mae"],
        ascending=[False, True],
    ).reset_index(drop=True)
    df.insert(0, "rank", df.index + 1)

    csv_path = os.path.join(reports_dir, "model_comparison.csv")
    json_path = os.path.join(reports_dir, "model_comparison.json")
    df.to_csv(csv_path, index=False)

    payload = {
        "winner": df.iloc[0]["model"] if not df.empty else None,
        "selection_criterion": "Highest test_r2 (tie-breaker: lowest test_mae) on unseen-match GroupShuffleSplit",
        "models": df.to_dict(orient="records"),
    }
    with open(json_path, "w") as file:
        json.dump(payload, file, indent=4)

    return df


def run_benchmark(
    model_names: list[str],
    use_dagshub: bool = False,
    merge_existing: bool = True,
) -> pd.DataFrame:
    """Run all requested models on the same split and save a comparison leaderboard."""
    combined_results: dict[str, dict] = (
        load_existing_metrics() if merge_existing else {}
    )
    df_partial = pd.DataFrame()

    for name in model_names:
        if name not in MODEL_REGISTRY:
            raise ValueError(
                f"Unknown model '{name}'. Valid options: {list(MODEL_REGISTRY.keys())}"
            )
        spec = MODEL_REGISTRY[name]()
        metrics = train_model(**spec, use_dagshub=use_dagshub)
        combined_results[name] = metrics
        df_partial = save_comparison_reports(list(combined_results.values()))

    if df_partial.empty and combined_results:
        df_partial = save_comparison_reports(list(combined_results.values()))

    print("\n" + "=" * 88)
    print("MODEL COMPARISON LEADERBOARD (Sorted by Test R2)")
    print("=" * 88)
    display_cols = [
        "rank",
        "model",
        "best_cv_r2",
        "test_r2",
        "test_mae",
        "test_rmse",
        "fit_time_sec",
        "single_infer_ms",
        "model_size_mb",
    ]
    print(df_partial[display_cols].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 88)
    print(f"Best model on unseen matches: {df_partial.iloc[0]['model']}")
    print("Saved reports/model_comparison.csv and reports/model_comparison.json")
    return df_partial


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark regression algorithms for T20 score prediction.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_REGISTRY.keys()),
        help="Subset of model names to run (default: all models).",
    )
    parser.add_argument(
        "--dagshub",
        action="store_true",
        help="Enable remote DagsHub MLflow logging instead of local ./mlruns.",
    )
    parser.add_argument(
        "--no-merge",
        action="store_true",
        help="Do not merge existing reports/*_metrics.json entries into the leaderboard.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_benchmark(
        model_names=args.models,
        use_dagshub=args.dagshub,
        merge_existing=not args.no_merge,
    )
