"""
MLflow Model Registration Script

Registers the winning (or explicitly selected) regression pipeline in the MLflow
Model Registry using the same local or DagsHub tracking backend as training.
"""

import argparse
import json
import os
import pickle
from typing import Any

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

try:
    from ._training_utils import init_mlflow
except ImportError:
    from _training_utils import init_mlflow


def resolve_selected_model(
    algorithm_name: str | None = None,
    comparison_path: str = "reports/model_comparison.json",
) -> tuple[str, str, str, str]:
    """Resolve model artifacts from CLI selection, comparison leaderboard, or fallback pipe."""
    if algorithm_name is None and os.path.exists(comparison_path):
        with open(comparison_path, "r") as file:
            comparison = json.load(file)
        algorithm_name = comparison.get("winner")

    if algorithm_name:
        model_path = os.path.join("model", f"{algorithm_name}_pipe.pkl")
        params_path = os.path.join("reports", f"{algorithm_name}_best_params.json")
        metrics_path = os.path.join("reports", f"{algorithm_name}_metrics.json")
        return algorithm_name, model_path, params_path, metrics_path

    return "lightgbm", os.path.join("model", "pipe.pkl"), os.path.join("reports", "best_params.json"), os.path.join("reports", "metrics.json")


def get_best_run(experiment_name: str = "Tracker", metric: str = "test_r2"):
    """Return the best run from an MLflow experiment based on the given metric."""
    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        raise ValueError(f"Experiment '{experiment_name}' not found.")

    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string="tags.mlflow.parentRunId = ''",
        order_by=[f"metrics.{metric} DESC"],
        max_results=10,
    )
    if not runs:
        runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string="",
            order_by=[f"metrics.{metric} DESC"],
            max_results=10,
        )
    if not runs:
        raise ValueError(f"No runs found in experiment '{experiment_name}'.")

    best_run = runs[0]
    for run in runs:
        try:
            artifacts = client.list_artifacts(run.info.run_id)
            if any(artifact.path == "best_model" for artifact in artifacts):
                best_run = run
                break
        except Exception:
            continue

    print("Best Run Found:")
    print(f"   Run ID: {best_run.info.run_id}")
    print(f"   Run Name: {best_run.data.tags.get('mlflow.runName', 'N/A')}")
    print(f"   {metric}: {best_run.data.metrics.get(metric, 'N/A')}")
    return best_run


def register_best_model(
    registered_name: str = "T20-Score-Predictor",
    experiment_name: str = "Tracker",
    metric: str = "test_r2",
    algorithm_name: str | None = None,
    use_dagshub: bool = False,
) -> Any:
    """Log and register the selected full scikit-learn pipeline in MLflow."""
    init_mlflow(experiment_name=experiment_name, use_dagshub=use_dagshub)
    client = MlflowClient()

    selected_algo, model_path, params_path, metrics_path = resolve_selected_model(
        algorithm_name=algorithm_name
    )

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")

    print(f"\nLoading Model ({selected_algo}) from: {model_path}")
    with open(model_path, "rb") as file:
        pipeline = pickle.load(file)

    best_params: dict[str, Any] = {}
    if os.path.exists(params_path):
        with open(params_path, "r") as file:
            best_params = json.load(file)

    metrics_data: dict[str, Any] = {}
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as file:
            metrics_data = json.load(file)
    else:
        try:
            best_run = get_best_run(experiment_name, metric)
            metrics_data = best_run.data.metrics
        except Exception as exc:
            print(f"Warning: Could not fetch MLflow run metrics ({exc}).")

    test_r2 = float(metrics_data.get("test_r2", 0.0))
    test_mae = float(metrics_data.get("test_mae", 0.0))
    test_rmse = float(metrics_data.get("test_rmse", 0.0))
    best_cv_r2 = float(metrics_data.get("best_cv_r2", 0.0))

    estimator = (
        pipeline.named_steps["model"]
        if hasattr(pipeline, "named_steps") and "model" in pipeline.named_steps
        else pipeline
    )
    estimator_name = type(estimator).__name__

    print("Registering Model...")
    print(f"Registered Name: {registered_name} | Algorithm: {selected_algo} ({estimator_name})")

    with mlflow.start_run(run_name=f"Model_Registration_{selected_algo}") as run:
        if best_params:
            mlflow.log_params(best_params)
        mlflow.log_param("selected_algorithm", selected_algo)
        mlflow.log_param("estimator_class", estimator_name)

        mlflow.log_metrics(
            {
                "test_r2": test_r2,
                "test_mae": test_mae,
                "test_rmse": test_rmse,
                "best_cv_r2": best_cv_r2,
            }
        )

        try:
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                name="model",
                registered_model_name=registered_name,
                serialization_format="cloudpickle",
            )
        except Exception:
            mlflow.sklearn.log_model(
                sk_model=pipeline,
                artifact_path="model",
                registered_model_name=registered_name,
                serialization_format="cloudpickle",
            )
        model_uri = f"runs:/{run.info.run_id}/model"

    print("\nModel Registered Successfully!")
    print(f"   Name: {registered_name}")
    print(f"   Model URI: {model_uri}")

    try:
        registered_versions = client.search_model_versions(f"name='{registered_name}'")
        if registered_versions:
            latest_version = max(registered_versions, key=lambda v: int(v.version))
            client.update_model_version(
                name=registered_name,
                version=latest_version.version,
                description=(
                    f"{estimator_name} ({selected_algo}) pipeline for T20 cricket score prediction. "
                    f"Test R2: {test_r2:.4f}, Test MAE: {test_mae:.4f}, Test RMSE: {test_rmse:.4f}"
                ),
            )
            client.set_model_version_tag(
                name=registered_name,
                version=latest_version.version,
                key="model_type",
                value=estimator_name,
            )
            client.set_model_version_tag(
                name=registered_name,
                version=latest_version.version,
                key="algorithm",
                value=selected_algo,
            )
            client.set_model_version_tag(
                name=registered_name,
                version=latest_version.version,
                key="task",
                value="regression",
            )
            print(f"   Version: {latest_version.version}")
            return latest_version
    except Exception as exc:
        print(f"Warning: Could not update model metadata: {exc}")

    return None


def transition_model_stage(
    model_name: str = "T20-Score-Predictor",
    version: str | None = None,
    stage: str = "Staging",
) -> None:
    """Transition a registered model version to the target MLflow stage."""
    client = MlflowClient()
    if version is None:
        latest_versions = client.get_latest_versions(model_name, stages=["None"])
        if not latest_versions:
            raise ValueError(f"No versions found for model '{model_name}'")
        version = latest_versions[0].version

    print(f"\nTransitioning Model to {stage}...")
    print(f"   Model: {model_name}")
    print(f"   Version: {version}")

    client.transition_model_version_stage(
        name=model_name,
        version=version,
        stage=stage,
        archive_existing_versions=True,
    )
    print(f"Model transitioned to {stage} successfully!")


def load_registered_model(
    model_name: str = "T20-Score-Predictor",
    stage: str = "Production",
) -> Any:
    """Load a registered scikit-learn pipeline from the MLflow Model Registry."""
    model_uri = f"models:/{model_name}/{stage}"
    print(f"\nLoading Model from {model_uri}...")
    model = mlflow.sklearn.load_model(model_uri)
    print(f"Model loaded successfully from {stage}!")
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Register the winning T20 Score Predictor pipeline in MLflow.")
    parser.add_argument(
        "--model",
        default=None,
        help="Algorithm key to register (defaults to winner in reports/model_comparison.json).",
    )
    parser.add_argument(
        "--registered-name",
        default="T20-Score-Predictor",
        help="Registered model name in MLflow Model Registry.",
    )
    parser.add_argument(
        "--experiment",
        default="Tracker",
        help="MLflow experiment name.",
    )
    parser.add_argument(
        "--dagshub",
        action="store_true",
        help="Use DagsHub MLflow tracking instead of local ./mlruns.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    print("=" * 60)
    print("MLflow Model Registration Pipeline")
    print("=" * 60)

    registered_model = register_best_model(
        registered_name=args.registered_name,
        experiment_name=args.experiment,
        algorithm_name=args.model,
        use_dagshub=args.dagshub,
    )

    if registered_model is None:
        print("\nChecking for latest registered version...")
        client = MlflowClient()
        try:
            latest_versions = client.search_model_versions(f"name='{args.registered_name}'")
            if latest_versions:
                registered_model = max(latest_versions, key=lambda v: int(v.version))
        except Exception as exc:
            print(f"Warning: Could not query model versions ({exc}).")

    if registered_model is not None:
        transition_model_stage(
            model_name=args.registered_name,
            version=registered_model.version,
            stage="Staging",
        )
        print("\n" + "=" * 60)
        print("Model Registration Complete!")
        print("=" * 60)
        print("\nModel Summary:")
        print(f"  * Model Name: {args.registered_name}")
        print(f"  * Version: {registered_model.version}")
        print("  * Current Stage: Staging")
    else:
        print("\nWarning: Could not transition model - version info unavailable.")
