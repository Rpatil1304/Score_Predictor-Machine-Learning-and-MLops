import argparse
import os
import shutil

import yaml
from lightgbm import LGBMRegressor

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return model configuration for tuned LightGBM regression from params.yaml."""
    with open("params.yaml", "r") as file:
        params_config = yaml.safe_load(file)

    train_params = params_config["train"]
    model_params = params_config["model"]
    param_dist_config = params_config["param_dist"]

    return {
        "model_name": "lightgbm",
        "estimator": LGBMRegressor(
            objective=model_params["objective"],
            random_state=model_params["random_state"],
            verbosity=model_params["verbosity"],
            n_jobs=model_params["n_jobs"],
        ),
        "param_grid": param_dist_config,
        "scale_numeric": False,
        "n_iter": train_params.get("n_iter"),
        "notes": "Main LightGBM pipeline tuned via RandomizedSearchCV/GridSearchCV from params.yaml.",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and tune the main LightGBM T20 score predictor.")
    parser.add_argument(
        "--dagshub",
        action="store_true",
        help="Enable remote DagsHub MLflow tracking and authentication.",
    )
    return parser.parse_args()


def main() -> None:
    """Train tuned LightGBM pipeline and promote artifacts to standard default paths."""
    args = parse_args()
    train_model(**get_model_spec(), use_dagshub=args.dagshub)

    artifact_copies = [
        (os.path.join("model", "lightgbm_pipe.pkl"), os.path.join("model", "pipe.pkl")),
        (os.path.join("reports", "lightgbm_best_params.json"), os.path.join("reports", "best_params.json")),
        (os.path.join("reports", "lightgbm_metrics.json"), os.path.join("reports", "metrics.json")),
    ]
    for src_path, dst_path in artifact_copies:
        if os.path.exists(src_path):
            shutil.copy2(src_path, dst_path)


if __name__ == "__main__":
    main()
