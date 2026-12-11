from lightgbm import LGBMRegressor

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return model configuration for LightGBM regression."""
    return {
        "model_name": "lightgbm",
        "estimator": LGBMRegressor(
            random_state=1,
            verbosity=-1,
            n_jobs=2,
        ),
        "param_grid": {
            "n_estimators": [300, 500],
            "learning_rate": [0.01, 0.1],
            "max_depth": [-1],
            "num_leaves": [15, 31],
            "colsample_bytree": [0.8],
        },
        "scale_numeric": False,
    }


if __name__ == "__main__":
    train_model(**get_model_spec())
