from sklearn.ensemble import RandomForestRegressor

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return model configuration for Random Forest regression."""
    return {
        "model_name": "random_forest",
        "estimator": RandomForestRegressor(random_state=1, n_jobs=1),
        # "param_grid": {
        #     "n_estimators": [200, 300],
        #     "max_depth": [10, 18, None],
        #     "min_samples_leaf": [2, 5],
        #     "max_features": ["sqrt", 1.0],
        # },
        "param_grid": {},
        "scale_numeric": False,
    }


if __name__ == "__main__":
    train_model(**get_model_spec())
