from sklearn.ensemble import HistGradientBoostingRegressor

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return model configuration for HistGradientBoosting regression."""
    return {
        "model_name": "hist_gradient_boosting",
        "estimator": HistGradientBoostingRegressor(random_state=1),
        # "param_grid": {
        #     "max_iter": [100, 300],
        #     "learning_rate": [0.05, 0.1],
        #     "max_leaf_nodes": [15, 31],
        #     "max_depth": [None, 10],
        #     "l2_regularization": [0, 1],
        # },
        "param_grid": {},
        "scale_numeric": False,
    }


if __name__ == "__main__":
    train_model(**get_model_spec())
