from sklearn.linear_model import Ridge

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return model configuration for Ridge regression."""
    return {
        "model_name": "ridge",
        "estimator": Ridge(),
        # "param_grid": {
        #     "alpha": [0.01, 0.1, 1, 10, 100],
        #     "solver": ["auto", "lsqr"],
        # },
        "param_grid": {},
        "scale_numeric": True,
    }


if __name__ == "__main__":
    train_model(**get_model_spec())
