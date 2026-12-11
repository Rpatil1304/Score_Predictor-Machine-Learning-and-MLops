from sklearn.neighbors import KNeighborsRegressor

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return model configuration for KNN regression."""
    return {
        "model_name": "knn",
        "estimator": KNeighborsRegressor(),
        # "param_grid": {
        #     "n_neighbors": [5, 11, 21],
        #     "weights": ["uniform", "distance"],
        #     "p": [1, 2],
        # },
        "param_grid": {},
        "scale_numeric": True,
    }


if __name__ == "__main__":
    train_model(**get_model_spec())
