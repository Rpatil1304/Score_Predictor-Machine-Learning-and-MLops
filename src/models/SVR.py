from sklearn.svm import SVR

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return model configuration for Support Vector Regression."""
    return {
        "model_name": "svr",
        "estimator": SVR(),
        # "param_grid": {
        #     "kernel": ["rbf", "linear"],
        #     "C": [1, 10, 50],
        #     "epsilon": [0.5, 1.0],
        #     "gamma": ["scale"],
        # },
        "param_grid": {},
        "scale_numeric": True,
        "max_train_rows": 10000,
        "notes": "Baseline SVR trained on grouped 10k-row match subsample for O(n^2) tractability; evaluated on full test set.",
    }


if __name__ == "__main__":
    train_model(**get_model_spec())
