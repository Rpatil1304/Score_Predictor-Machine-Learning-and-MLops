from catboost import CatBoostRegressor

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return model configuration for CatBoost regression."""
    return {
        "model_name": "catboost",
        "estimator": CatBoostRegressor(
            random_seed=1,
            loss_function="RMSE",
            verbose=False,
            allow_writing_files=False,
            thread_count=1,
        ),
        # "param_grid": {
        #     "iterations": [500, 800],
        #     "learning_rate": [0.03, 0.05],
        #     "depth": [6],
        #     "l2_leaf_reg": [3, 10],
        # },
        "param_grid": {},
        "scale_numeric": False,
    }


if __name__ == "__main__":
    train_model(**get_model_spec())
