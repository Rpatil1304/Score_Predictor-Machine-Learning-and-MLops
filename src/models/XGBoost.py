from xgboost import XGBRegressor

try:
    from ._training_utils import train_model
except ImportError:
    from _training_utils import train_model


def get_model_spec() -> dict:
    """Return baseline model configuration for XGBoost regression."""
    return {
        "model_name": "xgboost",
        "estimator": XGBRegressor(
            objective="reg:squarederror",
            random_state=1,
            eval_metric="rmse",
            tree_method="hist",
            n_jobs=1,
        ),
        # "param_grid": {
        #     "n_estimators": [500, 1000],
        #     "learning_rate": [0.01, 0.1],
        #     "max_depth": [6, 8, 10],
        #     "subsample": [0.7],
        #     "colsample_bytree": [0.8],
        #     "reg_alpha": [0],
        #     "reg_lambda": [1],
        # },
        "param_grid": {},
        "scale_numeric": False,
    }


if __name__ == "__main__":
    train_model(**get_model_spec())
