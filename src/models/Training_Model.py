import pandas as pd

import pickle
import json
import os

import yaml

from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error

from xgboost import XGBRegressor


import mlflow
import mlflow.sklearn
import mlflow.xgboost
import dagshub


# DAGSHUB + MLFLOW SETUP

dagshub.init(
    repo_owner="Rohitpatil1304",
    repo_name="Score_Predictor-Machine-Learning-and-MLops-",
    mlflow=True
)

mlflow.set_tracking_uri(
    "https://dagshub.com/Rohitpatil1304/Score_Predictor-Machine-Learning-and-MLops-.mlflow"
)

mlflow.set_experiment("Tracker")



# LOAD PARAMS

with open("params.yaml", "r") as f:
    params_config = yaml.safe_load(f)

train_params = params_config["train"]
model_params = params_config["model"]
param_dist_config = params_config["param_dist"]



# LOAD DATA

df = pd.read_pickle("data/interim/dataset_level3_feature_ready.pkl")

df.drop(columns=["city"], inplace=True)



X = df.drop(columns=["runs_x"])
y = df["runs_x"]

categorical_features = ["batting_team", "bowling_team"]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "cat",
            OneHotEncoder(drop="first", handle_unknown="ignore"),
            categorical_features,
        )
    ],
    remainder="passthrough"
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=train_params["test_size"],
    random_state=train_params["random_state"]
)



# PIPELINE

pipe = Pipeline(steps=[
    ("preprocessor", preprocessor),

    ("model", XGBRegressor(
        objective=model_params["objective"],
        random_state=model_params["random_state"],
        eval_metric=model_params["eval_metric"],
        tree_method=model_params["tree_method"]
    ))
])



# ALL PARAMETER COMBINATIONS

# GRID SEARCH CV

param_grid = {
    f"model__{key}": value
    for key, value in param_dist_config.items()
}

total_trials = 1
for values in param_grid.values():
    total_trials *= len(values)

print(f"Total parameter combinations: {total_trials}")


# TRAINING + MLFLOW

with mlflow.start_run(run_name="GridSearchCV"):

    mlflow.log_param("model", "XGBRegressor")
    mlflow.log_param("search_type", "GridSearchCV")
    mlflow.log_param("cv_folds", 5)
    mlflow.log_param("total_trials", total_trials)

    grid = GridSearchCV(
        estimator=pipe,
        param_grid=param_grid,
        scoring="r2",
        cv=5,
        n_jobs=-1,
        verbose=2,
        return_train_score=True,
        refit= True 
    )

    # Train
    grid.fit(X_train, y_train)

    # Best model
    best_model = grid.best_estimator_
    best_params = grid.best_params_
    best_cv_r2 = grid.best_score_

    # Test Prediction
    y_test_pred = best_model.predict(X_test)

    test_r2 = r2_score(y_test, y_test_pred)
    test_mae = mean_absolute_error(y_test, y_test_pred)

    # Log Metrics
    mlflow.log_metric("best_cv_r2", best_cv_r2)
    mlflow.log_metric("test_r2", test_r2)
    mlflow.log_metric("test_mae", test_mae)

    # Log Parameters
    mlflow.log_params(best_params)

    # Log Model
    mlflow.xgboost.log_model(
    xgb_model=best_model.named_steps["model"],
    name="best_model"
)

    # Save Model
    os.makedirs("model", exist_ok=True)

    with open("model/pipe.pkl", "wb") as f:
        pickle.dump(best_model, f)

    # Save Best Parameters
    os.makedirs("reports", exist_ok=True)

    with open("reports/best_params.json", "w") as f:
        json.dump(best_params, f, indent=4)

    # Save Metrics
    metrics = {
        "best_cv_r2": float(best_cv_r2),
        "test_r2": float(test_r2),
        "test_mae": float(test_mae)
    }

    with open("reports/metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)
        
    print("\n==========================")
    print("GRID SEARCH COMPLETE")
    print("==========================")
    print(f"Best CV R2   : {best_cv_r2:.4f}")
    print(f"Test R2      : {test_r2:.4f}")
    print(f"Test MAE     : {test_mae:.4f}")
    print("Best Params:")
    print(best_params)
    print("==========================")