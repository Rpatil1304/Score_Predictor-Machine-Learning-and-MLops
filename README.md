# T20 Score Predictor

A machine learning project designed to estimate the final score of a T20 cricket innings using the live match state. The model uses current score, wickets left, remaining balls, run rate, and recent scoring momentum to predict the final total in a structured and explainable way.

## Project Overview

This project combines data engineering, feature extraction, machine learning, MLOps, and deployment into one end-to-end workflow. The system processes raw cricket match data, transforms it into match-state features, trains an XGBoost regressor, tracks experiments with MLflow, and exposes the model through a FastAPI backend with a Streamlit interface.

The solution is designed for cricket analytics and real-time decision support. It predicts the likely end-of-innings total based on the batters' current position and the match situation.

## Problem Statement

In a T20 match, the final total depends on multiple dynamic factors such as:

- current score
- wickets remaining
- balls left
- scoring rate
- recent overs performance

Traditional score estimation is often based on intuition. This project creates a data-driven model that translates the live match context into a more objective prediction of the end score.

## Key Features

- Predicts the final total for an ongoing T20 innings.
- Uses team-level context and current match state as inputs.
- Computes key features such as run rate, balls left, wickets left, and recent scoring momentum.
- Trains and evaluates a regression model using real match data.
- Tracks experiments, metrics, and model artifacts with MLflow.

## Tech Stack

### Machine Learning
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost Regressor
- GridSearchCV for hyperparameter tuning

### MLOps and Tracking
- DVC for pipeline versioning
- MLflow for experiment tracking and model management
- DagsHub integration for remote MLflow tracking
- YAML-based parameter configuration

### Application Layer
- FastAPI for backend API service
- Pydantic for request and response validation
- Streamlit for interactive web interface
- Pickle for serialized model artifact storage

## Data and Model Logic

The project works with international T20 cricket data and converts raw match records into a structured dataset for supervised learning.

### Data Processing
The preprocessing stage cleans and normalizes raw cricket match information, removes irrelevant fields, filters valid team and match conditions, and prepares ball-by-ball records for feature generation.

### Feature Engineering
The feature engineering stage creates meaningful game-state variables such as:

- current_score
- balls_left
- wickets_left
- crr
- last_five

These features represent the live circumstances of the innings and form the basis of the model input.

### Model Training
The default training pipeline uses an XGBoost regressor inside a scikit-learn pipeline with one-hot encoding for categorical team variables. Hyperparameters are optimized using GridSearchCV, and the best-performing model is saved to the model artifact store.

Alternative training scripts are also available in `src/models/`:

- `Random_Forest.py`
- `Extra_Trees.py`
- `Hist_Gradient_Boosting.py`
- `CatBoost.py`
- `LightGBM.py`
- `SVR.py`
- `KNN.py`
- `Ridge.py`
- `MLP.py`

Each alternative uses the same feature loading, train/test split, preprocessing, cross-validation, evaluation metrics, MLflow logging, and serialization flow. Alternative models are saved with algorithm-specific names such as `model/random_forest_pipe.pkl`, so they do not replace the model currently served by FastAPI (`model/pipe.pkl`).

Run an alternative from the repository root, for example:

```bash
python src/models/Random_Forest.py
```

The CatBoost and LightGBM scripts require the corresponding packages from `requirements.txt`.

### Evaluation
The model is evaluated using performance metrics such as:

- R-squared (R2)
- Mean Absolute Error (MAE)

Current recorded results:

- Best CV R2: 0.9175
- Test R2: 0.9256
- Test MAE: 5.2379

## Flow of Code Execution

The project follows a complete end-to-end machine learning pipeline:

1. Raw match data is loaded from the data/raw layer.
2. Data preprocessing consolidates and filters records in Data_Preprocessing.py.
3. The cleaned data is transformed into a feature-ready dataset in Feature_Engineering.py.
4. The processed dataset is used in Training_Model.py to train and validate the model.
5. Best parameters and evaluation metrics are saved under reports/.
6. The trained model is stored in model/pipe.pkl.
7. The model is registered using register_model.py for MLflow model registry integration.
8. The FastAPI application in fast_api/main.py loads the saved model and exposes prediction endpoints.
9. The Streamlit application in frontend/app.py provides a user interface to input the current match state and display the prediction.

## Project Structure

- dvc.yaml: DVC pipeline definition for orchestrating data and model stages
- params.yaml: model and training configuration parameters
- requirements.txt: project dependencies
- setup.py: package metadata configuration
- src/data/Data_Preprocessing.py: raw cricket data cleaning and extraction
- src/features/Feature_Engineering.py: feature generation for match-state modeling
- src/models/Training_Model.py: model training, validation, and artifact export
- src/models/_training_utils.py: shared training, evaluation, tracking, and serialization logic
- src/models/: alternative regression model training scripts
- src/models/register_model.py: MLflow model registration logic
- fast_api/main.py: prediction API backend
- frontend/app.py: interactive prediction dashboard
- data/raw: original raw data source
- data/processed: cleaned intermediate dataset
- data/interim: feature-engineered dataset used for modeling
- model/: trained model artifact
- reports/: metrics and best parameter outputs
- mlruns/: MLflow experiment store
- notebooks/: exploratory analysis notebooks

## DVC and MLOps Workflow

The pipeline is organized around DVC stages:

- Data_Preprocessing
- Feature_Engineering
- Training_Model
- Register_Model

This keeps the workflow reproducible and ensures that each stage depends on the previous output. MLflow is used for experiment tracking, recording model runs, metrics, and model metadata, while the model registry supports model lifecycle management.

## Summary

This project demonstrates a complete end-to-end machine learning application for cricket analytics. It incorporates data processing, feature engineering, model training, experiment tracking, model registration, and deployment-ready API integration inside a single reproducible workflow.

The final system is a robust example of combining classical ML pipelines with MLOps practices in a real-world, domain-specific prediction problem.
