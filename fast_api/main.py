import json
import os
import pickle
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

# Initialize FastAPI app
app = FastAPI(
    title="T20 Score Predictor API",
    description="API to predict the final score in a T20 cricket match based on current match situation",
    version="1.0.0"
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(__file__))


def resolve_model_path() -> tuple[str, str | None]:
    """Resolve model path from env var, model/pipe.pkl, or comparison winner."""
    env_path = os.environ.get("MODEL_PATH")
    if env_path:
        return env_path, None

    default_path = os.path.join(PROJECT_ROOT, "model", "pipe.pkl")
    if os.path.exists(default_path):
        return default_path, None

    comparison_path = os.path.join(PROJECT_ROOT, "reports", "model_comparison.json")
    if os.path.exists(comparison_path):
        with open(comparison_path, "r") as file:
            winner = json.load(file).get("winner")
        if winner:
            winner_path = os.path.join(PROJECT_ROOT, "model", f"{winner}_pipe.pkl")
            if os.path.exists(winner_path):
                return winner_path, winner

    return default_path, None


MODEL_PATH, WINNER_KEY = resolve_model_path()

try:
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)
    estimator = (
        model.named_steps["model"]
        if hasattr(model, "named_steps") and "model" in model.named_steps
        else model
    )
    ACTIVE_ALGORITHM = WINNER_KEY or type(estimator).__name__
    print(f"Model loaded successfully from {MODEL_PATH} ({ACTIVE_ALGORITHM})")
except FileNotFoundError:
    raise RuntimeError(
        f"Model file not found at {MODEL_PATH}. Train a model or promote the winner to model/pipe.pkl."
    )


# Request schema
class MatchInput(BaseModel):
    batting_team: str
    bowling_team: str

    current_score: int = Field(..., ge=0, description="Current score of batting team")
    overs: float = Field(..., ge=0.1, le=20.0, description="Overs completed (e.g., 10.3 for 10 overs and 3 balls)")
    wickets_left: int = Field(..., ge=0, le=10, description="Wickets remaining (0-10)")
    last_five_overs_runs: int = Field(..., ge=0, description="Runs scored in last 5 overs (30 balls)")

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "batting_team": "India",
                "bowling_team": "Australia",
                "current_score": 85,
                "overs": 10.3,
                "wickets_left": 8,
                "last_five_overs_runs": 45,
            }
        }
    )


# Response schema
class PredictionResponse(BaseModel):
    current_score: int
    overs_completed: float
    wickets_left: int
    predicted_score: int
    score_range: str

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "current_score": 85,
                "overs_completed": 10.3,
                "wickets_left": 8,
                "predicted_score": 175,
                "score_range": "165 - 185",
            }
        }
    )


@app.get("/")
def root():
    """Root endpoint with API information"""
    return {
        "message": "Welcome to T20 Score Predictor API",
        "endpoints": {
            "/predict": "POST - Predict final score",
            "/health": "GET - Health check"
        }
    }


@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "algorithm": ACTIVE_ALGORITHM,
        "model_path": os.path.basename(MODEL_PATH),
    }


@app.post("/predict", response_model=PredictionResponse)
def predict_score(match_input: MatchInput):
    """
    Predict the final score in a T20 match.
    
    - **current_score**: Current score of batting team
    - **overs**: Overs completed (e.g., 10.3 means 10 overs and 3 balls)
    - **wickets_left**: Wickets remaining (0-10)
    - **last_five_overs_runs**: Runs scored in last 5 overs
    """
    try:
        # Validate teams and match-state consistency
        batting_team = match_input.batting_team.strip()
        bowling_team = match_input.bowling_team.strip()
        if not batting_team or not bowling_team:
            raise HTTPException(
                status_code=400,
                detail="Batting team and bowling team must be non-empty"
            )
        if batting_team.lower() == bowling_team.lower():
            raise HTTPException(
                status_code=400,
                detail="Batting team and bowling team must be different"
            )
        if match_input.last_five_overs_runs > match_input.current_score:
            raise HTTPException(
                status_code=400,
                detail="Last 5 overs runs cannot exceed current score"
            )

        # Calculate derived features from cricket over.ball notation (e.g., 10.3 -> 10 overs, 3 balls)
        if abs((match_input.overs * 10) - round(match_input.overs * 10)) > 1e-6:
            raise HTTPException(
                status_code=400,
                detail="Invalid overs format. Use one decimal place for balls (e.g., 10.3)"
            )

        over_part = int(match_input.overs)
        ball_part = round((match_input.overs - over_part) * 10)

        # Validate ball number
        if ball_part < 0 or ball_part > 6:
            raise HTTPException(
                status_code=400,
                detail="Invalid overs format. Ball number cannot exceed 6 (e.g., use 10.6 not 10.7)"
            )

        balls_bowled = (over_part * 6) + ball_part
        balls_left = max(0, 120 - balls_bowled)

        # If all wickets are lost or all 20 overs are bowled, innings is complete
        if match_input.wickets_left == 0 or balls_left == 0:
            final_score = match_input.current_score
            return PredictionResponse(
                current_score=match_input.current_score,
                overs_completed=match_input.overs,
                wickets_left=match_input.wickets_left,
                predicted_score=final_score,
                score_range=f"{final_score} - {final_score}"
            )

        # Calculate current run rate (CRR = runs per over) and derived cricket features
        crr = (match_input.current_score * 6) / balls_bowled if balls_bowled > 0 else 0.0
        balls_bowled_feat = 120 - balls_left
        innings_progress = balls_bowled_feat / 120.0
        wickets_lost = 10 - match_input.wickets_left
        last_five_rpo = match_input.last_five_overs_runs / 5.0
        momentum_diff = last_five_rpo - crr
        run_rate_ratio = (last_five_rpo / crr) if crr > 0 else 1.0
        overs_left = balls_left / 6.0
        expected_remaining_crr = crr * overs_left
        expected_remaining_last5 = last_five_rpo * overs_left
        projected_crr_score = match_input.current_score + expected_remaining_crr
        projected_last5_score = match_input.current_score + expected_remaining_last5
        wickets_x_balls_left = match_input.wickets_left * balls_left
        balls_per_wicket_left = balls_left / max(1, match_input.wickets_left)
        is_death_overs = int(balls_left <= 30)
        runs_per_wicket = match_input.current_score / max(1, wickets_lost)

        # Create input dataframe for prediction
        input_df = pd.DataFrame({
            'batting_team': [batting_team],
            'bowling_team': [bowling_team],
            'current_score': [match_input.current_score],
            'balls_left': [balls_left],
            'wickets_left': [match_input.wickets_left],
            'crr': [crr],
            'last_five': [match_input.last_five_overs_runs],
            'balls_bowled_feat': [balls_bowled_feat],
            'innings_progress': [innings_progress],
            'wickets_lost': [wickets_lost],
            'last_five_rpo': [last_five_rpo],
            'momentum_diff': [momentum_diff],
            'run_rate_ratio': [run_rate_ratio],
            'expected_remaining_crr': [expected_remaining_crr],
            'expected_remaining_last5': [expected_remaining_last5],
            'projected_crr_score': [projected_crr_score],
            'projected_last5_score': [projected_last5_score],
            'wickets_x_balls_left': [wickets_x_balls_left],
            'balls_per_wicket_left': [balls_per_wicket_left],
            'is_death_overs': [is_death_overs],
            'runs_per_wicket': [runs_per_wicket],
        })

        # Make prediction and clamp to valid cricket bounds
        predicted_score = int(round(float(model.predict(input_df)[0])))
        predicted_score = max(predicted_score, match_input.current_score)

        # Calculate score range (±10 runs, never below current_score)
        lower_bound = max(match_input.current_score, predicted_score - 10)
        upper_bound = predicted_score + 10
        score_range = f"{lower_bound} - {upper_bound}"
        
        return PredictionResponse(
            current_score=match_input.current_score,
            overs_completed=match_input.overs,
            wickets_left=match_input.wickets_left,
            predicted_score=predicted_score,
            score_range=score_range
        )
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
