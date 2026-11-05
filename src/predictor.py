import numpy as np
import pandas as pd
import joblib
from pathlib import Path

def predictor_model_inference(model, home_elo, away_elo, neutral_site, week):
    """
    Arguments:
        - model (sklearn.pipeline.Pipeline): the trained predictor model
        - home_elo (np.ndarray): array of home team Elo ratings, shape: (num_simulations, num_games)
        - away_elo (np.ndarray): array of away team Elo ratings, shape: (num_simulations, num_games)
        - neutral_site (np.ndarray): was game at neutral site? shape: (num_simulations, num_games)
        - week (int): the week number within the season
    Returns:
        - reshaped_probs (np.ndarray): model probabilities for home team wins, shape: (num_simulations, num_games)
    """
    
    neutral = np.broadcast_to(np.asarray(neutral_site, dtype=int), home_elo.shape)  # same within a column
    flattened_elo_diff = (home_elo - away_elo).ravel()
    flattened_neutral = neutral.ravel()
    repeated_week = np.full(home_elo.size, week, dtype=int)
    features = pd.DataFrame({
        "elo_diff": flattened_elo_diff,
        "neutral_site": flattened_neutral,
        "week": repeated_week,
    })
    probabilities = model.predict_proba(features)[:, 1]
    reshaped_probs = probabilities.reshape(home_elo.shape)
    return reshaped_probs

def load_predictor_model(path):
    """Simply loads the predictor model from the given path"""
    model = Path(path)
    return joblib.load(model)["model"]
