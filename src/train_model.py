# other third-party libs
from pathlib import Path
import joblib
import pandas as pd

# importing model libraries
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# custom imports
from data import load_season, group_by_week
from elo import home_win_probability, batch_update_week

# training configuration
ALL_SEASONS = [2016, 2017, 2018, 2019, 2021]    # not used in EI calculation
TRAIN_DATA_DIR = Path("model_data")
MODEL_PATH = TRAIN_DATA_DIR / "game_predictor.joblib"
FEATURES = ["elo_diff", "neutral_site", "week"]

# Elo rating system parameters
K_FACTOR = 20.0
HOME_ADVANTAGE = 65.0

def batch_update_week(ratings, games, outcomes, k_factor, home_advantage):
    """
    Updates Elo ratings for a batch of games in a given week.
    Credit: https://github.com/fivethirtyeight/nfl-elo-game/blob/master/forecast.py
    Arguments:
        - ratings (dict): a dictionary mapping team IDs to their current Elo ratings
        - games (list of CollegeFootballGame objects): the list of games to process
        - outcomes (dict): a dictionary mapping game IDs to the actual outcomes (1 if home team won, 0 otherwise)
        - k_factor (float): the Elo K-factor, default: 20.0
        - home_advantage (float): the home field advantage in Elo points, default: 65.0
    Returns:
        - dict: the updated Elo ratings after processing the games
    """
    updated = ratings.copy()
    for game in games:
        # obtaining the ratings for the home and away team
        home_ratings, away_ratings = ratings[game.home_id], ratings[game.away_id]
        # calculating the probability home team wins given ratings of both teams
        probability = home_win_probability(home_ratings, away_ratings, game.neutral_site, home_advantage)
        shift = k_factor * (outcomes[game.game_id] - probability)
        updated[game.home_id] += shift
        updated[game.away_id] -= shift
    return updated


if __name__ == "__main__":
    seasons = []
    for year in ALL_SEASONS:
        # loading the games in the season
        games, team_ids = load_season(TRAIN_DATA_DIR / f"games_{year}.json", year)
        grouped_games = group_by_week(games)

        # initial ratings: all teams start with 1500 Elo points
        # inspired by: https://www.stat.cmu.edu/cmsac/football/2-elo-intro.html
        ratings = {team_id: 1500.0 for team_id in team_ids}

        rows = []
        for week, games_in_week in grouped_games.items():
            # Capture pregame features
            for game in games_in_week:
                # capturing features for the current game & outcome
                rows.append({
                    "season": year, "week": week,
                    "elo_diff": ratings[game.home_id] - ratings[game.away_id],
                    "neutral_site": int(game.neutral_site),
                    "home_win": int(game.home_points > game.away_points)
                })

            # storing the outcomes for each game for the current week
            outcomes = {game.game_id: int(game.home_points > game.away_points) for game in games_in_week}

            # updated ratings based on outcomes for next week's games
            ratings = batch_update_week(ratings, games_in_week, outcomes, K_FACTOR, HOME_ADVANTAGE)

        seasons.append(pd.DataFrame(rows))

    data = pd.concat(seasons, ignore_index=True)
    X, y, groups = data[FEATURES], data["home_win"], data["season"]

    # performing cross-validation
    scores = []

    # each fold corresponds to a different season
    cv = GroupKFold(n_splits=len(ALL_SEASONS))
    for train_idx, val_idx in cv.split(X, y, groups):
        model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        model.fit(X.iloc[train_idx], y.iloc[train_idx])

        # 1 is the probability that the home team wins
        probabilities = model.predict_proba(X.iloc[val_idx])[:, 1]
        actual = y.iloc[val_idx]

        # storing various metrics
        scores.append({
            "holdout_season": int(groups.iloc[val_idx].iloc[0]),
            "games": len(val_idx),
            "brier_score": brier_score_loss(actual, probabilities),
            "balanced_accuracy": balanced_accuracy_score(actual, probabilities >= 0.5),
            "roc_auc": roc_auc_score(actual, probabilities),
        })

    print(f"CV results for the trained model:")
    results = pd.DataFrame(scores).sort_values("holdout_season").reset_index(drop=True)
    print(results)
    print("Mean metrics:")
    print(results[["balanced_accuracy", "roc_auc", "brier_score"]].mean())

    # Fit the model on the entire dataset and save it
    final_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    final_model.fit(X, y)
    # MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # joblib.dump({"model": final_model}, MODEL_PATH)
    # print(f"Saved model to {MODEL_PATH}")

    # comparing to a simple ELO baseline model using same CV split
    baseline_scores = []
    for train_idx, val_idx in cv.split(X, y, groups):

        # only testing on the validation set
        actual = y.iloc[val_idx]
        val_X = X.iloc[val_idx]

        # calculate the elo difference alone
        elo_diff = val_X["elo_diff"] + HOME_ADVANTAGE*(1 - val_X['neutral_site'])

        # 1 represents the probability that the home team wins
        home_win_prob = 1.0 / (10**(-elo_diff/400.0) + 1.0)

        baseline_scores.append({
            "holdout_season": int(groups.iloc[val_idx].iloc[0]),
            "games": len(val_idx),
            "brier_score": brier_score_loss(actual, home_win_prob),
            "balanced_accuracy": balanced_accuracy_score(actual, home_win_prob >= 0.5),
            "roc_auc": roc_auc_score(actual, home_win_prob),
        })

    baseline_results = pd.DataFrame(baseline_scores).sort_values("holdout_season")
    print(f"CV results for the baseline model:")
    print(baseline_results)
    print("Mean metrics:")
    print(baseline_results[["balanced_accuracy", "roc_auc", "brier_score"]].mean())
