# other third-party libs
from pathlib import Path
import pandas as pd
import numpy as np

# importing model libraries
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, balanced_accuracy_score, roc_auc_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# custom imports
from data import load_season, group_by_week, load_initial_elo_ratings
from elo import home_win_probability, batch_update_week

# training configuration
TRAIN_DATA_DIR = Path("model_data")
MODEL_PATH = TRAIN_DATA_DIR / "game_predictor.joblib"
FEATURES = ["elo_diff", "neutral_site", "week"]

# Transfer data to incoporate cluster information
TRANSFER_DATA = "data/team_transfer_clusters.csv"
CLUSTER_COLUMNS = ["home_cluster", "away_cluster"]

# Fixed Elo parameters
K_FACTOR = 100.0
HOME_ADVANTAGE = 65.0

CONSIDER_CLUSTERS = False    # TOGGLE SWITCH
if CONSIDER_CLUSTERS:
    ALL_SEASONS = [2021, 2022, 2023, 2024]
else:
    ALL_SEASONS = [2016, 2017, 2018, 2019, 2021] # not used in EI calculation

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
    # reading in the cluster data
    transfers = pd.read_csv(TRANSFER_DATA, dtype={"season": int})
    cluster_by_team = transfers.set_index(["season", "team"])["cluster"].to_dict()

    seasons = []
    for year in ALL_SEASONS:
        # loading the games in the season
        games, team_ids = load_season(TRAIN_DATA_DIR / f"games_{year}.json", year)
        grouped_games = group_by_week(games)

        # obtaining the initial Elo ratings for the season
        # inspired by: https://www.stat.cmu.edu/cmsac/football/2-elo-intro.html
        season_path = TRAIN_DATA_DIR / f"games_{year}.json"
        games, team_ids = load_season(season_path, year)
        # obtaining ratings for teams in team_ids
        ratings = load_initial_elo_ratings(season_path, team_ids)

        rows = []
        for week, games_in_week in grouped_games.items():
            # Capture pregame features
            for game in games_in_week:
                # capturing features for the current game & outcome
                if CONSIDER_CLUSTERS:
                    cluster_home = cluster_by_team.get((year, game.home_team), "unknown")
                    cluster_away = cluster_by_team.get((year, game.away_team), "unknown")
                    rows.append({
                        "season": year, "week": week,
                        "elo_diff": ratings[game.home_id] - ratings[game.away_id],
                        "neutral_site": int(game.neutral_site),
                        "home_cluster": cluster_home,
                        "away_cluster": cluster_away,
                        "home_win": int(game.home_points > game.away_points)
                    })
                else:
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
    if CONSIDER_CLUSTERS:
        X = pd.get_dummies(data[FEATURES + CLUSTER_COLUMNS], columns=CLUSTER_COLUMNS, dtype=float)
    else:
        X = data[FEATURES]
    y, groups = data["home_win"], data["season"]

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
            "confusion_matrix": confusion_matrix(actual, probabilities >= 0.5).tolist()
        })

    print(f"CV results for the trained model:")
    results = pd.DataFrame(scores).sort_values("holdout_season").reset_index(drop=True)
    print(results)
    print("Mean metrics:")
    print(results[["balanced_accuracy", "roc_auc", "brier_score"]].mean())
    print("Confusion matrices:")
    for i, row in results.iterrows():
        print(f"Season {row['holdout_season']}:")
        print(np.array(row["confusion_matrix"]))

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
            "confusion_matrix": confusion_matrix(actual, home_win_prob >= 0.5).tolist()
        })

    baseline_results = pd.DataFrame(baseline_scores).sort_values("holdout_season")
    print(f"CV results for the baseline model:")
    print(baseline_results)
    print("Mean metrics:")
    print(baseline_results[["balanced_accuracy", "roc_auc", "brier_score"]].mean())
    print("Confusion matrices:")
    for i, row in baseline_results.iterrows():
        print(f"Season {row['holdout_season']}:")
        print(np.array(row["confusion_matrix"]))
