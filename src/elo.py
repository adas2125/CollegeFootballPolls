import numpy as np
import random

def home_win_probability(home_elo, away_elo, neutral_site, home_advantage):
    """
    Source: https://github.com/fivethirtyeight/nfl-elo-game/blob/master/forecast.py
    Arguments:
        - home_elo (float or np.ndarray)
        - away_elo (float or np.ndarray)
        - neutral_site (bool or np.ndarray)
        - home_advantage (float)
    Returns:
        - probability (float or np.ndarray): probability of home team winning
    """
    elo_diff = home_elo - away_elo + np.where(neutral_site, 0.0, home_advantage)
    return 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))

def temporal_k(week, total_weeks, k_min, k_max, exponent=2.0):
    """
    This is our new temporal k-factor which adjusts the ELO k-factor based on the progress of the season.
    Towards the end of the season, the k-factor increases to give more weight to end of season games, which
    hopefully provide high late season importance.
    Arguments:
        - week (int)
        - total_weeks (int)
        - k_min (float)
        - k_max (float)
        - exponent (float)
    Returns:
        - k (float)
    """
    # when week=1, progress should be 0
    progress = (week - 1) / (total_weeks - 1)
    return k_min + (k_max - k_min) * progress**exponent

def ranking_k_factor(game, total_weeks, config):
    """
    Driver function which computes the appropriate Elo k-factor
    adjusted temporally or for non-conference depending on 
    the supplied configuration (config).
    """
    # computes the Elo k-factor
    k = temporal_k(
        game.week, total_weeks,
        config["ranking"]["elo_k_factor_min"],
        config["ranking"]["elo_k_factor_max"]
    )

    # adjusts the rating for non-conference opponents
    if game.conference_game is False:
        k *= config["ranking"].get("nonconference_multiplier", 1.0)
        
    return k

def batch_update_week(ratings, games, outcomes, config, total_weeks, mode="default"):
    """
    Arguments:
        - ratings (dict): IDs -> current ratings (float)
        - games (list): list of CollegeFootballGame objects for the current week
        - outcomes (dict): gameID -> outcome (float); outcome is 1.0 if home team wins, 0.0 if away team wins
        - config (dict)
        - total_weeks (int): total number of weeks in the season
        - mode (str): either "default" or "predictor"
    Returns:
        - updated (dict): updated ratings after processing current week's games
    """

    updated = ratings.copy()

    # by default, they both use the same home advantage setting
    if mode == "predictor":
        home_advantage = config["predictor"]["home_advantage_elo"]
    else:
        home_advantage = config["ranking"]["home_advantage_elo"]

    for game in games:
        probability = home_win_probability(
            ratings[game.home_id], ratings[game.away_id],
            game.neutral_site, home_advantage
        )

        # predictor trained on a different k-factor
        if mode == "predictor":
            k_home = k_away = config["predictor"]["k_factor"]
        else:
            # default mode uses temporal k-factor; temporal is normal k-factor if 
            # elo_k_factor_min = elo_k_factor_max
            k_factor = ranking_k_factor(game, total_weeks, config)
            k_home = k_away = k_factor

        # standard ELO update (inspired by https://github.com/fivethirtyeight/nfl-elo-game/blob/master/forecast.py)
        shift_home = k_home * (outcomes[game.game_id] - probability)
        shift_away = k_away * (outcomes[game.game_id] - probability)
        updated[game.home_id] += shift_home
        updated[game.away_id] -= shift_away

    return updated

def build_preweek_states(games_by_week, initial_ratings, config):
    """
    Builds the Elo ratings for each week before the games are played.
    Arguments:
        - games_by_week (dict): week (int) -> list of games for that week
        - initial_ratings (dict): team ID (int) -> initial Elo rating (float)
        - config (dict)
    Returns:
        - states (dict): week (int) -> Elo ratings before that week's games (dict: team ID (int) -> Elo rating (float))
        - predictor_states (dict): week (int) -> predictor Elo ratings before that week's games (dict: team ID (int) -> Elo rating (float))
    """
    # handling separate predictor ratings, so we can make use of its model
    ratings = initial_ratings.copy()
    predictor_ratings = initial_ratings.copy()
    states, predictor_states = {}, {}

    for week, games in games_by_week.items():
        # saving the ratings per week
        states[week] = ratings.copy()
        predictor_states[week] = predictor_ratings.copy()
        outcomes = {}
        for game in games:
            # the actual outcome of the game, 1 if home team wins, 0 otherwise
            outcomes[game.game_id] = int(game.home_points > game.away_points)

        # updating the ratings for this week based on outcomes
        ratings = batch_update_week(ratings, games, outcomes, config, max(games_by_week))
        predictor_ratings = batch_update_week(predictor_ratings, games, outcomes, config, max(games_by_week), "predictor")

    return states, predictor_states

if __name__ == "__main__":
    # simple manual unit test to test home_win_probability and how it is called
    home_rating = 1500
    away_rating = 2000
    probability = home_win_probability(home_rating, away_rating, neutral_site = False, home_advantage = 65.0)
    assert probability < 0.5, "Home win probability should be below 0.5 for the lower-rated home team"

    # intialize array of home ratings of size (100, 20)
    home_ratings = np.full((100, 20), 1500.0)
    away_ratings = np.full((100, 20), 2000.0)
    probabilities = home_win_probability(home_ratings, away_ratings, neutral_site = False, home_advantage = 65.0)
    for item in probabilities.flatten():
        assert item == probability, "Vectorized home win probabilities should match the scalar probability"
