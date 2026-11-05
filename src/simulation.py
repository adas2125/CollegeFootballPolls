import numpy as np

def playoff_qualifiers(ratings, team_ids, field_size):
    """
    Each team is ranked by their ratings. The top `field_size` teams qualify for the playoffs (reward).
    Arguments:
        - ratings (np.ndarray): an array of ratings for each simulated outcome, shape: (number of simulations, number of teams)
        - team_ids (np.ndarray): an array of team IDs corresponding to the columns of ratings
        - field_size (int): the number of teams that qualify for the playoffs, default: 12
    Returns:
        - np.ndarray: an array of team IDs that qualify for the playoffs for each simulated season, shape: (number of simulations, field_size)
    """
    neg_ratings = -ratings  # high ratings become lower
    indices_top_ratings = np.argsort(neg_ratings, axis=-1)[:, :field_size]
    return team_ids[indices_top_ratings]

def simulate_rem_games(focal, games, probabilities, forced_outcome, seed, n):
    """
    Arguments:
        - focal (game.CollegeFootballGame): the game for which we will force the outcome
        - games (list[game.CollegeFootballGame]): games we will simulate, includes focal
        - probabilities (np.ndarray): probabilities for each game that the home team wins, shape: (number of simulations, number of games)
        - forced_outcome (bool): the outcome to force for the focal game, True (1) if home team wins, False (0) otherwise
        - seed (int): the seed for random number generation
        - n (int): the number of simulations to run, given by the configuration file
    Returns:
        - outcomes (np.ndarray): simulated outcomes for each game across all simulations, shape: (number of simulations, number of games)
    """

    outcomes = np.empty_like(probabilities) # shape: (number of simulations, number of games that week)
    
    for index, game in enumerate(games):
        # forces the chosen result for the focal game
        if game.game_id == focal.game_id:
            outcomes[:, index] = forced_outcome
        else:
            # draws for the game across all simulations, fixing seed for each game
            draws_rng = np.random.default_rng([seed, game.game_id])
            random_draws = draws_rng.random(n)
            home_team_win_prob = probabilities[:, index]
            # probabilities: prob that home team wins; outcomes from perspective of home team
            outcomes[:, index] = random_draws < home_team_win_prob

    return outcomes
