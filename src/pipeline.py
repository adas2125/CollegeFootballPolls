import argparse
from pathlib import Path
import yaml
import numpy as np
from data import group_by_week, load_season, load_initial_elo_ratings
from elo import home_win_probability, temporal_k, build_preweek_states
from predictor import predictor_model_inference, load_predictor_model
from plotting import plot_distribution, plot_distribution_boxplot
from evaluation import measure_schedule_validity
from simulation import playoff_qualifiers, simulate_rem_games

def calculate_entropy(distribution):
    epsilon = 1e-6
    # handling zero prob to avoid log(0) 
    if min(distribution) == 0:
        distribution = np.array(distribution) + epsilon
    return -np.sum(distribution * np.log(distribution))

def jsd(reward_dist_given_home_win, reward_dist_given_away_win, home_win_prob):
    """Equation (4) in the paper https://link.springer.com/article/10.1007/s10479-023-05540-x"""
    first_term = home_win_prob * reward_dist_given_home_win + (1.0 - home_win_prob) * reward_dist_given_away_win
    second_term = home_win_prob * calculate_entropy(reward_dist_given_home_win) + (1.0 - home_win_prob) * calculate_entropy(reward_dist_given_away_win)
    return (1/ np.log(2.0)) * (calculate_entropy(first_term) - second_term) 

def estimate_ei_for_game(focal, games_by_week, ratings_before_week, predictor_ratings_before_week, config, predictor_model):
    """
    Arguments:
        - focal (src.data_cleaning.Game): the particular game whose importance we are measuring
        - games_by_week (dict): week (int) -> list of games for that week
        - ratings_before_week (dict): IDs -> Elo ratings before the focal week
        - predictor_ratings_before_week (dict): IDs -> predictor Elo ratings before the focal week
        - config (dict)
    Returns:
        - dict: eis for home and away teams for a particular game
    Source: Maps to lines 13-27 in Alg 1 of https://link.springer.com/article/10.1007/s10479-023-05540-x
    """

    # reading in the calcualted factors
    n = config["simulation"]["simulation_count_per_forced_outcome"]  
    seed = config["simulation"]["random_seed"]
    home_advantage = config["ranking"]["home_advantage_elo"]

    # array of team ids; positions maps each team to its index in the array team_ids
    team_ids = np.array(sorted(ratings_before_week))
    positions = {team: index for index, team in enumerate(team_ids)}

    # starting ratings, TODO: this is what is likely causing some weird rankings
    initial = np.array([ratings_before_week[team] for team in team_ids], dtype=float)
    predictor_initial = np.array([predictor_ratings_before_week[team] for team in team_ids], dtype=float)
    home_elo_predictor, away_elo_predictor = predictor_initial[positions[focal.home_id]], predictor_initial[positions[focal.away_id]]

    # obtaining a single prediction
    focal_home_win_probability = float(
            predictor_model_inference(
                predictor_model,
                np.array([[home_elo_predictor]]),
                np.array([[away_elo_predictor]]),
                np.array([focal.neutral_site]),
                focal.week,
            )[0, 0]
        )

    probabilities_by_outcome = {} # forced outcome -> playoff probs
    for y in (1, 0):    # 1 - home win, 0 - away win
        ratings = np.tile(initial, (n, 1)) # shape: (number of simulations, number of teams)
        predictor_ratings = np.tile(predictor_initial, (n, 1)) # shape: (number of simulations, number of teams)

        # simulate per week
        for week, games in games_by_week.items():
            # skip before the focal week
            if week < focal.week:
                continue
            
            # getting indices for the home and away teams in the current week's games
            home_idx = np.array([positions[game.home_id] for game in games])
            away_idx = np.array([positions[game.away_id] for game in games])
            neutral = np.array([game.neutral_site for game in games])

            # probabilities has shape (number of simulations, number of games that week)
            home_ratings = ratings[:, home_idx] # shape: (number of simulations, number of home teams that week)
            away_ratings = ratings[:, away_idx] # shape: (number of simulations, number of away teams that week)

            # outcome is given by our trained predictor model
            probabilities = predictor_model_inference(
                predictor_model, predictor_ratings[:, home_idx], predictor_ratings[:, away_idx], neutral, week
            )
            # probability from ratings-based Elo
            rank_expected_win_prob = home_win_probability(home_ratings, away_ratings, neutral, home_advantage)

            # keeping track of the feature needed for the predictor model
            predictor_expected = home_win_probability(
                predictor_ratings[:, home_idx], predictor_ratings[:, away_idx],
                neutral, config["predictor"]["home_advantage_elo"]
            )

            # simulate the outcomes for this week given the forced outcome for the focal game, using model as oracle
            outcomes = simulate_rem_games(focal, games, probabilities, y, seed, n)

            # updating the Elo ratings based on the simulated outcomes
            k_factor = temporal_k(week, max(games_by_week), config["ranking"]["elo_k_factor_min"], config["ranking"]["elo_k_factor_max"])
            k_home = k_away = k_factor

            # Update the ratings for this week across all simulations
            home_changes = k_home * (outcomes - rank_expected_win_prob)
            away_changes = k_away * (outcomes - rank_expected_win_prob)
            predictor_changes = config["predictor"]["k_factor"] * (outcomes - predictor_expected)

            for j in range(len(games)):
                # update current ratings & predictor ratings
                ratings[:, home_idx[j]] += home_changes[:, j]
                ratings[:, away_idx[j]] -= away_changes[:, j]
                predictor_ratings[:, home_idx[j]] += predictor_changes[:, j]
                predictor_ratings[:, away_idx[j]] -= predictor_changes[:, j]

        # qualifiers has shape (1000, config["playoff_field_size"]), ids of teams that make the playoff
        qualifiers = playoff_qualifiers(ratings, team_ids, config["simulation"]["playoff_field_size"])

        # what is home and away team's playoff chances across all simulations
        home_team_qualified = float(np.any(qualifiers == focal.home_id, axis=1).mean())
        away_team_qualified = float(np.any(qualifiers == focal.away_id, axis=1).mean())
        probabilities_by_outcome[y] = {
            "home": home_team_qualified,
            "away": away_team_qualified,  
        }

    # getting the associated outcomes
    home_win_playoff_prob, away_win_playoff_prob = probabilities_by_outcome[1], probabilities_by_outcome[0]
    home_playoff_given_home_win = home_win_playoff_prob["home"]
    home_playoff_given_away_win = away_win_playoff_prob["home"]
    away_playoff_given_home_win = home_win_playoff_prob["away"]
    away_playoff_given_away_win = away_win_playoff_prob["away"]

    # calculating EI for the home team
    reward_dist_given_home_win = np.array([home_playoff_given_home_win, 1.0 - home_playoff_given_home_win])
    reward_dist_given_away_win = np.array([home_playoff_given_away_win, 1.0 - home_playoff_given_away_win])
    ei_home_jsd = jsd(reward_dist_given_home_win, reward_dist_given_away_win, focal_home_win_probability)

    # calculating EI for the away team
    reward_dist_given_home_win = np.array([away_playoff_given_home_win, 1.0 - away_playoff_given_home_win])
    reward_dist_given_away_win = np.array([away_playoff_given_away_win, 1.0 - away_playoff_given_away_win])
    ei_away_jsd = jsd(reward_dist_given_home_win, reward_dist_given_away_win, focal_home_win_probability)

    return {
        "season": focal.year, "week": focal.week,
        "game_id": focal.game_id, "home_team": focal.home_team, "away_team": focal.away_team,
        "ei_home": ei_home_jsd,
        "ei_away": ei_away_jsd,
    }

def run_pipeline(config, predictor_model):
    """
    Replication of Algorithm 1: AllEventImportances from
    https://link.springer.com/article/10.1007/s10479-023-05540-x
    Goller, D., Heiniger, S. A general framework to quantify the event importance in multi-event contests. 
    Ann Oper Res 341, 71-93 (2024). https://doi.org/10.1007/s10479-023-05540-x
    """
    game_rows = []
    all_states = {}

    for idx, (year, raw_file) in enumerate(config["data"]["raw_files"].items()):
        print(f"({idx + 1}/{len(config['data']['raw_files'])}) Processing raw file for year {year}: {raw_file}")
        all_total_weeks = config["data"]["final_full_slate_weeks"]
        total_weeks = all_total_weeks[year]

        # get cleaned games, team ids for this season
        games, _ = load_season(raw_file, year)

        team_names = {}
        for game in games:
            team_names[game.home_id] = game.home_team
            team_names[game.away_id] = game.away_team

        grouped = group_by_week(games)

        # simulate the Elo ratings based on actual results during the season
        initial_elo = load_initial_elo_ratings(raw_file)
        states, predictor_states = build_preweek_states(grouped, initial_elo, config) # week -> team -> Elo rating
        all_states[year] = states

        # TODO: fix hard-coded relative week offset
        for t in range(total_weeks - 10, total_weeks + 1):
            weekly_scores = states[t] # team_id -> Elo rating
            sorted_teams = sorted(weekly_scores.items(), key=lambda x: (-x[1], x[0])) 

            preweek_rank = {
                team_id: rank
                for rank, (team_id, rating) in enumerate(sorted_teams, start=1)
            }

            # Analyze only this week's games using this week's starting ratings.
            for game in grouped[t]:
                row = estimate_ei_for_game(game, grouped, states[t], predictor_states[t], config, predictor_model)
                # T is 0; the ten preceding weeks are -10 through -1.
                row["relative_week"] = t - total_weeks
                row["home_preweek_rank"] = preweek_rank[game.home_id]
                row["away_preweek_rank"] = preweek_rank[game.away_id]
                game_rows.append(row)
            print(f"{year} week {t}: {len(grouped[t])} focal games complete", flush=True)

        final_ratings = states[total_weeks]
        for rank, (team_id, rating) in enumerate(
            sorted(final_ratings.items(), key=lambda x: x[1], reverse=True)[:25],
            start=1
        ):
            print(f"{rank}. {team_names[team_id]}: {rating:.2f}")

    return game_rows, all_states

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config_dir", type=str, default="configs", help="Path to the configuration file")
    parser.add_argument("--output", type=str, default="output", help="Path to the output directory")
    parser.add_argument("--model", type=str, default="model_data/game_predictor.joblib", help="Path to the predictor model")
    args = parser.parse_args()

    # create the output directory
    OUTPUT_DIR = Path(args.output)
    OUTPUT_DIR.mkdir(exist_ok=True)

    # mapping config files to ther labelled names
    file_order = {config_file.stem: yaml.safe_load(open(config_file, "r").read())["metadata"]["name"] for config_file in Path(args.config_dir).glob("*.yaml")}
    file_order = dict(sorted(file_order.items()))

    predictor_model = load_predictor_model(args.model)

    all_game_rows = {}
    all_final_ratings = {}
    for config_file in Path(args.config_dir).glob("*.yaml"):
        print(f"Running pipeline for config: {config_file.stem}", flush=True)
        with open(config_file, "r") as f:
            config = yaml.safe_load(f.read())
        # running for that configuration
        game_rows, all_states = run_pipeline(config, predictor_model)
        all_game_rows[file_order[config_file.stem]] = game_rows
        all_final_ratings[config_file.stem] = all_states

    # plotting event importances across all configurations
    plot_distribution(all_game_rows, OUTPUT_DIR)
    plot_distribution_boxplot(all_game_rows, OUTPUT_DIR)
    measure_schedule_validity(all_final_ratings, args.config_dir)
