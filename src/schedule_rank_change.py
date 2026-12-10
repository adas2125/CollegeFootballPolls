# Standard Imports
import json
from pathlib import Path
import joblib
import pandas as pd
import yaml
import random
random.seed(42)

# Custom Imports
from data import load_season
from elo import home_win_probability

# Simulation settings
GAMES_PATH = "data/games_2024.json"
GAMES_PATH_SEASON_PRIOR = "data/games_2023.json"
CONFIG_PATH = "configs/config_nonconf_elo.yaml"
SELECTED_TEAMS_PATH = "rq3/selected_teams.csv"
RANKINGS_AP_POLL_PATH = "cfb_preseason/cfb_output/data/rankings_ap.csv"
SEASON_TO_STUDY = 2024
UNRANKED_AP_RANK = 26
CUSTOM_TEAM_PROFILE_SETTINGS = {
    "unranked": {"ap_rank": 26},
    "hard": {"ap_rank": 5},
}

# Model paths
MODEL_DATA_PATH = "cfb_preseason/cfb_output/data/model_dataset.csv"
SAVED_MODEL_PATH = "cfb_preseason/rank_change_artifact.joblib"

def find_teams_to_study(season, selected_teams_path):
    """
    Saves the teams we will study and their information i.e. preseason AP rank and team ID.
    Arguments:
        - season (int): the season year for which we load the games
        - selected_teams_path (str): path where we save the teams under study
    """

    # find the team IDs corresponding to the teams in the games
    games, _ = load_season(GAMES_PATH, season)
    team_ids = {}
    for game in games:
        team_ids[game.home_team] = game.home_id
        team_ids[game.away_team] = game.away_id
    polls = pd.read_csv(RANKINGS_AP_POLL_PATH)

    # filtering for the top 25 teams
    preseason_cond = (polls["week"] == 1) & (polls['season_type'] == 'regular') & (polls['season'] == season)
    top25_preseason = (polls.loc[preseason_cond].sort_values("rank").head(25).to_dict(orient="records"))

    # obtaining the different tier of preseason top 25 teams
    top5_preseason, rank5_15_ap, rank15_25_ap = top25_preseason[:5], top25_preseason[5:15], top25_preseason[15:25]

    # randomly sample 2 from each rank group
    ranks_to_select = []
    ranks_to_select.extend(random.sample(top5_preseason, 2))
    ranks_to_select.extend(random.sample(rank5_15_ap, 2))
    ranks_to_select.extend(random.sample(rank15_25_ap, 2))

    # naming adjustments
    df_subset = pd.DataFrame(ranks_to_select).sort_values("rank")
    if "season_type" in df_subset.columns and 'first_place_votes' in df_subset.columns and 'points' in df_subset.columns and 'week' in df_subset.columns:
        df_subset = df_subset.drop(columns=["season_type", "first_place_votes", "points", "week"])
    df_subset['team_id'] = df_subset['team'].map(team_ids)
    if 'rank' in df_subset.columns and 'team' in df_subset.columns:
        df_subset = df_subset.rename(columns={'rank': 'preseason_ap_rank'})
        df_subset = df_subset.rename(columns={'team': 'team_name'})
    df_subset.to_csv(selected_teams_path, index=False)

def load_inputs(selected_teams_path, saved_model_path):
    """
    Arguments:
        - selected_teams_path (str): path to the selected teams file (what teams to study)
        - saved_model_path (str): path to the saved ranking change model
    Returns:
        - dict: loaded game (list of Game objects), game ids, home advantage ELO, selected teams to study, model rows,
        preprocessor, estimator, feature columns, training seasons
    """

    model_rows = pd.read_csv(MODEL_DATA_PATH)

    # mapping from game ID to the raw record, including CFBD's pregame Elo values
    raw_games = json.loads(Path(GAMES_PATH).read_text(encoding="utf-8"))
    raw_game_ids = {int(row["id"]): row for row in raw_games}
    games, _ = load_season(str(Path(GAMES_PATH)), SEASON_TO_STUDY)

    # loading configuration for the Elo model
    config = yaml.safe_load(Path(CONFIG_PATH).read_text(encoding="utf-8"))

    # loading the model
    saved_model = joblib.load(saved_model_path)
    columns = list(saved_model["feature_columns"])

    return {
        "games": games, "raw_game_ids": raw_game_ids,
        "home_advantage": float(config["ranking"]["home_advantage_elo"]),
        "selected_teams": pd.read_csv(selected_teams_path),
        "model_rows": model_rows,
        "model_components": 
            {
                "preprocessor": saved_model["preprocessor"],
                "estimator": saved_model["estimator"],
                "feature_columns": columns
            },
        "training_seasons": saved_model["training_seasons"],
    }

def select_replay_games(inputs):
    """
    Arguments:
        - inputs (dict): dictionary containing loaded inputs
    Returns:
        - list of dicts containing the team under study, game, and pregame model row of that game for the selected teams
    """

    selected_teams = inputs["selected_teams"]
    model_rows = inputs["model_rows"]

    # mapping from (game_id, team_name) to its pregame model row, assumes game id is unique
    row_index_to_game_info = {(int(row.game_id), row.team): row
                 for row in model_rows.itertuples(index=False)}

    selected = []   # to hold all games and their model rows for the selected teams
    for team_under_study in selected_teams.itertuples(index=False):
        # list of Games for the current team in the selected season
        team_games = [game for game in inputs["games"]
                      if game.year == int(team_under_study.season) and
                      int(team_under_study.team_id) in (game.home_id, game.away_id)]
        
        for game in team_games:
            row = row_index_to_game_info.get((game.game_id, team_under_study.team_name))
            if row is not None:
                # add the member, game, and model row to the selected list
                selected.append({"team_under_study": team_under_study, "game": game, "model_row": row})

    return sorted(selected, key=lambda item: (int(item["team_under_study"].team_id), item["game"].week))

def build_custom_teams(model_rows, feature_columns, training_seasons):
    """
    Arguments:
        - model_rows (DataFrame): pregame model rows containing opponent ranks and features
        - feature_columns (list): list of feature column names
        - training_seasons (list): list of seasons to use for training
    Returns:
        - dict: name (e.g. "unranked", "hard") mapped to team settings and median features
    """

    # features for constructing opponent profiles
    opponent_columns = [column for column in feature_columns if column.startswith("opp_") and not column.startswith("opp_rank_")]
    training_rows = model_rows[(model_rows["season"] < SEASON_TO_STUDY) & model_rows["season"].isin(training_seasons)]    # excluding 2024 data

    # consider the season before to set the profiles
    profile_season = SEASON_TO_STUDY - 1
    profile_games_path = Path(GAMES_PATH_SEASON_PRIOR).with_name(f"games_{profile_season}.json")
    with profile_games_path.open(encoding="utf-8") as f:
        all_games = json.load(f)

    season_games = [
        game for game in all_games
        if game["season"] == profile_season
        and game["seasonType"] in ("regular", "postseason")
        and game["completed"]
    ]

    # Process games oldest to newest so each team's last game sets its final Elo.
    team_elos = {}
    for game in sorted(season_games, key=lambda g: g["startDate"]):
        for side in ("home", "away"):
            if game[f"{side}Classification"] == "fbs":
                team = game[f"{side}Team"]
                team_elos[team] = game[f"{side}PostgameElo"]

    elo = pd.Series(team_elos, dtype="float64").dropna()
    team_ratings = pd.DataFrame({"team": elo.index, "elo": elo.to_numpy()})

    polls = pd.read_csv(RANKINGS_AP_POLL_PATH)
    postseason = polls.loc[
        (polls["season"] == profile_season)
        & (polls["season_type"] == "postseason")
    ]

    final_poll = postseason.loc[postseason["week"] == postseason["week"].max()]
    team_ratings = team_ratings.merge(
        final_poll[["team", "rank"]], on="team", how="left", validate="one_to_one"
    )
    team_ratings["rank"] = team_ratings["rank"].fillna(UNRANKED_AP_RANK).astype(int)

    top_five_mask = team_ratings["rank"].between(1, 5)
    unranked_mask = team_ratings["rank"] == UNRANKED_AP_RANK

    # filling in Elos at the end of the season with medians
    profile_elos = {
        "hard": team_ratings.loc[top_five_mask, "elo"].median(),
        "unranked": team_ratings.loc[unranked_mask, "elo"].median(),
    }

    team_profiles = {}
    for name, settings in CUSTOM_TEAM_PROFILE_SETTINGS.items():
        # select reference rows matching the target AP rank for the synthetic profile
        reference = training_rows[training_rows["opp_rank"] == settings["ap_rank"]]
        # calculates the medians of the performance-related feature columns for that profile
        medians = reference[opponent_columns].apply(pd.to_numeric, errors="coerce").median()

        # build the team profile with settings and median features (26, used as unranked)
        team_profiles[name] = {
            **settings, "features": medians.to_dict(), "elo": profile_elos[name],
        }
        
    return team_profiles

def build_new_feature(original, feature_columns, scenario, profile, won, current_rank):
    """
    Return one ordered raw feature row with scenario and outcome substitutions.
    Arguments:
        - original (pd.Series): The original feature row for the game.
        - feature_columns (list): The list of feature column names to include in the row.
        - scenario (str): The scenario type, either "original" or a custom profile scenario.
        - profile (dict): The custom team profile to use for the scenario.
        - won (bool): Whether the team won the game.
        - current_rank (int): The current AP rank of the team.
    Returns:
        - pd.DataFrame: feature row substituting scenario and new outcome info.
    """

    # construct the row of features based on the original one
    row = pd.Series({column: getattr(original, column) for column in feature_columns})
    opponent_rank = int(original.opp_rank) if scenario == "original" else profile["ap_rank"]

    if scenario != "original":
        # replacing with the profile's feature values
        for column, value in profile["features"].items():
            row[column] = value

        # reset opponent rank
        for column in feature_columns:
            if column.startswith("opp_rank_"):
                row[column] = 0

        # one-hot encode the opponent rank
        ranked_dummy = f"opp_rank_{opponent_rank}"
        if opponent_rank <= 25 and ranked_dummy in row.index:
            row[ranked_dummy] = 1
        if opponent_rank == UNRANKED_AP_RANK and "opp_rank_unranked" in row.index:
            row["opp_rank_unranked"] = 1

    # reset team rank indicators
    for column in feature_columns:
        if column.startswith("team_rank_"):
            row[column] = 0

    # updating for our team's rank (one-hot encoding)
    row[f"team_rank_{current_rank}"] = 1
    row["team_won"] = int(won)

    # need to do this because model was trained with these 
    row["won_x_team_rank"] = int(won) * current_rank
    row["won_x_opp_rank"] = int(won) * opponent_rank

    return pd.DataFrame([row], columns=feature_columns)

def predict_expected_change(replay_game, inputs, scenario, profile, current_rank):
    """Return Elo win probability and expected AP change for one game state."""
    # obtain the game, member, and original model row for this item
    game, member, original = replay_game["game"], replay_game["team_under_study"], replay_game["model_row"]

    # are we the home team?
    focal_is_home = int(member.team_id) == game.home_id
    opponent_name = game.away_team if focal_is_home else game.home_team

    # game under consideration
    raw_game = inputs["raw_game_ids"][game.game_id]

    # obtain the Elo Ratings
    if focal_is_home:
        focal_elo = float(raw_game["homePregameElo"])
        original_opponent_elo = float(raw_game["awayPregameElo"])
    else:
        focal_elo = float(raw_game["awayPregameElo"])
        original_opponent_elo = float(raw_game["homePregameElo"])

    # if its original, keep the original opponent's elo o/w replace it with the profile's elo
    opponent_elo = original_opponent_elo if profile is None else profile["elo"]
    home_elo = focal_elo if focal_is_home else opponent_elo
    away_elo = opponent_elo if focal_is_home else focal_elo

    # calculate probability based on Elo formula
    p_home = float(home_win_probability(
        home_elo, away_elo, game.neutral_site, inputs["home_advantage"]
    ))
    p_win = p_home if focal_is_home else 1.0 - p_home

    # get the rank of opponent, unranked teams is treated as 26
    opponent_rank = int(original.opp_rank) if profile is None else profile["ap_rank"]

    predictions = {}
    for won, label in ((1, "win"), (0, "loss")):
        raw = build_new_feature(
            original, inputs['model_components']["feature_columns"], scenario, profile, won, current_rank
        )

        # model prediction
        transformed = inputs['model_components']["preprocessor"].transform(raw)
        predictions[label] = float(inputs['model_components']["estimator"].predict(transformed)[0])

    # calculate the expected change in AP rank based on the win probability
    expected = p_win * predictions["win"] + (1.0 - p_win) * predictions["loss"]
    return {
        "opponent_name": opponent_name, "opponent_rank": opponent_rank,
        "p_win": p_win, "expected_change": expected,
    }

def replay_rank_changes(replay_games, inputs, profiles):
    """Replay every ranked-team game and carry scenario rank offsets forward."""
    rows = []
    for selected_team in inputs["selected_teams"].itertuples(index=False):
        team_games = [replay_game for replay_game in replay_games if replay_game["team_under_study"].team_id == selected_team.team_id]

        for scenario in ("original", "unranked", "hard", "mixed"):
            rank_offset = 0.0

            # replay the games among the selected team's schedule
            for replay_game in team_games:
                game, team_game_row = replay_game["game"], replay_game["model_row"]
                
                actual_rank = int(team_game_row.team_rank)  # Get the actual AP rank of the team for this game

                # make sure rank stays within valid bounds (1-25) accounting for previous rank offsets
                rank_with_offset = max(1, round(actual_rank + rank_offset))
                current_rank = min(25, rank_with_offset)

                # we only replace non-conference games with the scenario adjustments
                is_non_conference = inputs["raw_game_ids"][game.game_id]["conferenceGame"] is False

                if is_non_conference:
                    applied_scenario = scenario if is_non_conference else "original"

                    if applied_scenario == "mixed":
                        # randomize the scenario for mixed
                        applied_scenario = random.choice(["unranked", "hard"])

                    # get the correct team profile
                    profile = profiles.get(applied_scenario)

                    baseline = predict_expected_change(replay_game, inputs, "original", None, actual_rank)
                    # simulate the scenario
                    hypothetical = (baseline if scenario == "original" else
                                    predict_expected_change(
                                        replay_game, inputs, applied_scenario, profile, current_rank
                                    ))

                    # positive rank_offset means teams rank becomes higher than expected, we only substitute for non-conference games
                    rank_offset += (hypothetical["expected_change"] - baseline["expected_change"])

                    rows.append({
                        "team_name": selected_team.team_name,
                        "current_ap_rank": current_rank,
                        "original_opponent": hypothetical["opponent_name"],
                        "scenario": scenario,
                        "opponent_ap_rank": hypothetical["opponent_rank"],
                        "p_focal_win": hypothetical["p_win"],
                        "delta_vs_original": rank_offset,
                        "_week": game.week,
                    })

    return rows

if __name__ == "__main__":
    find_teams_to_study(SEASON_TO_STUDY, SELECTED_TEAMS_PATH)
    inputs = load_inputs(SELECTED_TEAMS_PATH, SAVED_MODEL_PATH)
    replay_games = select_replay_games(inputs)

    # building our custom team profiles
    model_rows, feature_columns, training_seasons = inputs["model_rows"], inputs["model_components"]["feature_columns"], inputs["training_seasons"]
    profiles = build_custom_teams(model_rows, feature_columns, training_seasons)

    rows = replay_rank_changes(replay_games, inputs, profiles)
    scenario_order = {"original": 0, "unranked": 1, "hard": 2, "mixed": 3}
    results = pd.DataFrame(rows)
    results["_scenario_order"] = results["scenario"].map(scenario_order)
    results = results.sort_values(["team_name", "_week", "_scenario_order"])
    results.to_csv("replay_rank_changes.csv", index=False)
