from game import CollegeFootballGame
from pathlib import Path
import json
from collections import defaultdict

def load_season(path, season):
    """
    Parses season data
    Arguments:
        - path (str):
        - season (int): season year
    Returns:
        - games (list of CollegeFootballGame)
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    games = []
    team_ids = set()
    for row in raw:
        season_type = row.get("seasonType")
        home_team_conf = row.get("homeClassification")
        away_team_conf = row.get("awayClassification")
        completed = row.get("completed")

        both_fbs = home_team_conf == "fbs" and away_team_conf == "fbs"
        
        # we want only regular season games where both teams are FBS
        rows_to_skip = (season_type != "regular" or not both_fbs or not completed)
        if rows_to_skip:
            continue

        # adding the game details to the list
        game_obj = CollegeFootballGame(
            year=season, week=row["week"],
            game_id=row["id"], start_date=row["startDate"], neutral_site=row["neutralSite"],
            home_id=row["homeId"], home_team=row["homeTeam"], home_points=row["homePoints"],
            away_id=row["awayId"], away_team=row["awayTeam"], away_points=row["awayPoints"],
        )
        games.append(game_obj)
        team_ids.add(game_obj.home_id)
        team_ids.add(game_obj.away_id)
        
    games.sort(key=lambda game: (game.week, game.game_id))
    return games, team_ids

def group_by_week(games):
    """
    Groups games by custom week
    Arguments:
        - games (list of CollegeFootballGame)
    Returns:
        - dict[int, list[CollegeFootballGame]]: keys (week), values (list of CollegeFootballGame) in that week
    """
    grouped = defaultdict(list)
    for game in games:
        grouped[game.week].append(game)
    return dict(sorted(grouped.items()))


def load_initial_elo_ratings(path):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    initial_ratings = {}

    # sort the file by week
    raw = sorted(raw, key=lambda row: (row["week"], row["id"]))

    # extract the first pregame Elo rating for each team
    for row in raw:
        for side in ("home", "away"):
            team_id = row.get(f"{side}Id")
            pregame_elo = row.get(f"{side}PregameElo")
            if pregame_elo is not None:
                # only set the rating if it hasn't been set yet
                initial_ratings.setdefault(team_id, float(pregame_elo))
    return initial_ratings
