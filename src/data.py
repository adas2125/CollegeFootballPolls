from game import CollegeFootballGame
from pathlib import Path
import json
from collections import defaultdict
from datetime import datetime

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
            conference_game=row.get("conferenceGame")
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

def kickoff_time(row):
        """sorting function helper for kickoff time"""
        return datetime.fromisoformat(row["startDate"].replace("Z", "+00:00")), row["id"]


def load_initial_elo_ratings(path, team_ids=None, default_rating=1500.0):
    """
    Arguments:
        - path (str): path to the game data
        - team_ids (set): if provided, these teams will be assigned ratings
        - default_rating (float): if a team does not have a Elo rating available, this will be used as the default
    Returns:
        - initial_ratings (dict): team_id -> Elo rating (float)
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))

    # filtering the completed regular season games
    regular_filter = [row for row in raw if row.get("seasonType") == "regular" and 
                      row.get("completed") and row.get("homeClassification") == "fbs" and 
                      row.get("awayClassification") == "fbs"] 

    initial_ratings = {}
    # extract the first pregame Elo rating for each team
    for row in sorted(regular_filter, key=kickoff_time):
        for side in ("home", "away"):
            is_fbs = row.get(f"{side}Classification") == "fbs"
            # skip non-fbs teams
            if not is_fbs:
                continue
            team_id = row.get(f"{side}Id")
            pregame_elo = row.get(f"{side}PregameElo")

            if pregame_elo is not None:
                # only set the rating if it hasn't been set yet
                initial_ratings.setdefault(team_id, float(pregame_elo))
            else:
                if team_id in initial_ratings:
                    continue
                print(f"[WARNING]: Missing pregame Elo for team {team_id}, setting to default!")
                initial_ratings.setdefault(team_id, float(default_rating))

    # ensure all teams in team_ids have a rating or set to default
    if team_ids is not None:
        dict_to_return = {}
        for team_id in team_ids:
            if team_id not in initial_ratings:
                print(f"[WARNING]: No initial rating found for team {team_id}, setting to default!")
            dict_to_return[team_id] = initial_ratings.get(team_id, float(default_rating))
        return dict_to_return

    return initial_ratings
