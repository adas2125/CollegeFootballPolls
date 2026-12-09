from dataclasses import dataclass

@dataclass
class CollegeFootballGame:
    year: int
    week: int
    game_id: int
    start_date: str
    neutral_site: bool
    home_id: int
    home_team: str
    home_points: int
    away_id: int
    away_team: str
    away_points: int
    conference_game: bool
