from data import group_by_week, load_season
import yaml
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from elo import home_win_probability

def measure_schedule_validity(all_final_ratings, config_dir):
    for config_name, all_states in all_final_ratings.items():
        config_file_path = f"{config_dir}/{config_name}.yaml"
        with open(config_file_path, "r") as f:
            config = yaml.safe_load(f.read())

        y = []
        y_pred = []
        for idx, (year, raw_file) in enumerate(config["data"]["raw_files"].items()):
            games, _ = load_season(raw_file, year)
            grouped = group_by_week(games)
            print(f"Total games in {year}: {len(games)}")

            for week, games_in_week in grouped.items():
                for game in games_in_week:
                    home_rating = all_states[year][week][game.home_id]
                    away_rating = all_states[year][week][game.away_id]
                    predicted_home_win_prob = home_win_probability(home_rating, away_rating, game.neutral_site, config["ranking"]["home_advantage_elo"])
                    y.append(1 if game.home_points > game.away_points else 0)
                    y_pred.append(int(predicted_home_win_prob >= 0.5))

        # final evaluation metrics
        print(f"Config: {config_name}, balanced accuracy: {balanced_accuracy_score(y, y_pred):.2%}")
        print(f"Config: {config_name}, confusion matrix:\n{confusion_matrix(y, y_pred)}")
