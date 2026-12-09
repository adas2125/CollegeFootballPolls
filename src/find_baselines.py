import yaml

# Custom Imports
from data import load_season
from elo import ranking_k_factor

CONFIG_TEMPORAL = "configs/config_temporal_elo.yaml"
CONFIG_NONCONF = "configs/config_nonconf_elo.yaml"

def average_k(config_path):
    with open(config_path) as file:
        config = yaml.safe_load(file)

    if config_path == CONFIG_TEMPORAL:
        multiplier = config["ranking"].get("nonconference_multiplier", 1.0)
        assert multiplier == 1.0, "temporal should have the default multiplier"

    total_k = 0.0
    total_games = 0

    for year, path in config["data"]["raw_files"].items():
        games, _ = load_season(path, year)
        last_week = max(game.week for game in games)
        # add the k for each game
        for game in games:
            total_k += ranking_k_factor(game, last_week, config)
        total_games += len(games)
    return total_k / total_games


if __name__ == "__main__":
    print(f"Temporal model average K: {average_k(CONFIG_TEMPORAL):.5f}")
    print(f"Non-conference model average K: {average_k(CONFIG_NONCONF):.5f}")