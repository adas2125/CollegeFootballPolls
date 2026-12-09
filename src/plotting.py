import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

def plot_distribution(all_game_rows, output_dir):
    """
    Plotting the percentage of high EI games. A game is considered to have
    high EI if the event importance for either team exceeds 0.05. 
    TODO: fix the artificial 0.05 threshold.
    Arguments:
        - all_game_rows (dict): maps name of configuration to game rows (list of dicts), over all seasons
        - output_dir (Path): where the plot is saved
    """
    weeks = list(range(-10, 1))

    data_to_plot = {}
    stds_to_plot = {}

    for config_label, game_rows in all_game_rows.items():
        game_rows_by_year = {}

        # for the given configuration, add games partitioned by year
        for row in game_rows:
            # get the year of the game
            year = row["season"]
            if year not in game_rows_by_year:
                game_rows_by_year[year] = []
            game_rows_by_year[year].append(row)

        # data_to_plot will store 
        values_to_plot = []
        for year in sorted(game_rows_by_year):
            pct_over_weeks = []
            for week in weeks:
                # getting all the eis for games in the given week and year
                all_eis = [
                    max(row["ei_home"], row["ei_away"]) > 0.05
                    for row in game_rows_by_year[year]
                    if row["relative_week"] == week
                ]
                total_games = [
                    row["relative_week"] == week
                    for row in game_rows_by_year[year]
                ]
                all_eis_count = sum(all_eis)
                total_games_count = sum(total_games)
                assert total_games_count > 0, "No games found for this week/year"
                high_importance_game_pct = all_eis_count / total_games_count
                pct_over_weeks.append(high_importance_game_pct)
    
            values_to_plot.append(pct_over_weeks)

        # structure of values_to_plot is list of years, each containing list of high EI percentages per week for that year
        means_across_years = np.array(values_to_plot).mean(axis=0)
        stds_across_years = np.array(values_to_plot).std(axis=0)
        data_to_plot[config_label] = means_across_years
        stds_to_plot[config_label] = stds_across_years

    # plotting logic
    df = pd.DataFrame(data_to_plot, index=weeks)
    ax = df.plot.bar(figsize=(14, 6), yerr=stds_to_plot, capsize=3,)
    ax.set_title("Top-12 playoff High EI (>5%) over 2022–2024 seasons", fontsize=16)
    ax.set_xlabel("Matchweek relative to Final Season", fontsize=14)
    ax.set_ylabel("Fraction of High-EI Games", fontsize=14)
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(fontsize=12)
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.set_axisbelow(True)
    plt.tight_layout()
    plt.savefig(output_dir / "ei_distribution_comparison.png", dpi=180)
    plt.close()

def plot_distribution_boxplot(all_game_rows, output_dir):
    """
    Plots the distributtion of EI for the top-25 ranked teams per week.
    """
    weeks = list(range(-10, 1))
    data_to_plot = []

    for config_label, game_rows in all_game_rows.items():
        for row in game_rows:
            week = row.get("relative_week")
            if week in weeks:
                # add the home EI for this week if it was in the top-25 preweek rank
                if row["home_preweek_rank"] <= 25:
                    data_to_plot.append({
                        "config": config_label,
                        "week": week,
                        "ei": row["ei_home"]
                    })
    
                if row["away_preweek_rank"] <= 25:
                    # add the away EI
                    data_to_plot.append({
                        "config": config_label,
                        "week": week,
                        "ei": row["ei_away"]
                    })

    df = pd.DataFrame(data_to_plot, columns=["config", "week", "ei"])
    plt.figure(figsize=(14, 6))
    ax = sns.boxplot(x="week", y="ei", hue="config", data=df)
    plt.title("Top-12 playoff EI distribution for Top 25 teams")
    plt.xlabel("Matchweek relative to Final Season")
    plt.ylabel("EI")
    plt.ylim(0, 1)
    ax.set_yscale("function", functions=(np.sqrt, np.square))
    plt.savefig(output_dir / "ei_distribution_boxplot.png", dpi=180)
    plt.close()


def calculate_late_shares(all_game_rows):
    """Calculate EI shares across late-game and non-conference games."""
    results = []
    for config_name, game_rows in all_game_rows.items():
        games = pd.DataFrame(game_rows)
        # using the higher EI of the two teams to summarize the games
        games["game_ei"] = games[["ei_home", "ei_away"]].max(axis=1)
        for season, season_games in games.groupby("season"):
            total_games = len(season_games)
            total_ei = season_games["game_ei"].sum()

            # non-conference share
            nonconference_games = season_games[season_games["conference_game"] == False]
            nonconference_ei = nonconference_games["game_ei"].sum()
            nonconference_ei_share = (nonconference_ei / total_ei) * 100

            # late-season share
            late_games = season_games[season_games["relative_week"].between(-2, 0)]
            total_late_games = len(late_games)
            late_ei = late_games["game_ei"].sum()
            late_ei_share = (late_ei / total_ei) * 100

            results.append({
                "config": config_name, 
                "season": season,
                "total_games": total_games, "late_games": total_late_games, "nonconf_games": len(nonconference_games),
                "late_share_pct": late_ei_share, "nonconf_ei_share_pct": nonconference_ei_share,
            })

    return pd.DataFrame(results)

if __name__ == "__main__":
    # DEBUG
    OUTPUT_DIR = Path("output")

    # CONFIGS_TO_ANALYZE = ['Temporal Elo', 'Nonconference Elo', 'Static Elo (Nonconference Baseline)', 'Static Elo (Temporal Baseline)']
    CONFIGS_TO_ANALYZE = ['Temporal Elo', 'Static Elo (Temporal Baseline)']
    # CONFIGS_TO_ANALYZE = ['Nonconference Elo', 'Static Elo (Nonconference Baseline)']

    # read in the all_game_rows
    with open(OUTPUT_DIR / "all_game_rows.json", "r") as f:
        all_game_rows = json.load(f)
    
    # filter all_game_rows to only include the configs we want to analyze
    all_game_rows = {k: v for k, v in all_game_rows.items() if k in CONFIGS_TO_ANALYZE}
    
    df = calculate_late_shares(all_game_rows)
    plot_distribution(all_game_rows, OUTPUT_DIR)
    plot_distribution_boxplot(all_game_rows, OUTPUT_DIR)
    print(df.groupby("config").mean(numeric_only=True))
