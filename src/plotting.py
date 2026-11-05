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
    ax = df.plot.bar(figsize=(14, 6), yerr=stds_to_plot, title="Top-12 playoff High EI (>5%) over 2022–2024 seasons")
    ax.set_xlabel("Matchweek relative to Final Season")
    ax.set_ylabel("Fraction of High-EI Games")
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
