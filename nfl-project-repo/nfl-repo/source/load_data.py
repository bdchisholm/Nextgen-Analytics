"""
load_data.py
Loads and cleans the nflverse games.csv file.

Every analysis script imports load_games() so all three questions
start from the same cleaned data.
"""

from pathlib import Path #file paths

import pandas as pd #data tables

##Variables##

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "games.csv" #path to games data
FIG_DIR = Path(__file__).resolve().parent.parent / "figures" #folder for saved figures

##Functions##


def load_games(regular_season_only=True):
#Load games.csv and return cleaned table of completed games
    """Return a cleaned DataFrame of completed NFL games.

    Cleaning steps:
      1. Drop games that have not been played yet (no score).
      2. Optionally keep only regular-season games (game_type == "REG").
      3. Add helper columns used by more than one question.
    """
    df = pd.read_csv(DATA_PATH) #read raw games file

    #1. Only games that have a final score
    df = df.dropna(subset=["home_score", "away_score"]).copy() #drop unplayed games

    #2. Regular season only (playoffs have different incentives)
    if regular_season_only:
        df = df[df["game_type"] == "REG"].copy() #keep regular season games

    #3. Helper columns
    #result = home_score - away_score (positive means the home team won)
    #spread_line = how many points the home team was favored by
    df["spread_error"] = df["result"] - df["spread_line"] #actual margin minus spread
    df["home_win"] = (df["result"] > 0).astype(int) #1 if home team won, else 0
    df["is_outdoor"] = df["roof"].isin(["outdoors", "open"]) #True for outdoor/open roof games

    return df #cleaned games table


if __name__ == "__main__": #run when file is executed
    games = load_games() #load cleaned games
    print(f"Loaded {len(games)} completed regular-season games "
          f"({games['season'].min()}-{games['season'].max()})") #number of games and season range
    print(games[["season", "home_team", "away_team", "result",
                 "spread_line", "total", "wind", "temp", "roof"]].head()) #preview first rows
