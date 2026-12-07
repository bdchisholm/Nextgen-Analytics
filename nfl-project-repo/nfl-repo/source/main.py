"""
main.py - top-level script. Runs all three analyses, prints the results,
saves every figure to the figures/ folder and saves each question's
command-line output to the output/ folder.

Usage (from the nfl-repo folder):
    pip install -r requirements.txt
    python source/main.py
"""

import contextlib #redirect printed output
import io #in-memory text buffer
from pathlib import Path #file paths

import matplotlib #plotting backend

matplotlib.use("Agg") #save figures to files without opening windows

import q1_point_spread #Question 1: point spread
import q2_home_field #Question 2: home field advantage
import q3_weather #Question 3: weather
from load_data import load_games #cleaned games data

##Variables##

OUT_DIR = Path(__file__).resolve().parent.parent / "output" #folder for text outputs

##Functions##


def run(name, analyze, plot, report, figures, games):
#Run one question, print its output, and save it to a text file
    """Run one question, print its output and save it to output/<name>.txt."""
    buf = io.StringIO() #buffer to capture printed output
    with contextlib.redirect_stdout(buf): #send prints to buffer
        data, fit, metrics = analyze(games) #run analysis
        report(metrics) #print results table
        plot(data, fit) #save figures
        print("Figures saved to " + " and ".join(f"figures/{f}" for f in figures)) #list saved figures
    text = buf.getvalue() #captured output
    print(text) #show in terminal
    (OUT_DIR / f"{name}_output.txt").write_text(text) #save to output folder


def main():
#Load data once and run all three questions
    OUT_DIR.mkdir(exist_ok=True) #make output folder if missing
    games = load_games() #cleaned games table
    print(f"Loaded {len(games)} completed regular-season games "
          f"({games['season'].min()}-{games['season'].max()})\n") #number of games and season range

    run("q1", q1_point_spread.analyze, q1_point_spread.plot,
        q1_point_spread.report,
        ["fig1_spread_vs_margin.png", "fig1b_spread_error_hist.png"], games) #Question 1
    run("q2", q2_home_field.analyze, q2_home_field.plot,
        q2_home_field.report,
        ["fig2_home_field_by_season.png", "fig2b_home_win_pct.png"], games) #Question 2
    run("q3", q3_weather.analyze, q3_weather.plot,
        q3_weather.report,
        ["fig3_points_by_wind.png", "fig3b_temp_vs_total.png"], games) #Question 3

    print("All figures are in figures/ and all outputs are in output/")


if __name__ == "__main__": #run when file is executed
    main()
