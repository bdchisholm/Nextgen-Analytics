"""
main.py - top-level script. Runs all three analyses, prints the results,
saves every figure to the figures/ folder and saves each question's
command-line output to the output/ folder.

Usage (from the nfl-repo folder):
    pip install -r requirements.txt
    python source/main.py
"""

import contextlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save figures to files without opening windows

import q1_point_spread
import q2_home_field
import q3_weather
from load_data import load_games

OUT_DIR = Path(__file__).resolve().parent.parent / "output"


def run(name, analyze, plot, report, figures, games):
    """Run one question, print its output and save it to output/<name>.txt."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        data, fit, metrics = analyze(games)
        report(metrics)
        plot(data, fit)
        print("Figures saved to " + " and ".join(f"figures/{f}" for f in figures))
    text = buf.getvalue()
    print(text)
    (OUT_DIR / f"{name}_output.txt").write_text(text)


def main():
    OUT_DIR.mkdir(exist_ok=True)
    games = load_games()
    print(f"Loaded {len(games)} completed regular-season games "
          f"({games['season'].min()}-{games['season'].max()})\n")

    run("q1", q1_point_spread.analyze, q1_point_spread.plot,
        q1_point_spread.report,
        ["fig1_spread_vs_margin.png", "fig1b_spread_error_hist.png"], games)
    run("q2", q2_home_field.analyze, q2_home_field.plot,
        q2_home_field.report,
        ["fig2_home_field_by_season.png", "fig2b_home_win_pct.png"], games)
    run("q3", q3_weather.analyze, q3_weather.plot,
        q3_weather.report,
        ["fig3_points_by_wind.png", "fig3b_temp_vs_total.png"], games)

    print("All figures are in figures/ and all outputs are in output/")


if __name__ == "__main__":
    main()
