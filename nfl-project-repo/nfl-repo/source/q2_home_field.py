"""
Question 2: How large is home-field advantage in the NFL, and has it
changed over time?

Data filter: regular season, location == "Home" (neutral-site games removed)

Methods (statistical analysis):
    - One-sample t-test:  H0: mean home margin = 0  vs.  H1: > 0
    - Two-sample (Welch) t-test: 1999-2018 vs. 2019-present home margin
    - Linear regression of season-average home margin on season (trend)
    - 95% confidence interval for the mean home margin

Metrics:
    - mean home margin (pts) and 95% CI
    - home win percentage
    - per-season mean home margin
    - t statistic and p-value for each test
    - slope of the trend line (pts per season)
    - 2020 season (few or no fans) home margin and home win %

Plots:
    - Figure 2: average home margin per season (bar) with trend line
      and the 2020 "no fans" season highlighted
    - Figure 2b: home win % per season
"""

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from load_data import FIG_DIR, load_games

SPLIT_SEASON = 2019  # first season of the "recent" era


def analyze(df):
    d = df[df["location"] == "Home"].copy()
    margin = d["result"]

    one = stats.ttest_1samp(margin, 0, alternative="greater")
    ci = stats.t.interval(0.95, len(margin) - 1,
                          loc=margin.mean(), scale=stats.sem(margin))

    early = d.loc[d["season"] < SPLIT_SEASON, "result"]
    recent = d.loc[d["season"] >= SPLIT_SEASON, "result"]
    two = stats.ttest_ind(early, recent, equal_var=False)

    by_season = d.groupby("season").agg(
        mean_margin=("result", "mean"),
        home_win_pct=("home_win", "mean"),
        games=("result", "size"),
    )
    by_season["home_win_pct"] *= 100
    trend = stats.linregress(by_season.index, by_season["mean_margin"])

    metrics = {
        "games": len(d),
        "mean_home_margin": margin.mean(),
        "CI95_low": ci[0],
        "CI95_high": ci[1],
        "home_win_pct": d["home_win"].mean() * 100,
        "one_sample_t": one.statistic,
        "one_sample_p": one.pvalue,
        f"mean_margin_pre{SPLIT_SEASON}": early.mean(),
        f"mean_margin_{SPLIT_SEASON}on": recent.mean(),
        "welch_t": two.statistic,
        "welch_p": two.pvalue,
        "trend_pts_per_season": trend.slope,
        "trend_p": trend.pvalue,
        "margin_2020": d.loc[d["season"] == 2020, "result"].mean(),
        "home_win_pct_2020": d.loc[d["season"] == 2020, "home_win"].mean() * 100,
    }
    return by_season, trend, metrics


def plot(by_season, trend):
    FIG_DIR.mkdir(exist_ok=True)
    seasons = by_season.index.to_numpy()
    colors = ["#d62728" if s == 2020 else "#1f77b4" for s in seasons]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.bar(seasons, by_season["mean_margin"], color=colors)
    ax.plot(seasons, trend.slope * seasons + trend.intercept, "k--",
            label=f"Trend: {trend.slope:+.3f} pts/season")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("Season")
    ax.set_ylabel("Average home margin (pts)")
    ax.set_title("Figure 2: Home-Field Advantage by Season (2020 = red, few fans)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_home_field_by_season.png", dpi=150)

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(seasons, by_season["home_win_pct"], marker="o")
    ax.axhline(50, color="k", lw=0.8, ls=":")
    ax.set_xlabel("Season")
    ax.set_ylabel("Home win %")
    ax.set_title("Figure 2b: Home Win Percentage by Season")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2b_home_win_pct.png", dpi=150)
    plt.close("all")


LABELS = {
    "games": ("Games analyzed", ""),
    "mean_home_margin": ("Mean home margin", "pts"),
    "CI95_low": ("95% CI lower bound", "pts"),
    "CI95_high": ("95% CI upper bound", "pts"),
    "home_win_pct": ("Home win percentage", "%"),
    "one_sample_t": ("One-sample t", ""),
    "one_sample_p": ("p-value (margin > 0)", ""),
    f"mean_margin_pre{SPLIT_SEASON}": (f"Mean margin 1999-{SPLIT_SEASON - 1}", "pts"),
    f"mean_margin_{SPLIT_SEASON}on": (f"Mean margin {SPLIT_SEASON}-present", "pts"),
    "welch_t": ("Welch t (early vs. recent)", ""),
    "welch_p": ("p-value (early vs. recent)", ""),
    "trend_pts_per_season": ("Trend slope", "pts/season"),
    "trend_p": ("p-value (trend)", ""),
    "margin_2020": ("2020 mean home margin", "pts"),
    "home_win_pct_2020": ("2020 home win percentage", "%"),
}


def report(m):
    lines = [
        "Question 2: How big is home-field advantage, and has it changed over time?",
        "Method: one-sample t-test, Welch t-test (1999-2018 vs. 2019-present), "
        "linear trend",
        "-" * 72,
    ]
    for k, v in m.items():
        name, unit = LABELS[k]
        if isinstance(v, float):
            if k.endswith("_p") or k.startswith("p_"):
                v = "< 0.001" if v < 0.001 else f"{v:.3f}"
            else:
                v = f"{v:.3f}"
        lines.append(f"  {name:<26}: {v} {unit}")
    lines.append("-" * 72)
    text = "\n".join(lines)
    print(text)
    return text


if __name__ == "__main__":
    by_season, trend, m = analyze(load_games())
    report(m)
    plot(by_season, trend)
    print("Figures saved to figures/fig2_home_field_by_season.png and "
          "figures/fig2b_home_win_pct.png")
