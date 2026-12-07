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

import matplotlib.pyplot as plt #plotting
import numpy as np #arrays, math functions
from scipy import stats #t-tests, regression

from load_data import FIG_DIR, load_games #cleaned data and figure folder

##Variables##

SPLIT_SEASON = 2019 #first season of the "recent" era

##Functions##


def analyze(df):
#Run t-tests and trend fit on home margin, return season table, trend, and metrics
    d = df[df["location"] == "Home"].copy() #remove neutral site games
    margin = d["result"] #home margin for each game

    one = stats.ttest_1samp(margin, 0, alternative="greater") #one-sample t-test, margin > 0
    ci = stats.t.interval(0.95, len(margin) - 1,
                          loc=margin.mean(), scale=stats.sem(margin)) #95% confidence interval

    early = d.loc[d["season"] < SPLIT_SEASON, "result"] #1999-2018 margins
    recent = d.loc[d["season"] >= SPLIT_SEASON, "result"] #2019-present margins
    two = stats.ttest_ind(early, recent, equal_var=False) #Welch t-test, early vs recent

    by_season = d.groupby("season").agg(
        mean_margin=("result", "mean"),
        home_win_pct=("home_win", "mean"),
        games=("result", "size"),
    ) #per-season averages
    by_season["home_win_pct"] *= 100 #convert to %
    trend = stats.linregress(by_season.index, by_season["mean_margin"]) #trend of margin over seasons

    metrics = {
        "games": len(d), #number of games
        "mean_home_margin": margin.mean(), #average home margin
        "CI95_low": ci[0], #CI lower bound
        "CI95_high": ci[1], #CI upper bound
        "home_win_pct": d["home_win"].mean() * 100, #home win %
        "one_sample_t": one.statistic, #one-sample t
        "one_sample_p": one.pvalue, #one-sample p-value
        f"mean_margin_pre{SPLIT_SEASON}": early.mean(), #early era average
        f"mean_margin_{SPLIT_SEASON}on": recent.mean(), #recent era average
        "welch_t": two.statistic, #Welch t
        "welch_p": two.pvalue, #Welch p-value
        "trend_pts_per_season": trend.slope, #trend slope
        "trend_p": trend.pvalue, #trend p-value
        "margin_2020": d.loc[d["season"] == 2020, "result"].mean(), #2020 average margin
        "home_win_pct_2020": d.loc[d["season"] == 2020, "home_win"].mean() * 100, #2020 home win %
    }
    return by_season, trend, metrics #season table, trend, results

##Plotting functions##


def plot(by_season, trend):
#Figure 2: home margin by season with trend, Figure 2b: home win % by season
    FIG_DIR.mkdir(exist_ok=True) #make figures folder if missing
    seasons = by_season.index.to_numpy() #season years
    colors = ["#d62728" if s == 2020 else "#1f77b4" for s in seasons] #2020 in red

    #Figure 2
    fig, ax = plt.subplots(figsize=(9, 4.5)) #new figure
    ax.bar(seasons, by_season["mean_margin"], color=colors) #average margin per season
    ax.plot(seasons, trend.slope * seasons + trend.intercept, "k--",
            label=f"Trend: {trend.slope:+.3f} pts/season") #trend line
    ax.axhline(0, color="k", lw=0.8) #zero line
    ax.set_xlabel("Season") #x axis label
    ax.set_ylabel("Average home margin (pts)") #y axis label
    ax.set_title("Figure 2: Home-Field Advantage by Season (2020 = red, few fans)") #title
    ax.legend() #legend
    fig.tight_layout() #fix labeling
    fig.savefig(FIG_DIR / "fig2_home_field_by_season.png", dpi=150) #save figure

    #Figure 2b
    fig, ax = plt.subplots(figsize=(9, 4)) #new figure
    ax.plot(seasons, by_season["home_win_pct"], marker="o") #home win % per season
    ax.axhline(50, color="k", lw=0.8, ls=":") #50% line
    ax.set_xlabel("Season") #x axis label
    ax.set_ylabel("Home win %") #y axis label
    ax.set_title("Figure 2b: Home Win Percentage by Season") #title
    fig.tight_layout() #fix labeling
    fig.savefig(FIG_DIR / "fig2b_home_win_pct.png", dpi=150) #save figure
    plt.close("all") #close figures

##Results table##

LABELS = { #metric key: (printed name, unit)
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
#Print and return results table for Question 2
    lines = [
        "Question 2: How big is home-field advantage, and has it changed over time?",
        "Method: one-sample t-test, Welch t-test (1999-2018 vs. 2019-present), "
        "linear trend",
        "-" * 72,
    ] #heading, method, divider
    for k, v in m.items(): #for each metric
        name, unit = LABELS[k] #printed name and unit
        if isinstance(v, float): #format numbers
            if k.endswith("_p") or k.startswith("p_"): #p-values
                v = "< 0.001" if v < 0.001 else f"{v:.3f}" #very small p-value shown as < 0.001
            else:
                v = f"{v:.3f}" #3 decimals
        lines.append(f"  {name:<26}: {v} {unit}") #add row
    lines.append("-" * 72) #divider
    text = "\n".join(lines) #combine rows
    print(text) #print table
    return text


if __name__ == "__main__": #run when file is executed
    by_season, trend, m = analyze(load_games()) #run analysis
    report(m) #print results
    plot(by_season, trend) #save figures
    print("Figures saved to figures/fig2_home_field_by_season.png and "
          "figures/fig2b_home_win_pct.png")
