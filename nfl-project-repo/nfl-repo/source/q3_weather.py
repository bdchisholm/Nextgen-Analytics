"""
Question 3: How do wind speed and temperature at kickoff affect the total
points scored in outdoor games?

Data filter: regular season, roof in {"outdoors", "open"},
             wind and temp not missing

Methods (statistical analysis + data fitting):
    - Multiple linear regression:  total = b0 + b1*wind + b2*temp
      (solved with numpy least squares; statsmodels gives p-values)
    - Two-sample (Welch) t-test: windy (>= 15 mph) vs. calm (< 15 mph)
    - Pearson correlation of total with wind and with temp
    - Control check: compare total to total_line (the betting over/under)
      to see whether the betting market already prices in weather

Metrics:
    - regression coefficients (pts per mph, pts per deg F), R^2, p-values
    - mean total points for windy vs. calm games, t and p
    - Pearson r for each weather variable
    - over/under line vs. wind (pts per mph), actual - line vs. wind,
      and % of games that went under for windy vs. calm games

Plots:
    - Figure 3: average total points by wind-speed bin (bar with error bars)
    - Figure 3b: scatter of temperature vs. total with fitted line
"""

import matplotlib.pyplot as plt #plotting
import numpy as np #arrays, least squares
import pandas as pd #binning wind speeds
from scipy import stats #t-tests, regression, correlation

from load_data import FIG_DIR, load_games #cleaned data and figure folder

##Variables##

WINDY_MPH = 15 #windy game threshold [mph]

##Functions##


def analyze(df):
#Fit total points vs wind and temp, run t-test and over/under check, return data, coefficients, and metrics
    d = df[df["is_outdoor"]].dropna(subset=["wind", "temp", "total"]).copy() #outdoor games with weather data

    #Multiple linear regression with numpy least squares
    X = np.column_stack([np.ones(len(d)), d["wind"], d["temp"]]) #columns: 1, wind, temp
    y = d["total"].to_numpy() #total points
    coef, *_ = np.linalg.lstsq(X, y, rcond=None) #b0, b1, b2
    y_hat = X @ coef #predicted totals
    r2 = 1 - np.sum((y - y_hat) ** 2) / np.sum((y - y.mean()) ** 2) #R squared

    #Standard errors and p-values for each coefficient
    n, k = X.shape #number of games, number of coefficients
    sigma2 = np.sum((y - y_hat) ** 2) / (n - k) #residual variance
    se = np.sqrt(np.diag(sigma2 * np.linalg.inv(X.T @ X))) #standard errors
    pvals = 2 * stats.t.sf(np.abs(coef / se), n - k) #two-sided p-values

    windy = d.loc[d["wind"] >= WINDY_MPH, "total"] #totals in windy games
    calm = d.loc[d["wind"] < WINDY_MPH, "total"] #totals in calm games
    tt = stats.ttest_ind(windy, calm, equal_var=False) #Welch t-test, windy vs calm

    #Control check: does the betting over/under already price in wind?
    #If the market accounts for wind, the miss (total - total_line)
    #should not depend on wind speed.
    b = d.dropna(subset=["total_line"]) #games with an over/under line
    miss = b["total"] - b["total_line"] #actual minus line
    line_fit = stats.linregress(b["wind"], b["total_line"]) #line vs wind
    miss_fit = stats.linregress(b["wind"], miss) #miss vs wind
    b_windy = b["wind"] >= WINDY_MPH #True for windy games
    decided = miss != 0 #pushes removed
    under_windy = (miss[b_windy & decided] < 0).mean() * 100 #% under, windy games
    under_calm = (miss[~b_windy & decided] < 0).mean() * 100 #% under, calm games

    metrics = {
        "games": len(d), #number of games
        "intercept": coef[0], #b0
        "pts_per_mph_wind": coef[1], #b1
        "pts_per_degF": coef[2], #b2
        "p_wind": pvals[1], #wind p-value
        "p_temp": pvals[2], #temp p-value
        "R2": r2, #R squared
        "r_wind": stats.pearsonr(d["wind"], d["total"])[0], #correlation with wind
        "r_temp": stats.pearsonr(d["temp"], d["total"])[0], #correlation with temp
        "mean_total_windy": windy.mean(), #average total, windy
        "mean_total_calm": calm.mean(), #average total, calm
        "n_windy": len(windy), #number of windy games
        "welch_t": tt.statistic, #Welch t
        "welch_p": tt.pvalue, #Welch p-value
        "line_pts_per_mph": line_fit.slope, #line slope vs wind
        "line_p": line_fit.pvalue, #line p-value
        "miss_pts_per_mph": miss_fit.slope, #miss slope vs wind
        "miss_p": miss_fit.pvalue, #miss p-value
        "under_pct_windy": under_windy, #% under, windy
        "under_pct_calm": under_calm, #% under, calm
    }
    return d, coef, metrics #data, coefficients, results

##Plotting functions##


def plot(d, coef):
#Figure 3: total points by wind bin, Figure 3b: temperature vs total with fit
    FIG_DIR.mkdir(exist_ok=True) #make figures folder if missing

    #Figure 3
    bins = [0, 5, 10, 15, 20, 100] #wind bin edges [mph]
    labels = ["0-4", "5-9", "10-14", "15-19", "20+"] #wind bin labels
    d["wind_bin"] = pd.cut(d["wind"], bins=bins, labels=labels, right=False) #assign each game a bin
    g = d.groupby("wind_bin", observed=True)["total"] #totals grouped by bin
    means, sems, counts = g.mean(), g.sem(), g.size() #mean, standard error, count per bin

    fig, ax = plt.subplots(figsize=(7, 4.5)) #new figure
    ax.bar(means.index.astype(str), means, yerr=1.96 * sems, capsize=4,
           color="#1f77b4") #bars with 95% CI error bars
    for i, (m, c) in enumerate(zip(means, counts)): #label each bar with game count
        ax.text(i, 1, f"n={c}", ha="center", color="white", fontsize=9)
    ax.set_xlabel("Wind speed at kickoff (mph)") #x axis label
    ax.set_ylabel("Average combined points") #y axis label
    ax.set_title("Figure 3: Total Points by Wind Speed (outdoor games, 95% CI)") #title
    fig.tight_layout() #fix labeling
    fig.savefig(FIG_DIR / "fig3_points_by_wind.png", dpi=150) #save figure

    #Figure 3b
    fig, ax = plt.subplots(figsize=(7, 4.5)) #new figure
    ax.scatter(d["temp"], d["total"], s=6, alpha=0.25) #one dot per game
    t = np.linspace(d["temp"].min(), d["temp"].max(), 100) #temperatures for fit line
    ax.plot(t, coef[0] + coef[1] * d["wind"].mean() + coef[2] * t,
            color="#d62728", lw=2, label="Regression (wind held at mean)") #fit line, wind at average
    ax.set_xlabel("Temperature at kickoff (deg F)") #x axis label
    ax.set_ylabel("Combined points") #y axis label
    ax.set_title("Figure 3b: Temperature vs. Total Points") #title
    ax.legend() #legend
    fig.tight_layout() #fix labeling
    fig.savefig(FIG_DIR / "fig3b_temp_vs_total.png", dpi=150) #save figure
    plt.close("all") #close figures

##Results table##

LABELS = { #metric key: (printed name, unit)
    "games": ("Games analyzed", ""),
    "intercept": ("Intercept b0", "pts"),
    "pts_per_mph_wind": ("Wind coefficient b1", "pts/mph"),
    "pts_per_degF": ("Temperature coefficient b2", "pts/deg F"),
    "p_wind": ("p-value (wind)", ""),
    "p_temp": ("p-value (temperature)", ""),
    "R2": ("R^2", ""),
    "r_wind": ("Correlation r (wind)", ""),
    "r_temp": ("Correlation r (temperature)", ""),
    "mean_total_windy": (f"Mean total, windy ({WINDY_MPH}+ mph)", "pts"),
    "mean_total_calm": (f"Mean total, calm (< {WINDY_MPH} mph)", "pts"),
    "n_windy": ("Windy games", ""),
    "welch_t": ("Welch t (windy vs. calm)", ""),
    "welch_p": ("p-value (windy vs. calm)", ""),
    "line_pts_per_mph": ("Over/under line vs. wind", "pts/mph"),
    "line_p": ("p-value (line vs. wind)", ""),
    "miss_pts_per_mph": ("Actual - line vs. wind", "pts/mph"),
    "miss_p": ("p-value (actual - line)", ""),
    "under_pct_windy": ("Went under, windy games", "%"),
    "under_pct_calm": ("Went under, calm games", "%"),
}


def report(m):
#Print and return results table for Question 3
    lines = [
        "Question 3: How do wind and temperature affect total points in outdoor games?",
        "Method: multiple linear regression  total = b0 + b1*wind + b2*temp",
        "-" * 72,
    ] #heading, method, divider
    for k, v in m.items(): #for each metric
        name, unit = LABELS[k] #printed name and unit
        if isinstance(v, float): #format numbers
            if k.endswith("_p") or k.startswith("p_"): #p-values
                v = "< 0.001" if v < 0.001 else f"{v:.3f}" #very small p-value shown as < 0.001
            else:
                v = f"{v:.3f}" #3 decimals
        lines.append(f"  {name:<30}: {v} {unit}") #add row
    lines.append("-" * 72) #divider
    text = "\n".join(lines) #combine rows
    print(text) #print table
    return text


if __name__ == "__main__": #run when file is executed
    d, coef, m = analyze(load_games()) #run analysis
    report(m) #print results
    plot(d, coef) #save figures
    print("Figures saved to figures/fig3_points_by_wind.png and "
          "figures/fig3b_temp_vs_total.png")
