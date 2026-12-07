"""
Question 1: How accurately does the pre-game point spread predict the
final margin of victory?

Method: least-squares linear fit (data fitting)
    result = m * spread_line + b

Metrics:
    - slope m and intercept b  (m ~ 1, b ~ 0 means the spread is unbiased)
    - correlation coefficient R and R^2
    - mean absolute error (MAE) and root-mean-square error (RMSE) of the spread
    - % of games where the favorite won outright
    - % of games decided within 3 / 7 points of the spread

Plots:
    - Figure 1: scatter of spread vs. final margin with the fitted line
    - Figure 1b: histogram of spread error (result - spread_line)
"""

import matplotlib.pyplot as plt #plotting
import numpy as np #arrays, math functions
from scipy import stats #linear regression

from load_data import FIG_DIR, load_games #cleaned data and figure folder

##Functions##


def analyze(df):
#Fit final margin vs spread and return data, fit, and metrics
    d = df.dropna(subset=["spread_line", "result"]) #games with a spread and result
    x, y = d["spread_line"].to_numpy(), d["result"].to_numpy() #spread (x) and final margin (y)

    fit = stats.linregress(x, y) #least-squares fit y = m*x + b
    err = y - x #spread error for each game
    non_pick = x != 0 #remove pick'em games (no favorite)
    favorite_won = np.sign(y[non_pick]) == np.sign(x[non_pick]) #True if favorite won

    metrics = {
        "games": len(d), #number of games
        "seasons": f"{d['season'].min()}-{d['season'].max()}", #season range
        "slope": fit.slope, #slope m
        "intercept": fit.intercept, #intercept b
        "R": fit.rvalue, #correlation coefficient
        "R2": fit.rvalue ** 2, #R squared
        "slope_p": fit.pvalue, #p-value of slope
        "mean_error": err.mean(), #average error (bias)
        "MAE": np.mean(np.abs(err)), #mean absolute error
        "median_abs_error": np.median(np.abs(err)), #median absolute error
        "RMSE": np.sqrt(np.mean(err ** 2)), #root-mean-square error
        "favorite_win_pct": favorite_won.mean() * 100, #% favorite won outright
        "within_3_pct": (np.abs(err) <= 3).mean() * 100, #% within 3 pts of spread
        "within_7_pct": (np.abs(err) <= 7).mean() * 100, #% within 7 pts of spread
    }
    return d, fit, metrics #data, fit, results

##Plotting functions##


def plot(d, fit):
#Figure 1: spread vs margin scatter, Figure 1b: spread error histogram
    FIG_DIR.mkdir(exist_ok=True) #make figures folder if missing
    x, y = d["spread_line"], d["result"] #spread and final margin

    #Figure 1
    fig, ax = plt.subplots(figsize=(7, 5)) #new figure
    ax.scatter(x, y, s=6, alpha=0.25, color="#1f77b4", label="Games") #one dot per game
    xs = np.linspace(x.min(), x.max(), 100) #x values for lines
    ax.plot(xs, fit.slope * xs + fit.intercept, color="#d62728", lw=2,
            label=f"Best fit: y = {fit.slope:.2f}x {fit.intercept:+.2f}  (R² = {fit.rvalue**2:.2f})") #best fit line
    ax.plot(xs, xs, "k--", lw=1, label="Perfect prediction (y = x)") #perfect prediction line
    ax.set_xlabel("Pre-game point spread (home team favored by, pts)") #x axis label
    ax.set_ylabel("Final margin (home - away, pts)") #y axis label
    ax.set_title("Figure 1: Point Spread vs. Final Margin") #title
    ax.legend() #legend
    fig.tight_layout() #fix labeling
    fig.savefig(FIG_DIR / "fig1_spread_vs_margin.png", dpi=150) #save figure

    #Figure 1b
    fig, ax = plt.subplots(figsize=(7, 4)) #new figure
    err = d["result"] - d["spread_line"] #spread error
    ax.hist(err, bins=np.arange(-50.5, 51.5, 2), color="#1f77b4") #histogram, 2 pt bins
    ax.axvline(0, color="k", lw=1) #zero error line
    mae = np.abs(err).mean() #mean absolute error
    for v in (-mae, mae): #lines at +/- MAE
        ax.axvline(v, color="#d62728", ls="--", lw=1)
    ax.text(mae + 1, ax.get_ylim()[1] * 0.9, f"MAE = {mae:.1f} pts",
            color="#d62728") #MAE label
    ax.set_xlabel("Spread error (final margin - spread, pts)") #x axis label
    ax.set_ylabel("Number of games") #y axis label
    ax.set_title("Figure 1b: Distribution of Point Spread Error") #title
    fig.tight_layout() #fix labeling
    fig.savefig(FIG_DIR / "fig1b_spread_error_hist.png", dpi=150) #save figure
    plt.close("all") #close figures

##Results table##

LABELS = { #metric key: (printed name, unit)
    "games": ("Games analyzed", ""),
    "seasons": ("Seasons", ""),
    "slope": ("Slope m", ""),
    "intercept": ("Intercept b", "pts"),
    "R": ("Correlation R", ""),
    "R2": ("R^2", ""),
    "slope_p": ("p-value (slope)", ""),
    "mean_error": ("Mean error (bias)", "pts"),
    "MAE": ("Mean absolute error", "pts"),
    "median_abs_error": ("Median absolute error", "pts"),
    "RMSE": ("Root-mean-square error", "pts"),
    "favorite_win_pct": ("Favorite won outright", "%"),
    "within_3_pct": ("Within 3 pts of spread", "%"),
    "within_7_pct": ("Within 7 pts of spread", "%"),
}


def report(m):
#Print results table for Question 1
    print("Question 1: How accurately does the point spread predict the final margin?") #heading
    print("Method: least-squares linear fit  result = m * spread_line + b") #method
    print("-" * 72) #divider
    for k, v in m.items(): #for each metric
        name, unit = LABELS[k] #printed name and unit
        if isinstance(v, float): #format numbers to 3 decimals
            v = ("< 0.001" if v < 0.001 else f"{v:.3f}") if k == "slope_p" else f"{v:.3f}" #very small p-value shown as < 0.001
        print(f"  {name:<26}: {v} {unit}") #print row
    print("-" * 72) #divider


if __name__ == "__main__": #run when file is executed
    d, fit, m = analyze(load_games()) #run analysis
    report(m) #print results
    plot(d, fit) #save figures
    print("Figures saved to figures/fig1_spread_vs_margin.png and "
          "figures/fig1b_spread_error_hist.png")
