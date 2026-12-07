# Predicting NFL Outcomes Using Historical Statistics and Python

## Team Name and Contributors

Team: NEXTGEN ANALYTICS

Members: Dylan Bedois, Brian Chisholm

## Objective and Motivation

We are attempting to estimate the results and certain team-specific statistics of NFL games using past NFL data and observing patterns in game outcomes.

### Dataset

NFL games file (games.csv) from nflverse: https://github.com/nflverse/nfldata/blob/master/data/games.csv. The dataset contains every NFL game since 1999 with final scores, the point spread, home or neutral site, roof type, and temperature and wind at kickoff.

### Questions

**Q1: How accurately does the point spread predict the final margin?**
Expected answer: a best-fit line and the typical error in points.

**Q2: How big is home-field advantage, and has it changed over time?**
Expected answer: average home margin in points and whether it has shrunk.

**Q3: How do wind and temperature affect total points in outdoor games?**
Expected answer: points lost per mph of wind and per degree.

The benefit from these answers is the introduction of a baseline for predicting games and determination in which factors matter.

## Implementation Details

All questions use completed regular-season games only.

Python packages: pandas, NumPy, SciPy, Matplotlib.

### How to Run

From the `nfl-repo` folder:

```
pip install -r requirements.txt
python source/main.py
```

`main.py` runs all three questions, prints the results, saves every figure to `figures/` and saves each question's output to `output/` (`q1_output.txt`, `q2_output.txt`, `q3_output.txt`). Each question can also be run by itself from the `source/` folder, for example `python q2_home_field.py`.

### Q1: Point Spread Accuracy

- Method: linear regression of final margin vs point spread
- Metrics: slope, intercept, R^2, average error (pts), % of games the favorite won
- Plot: scatter plot of spread vs. final margin with best-fit line

### Q2: Home-Field Advantage

- Method: t-test of whether average home margin is greater than 0; t-test comparing 1999–2018 to 2019–present
- Metrics: average home margin with 95% confidence interval, home win %, p-values, trend in points per season, 2020 (few or no fans) season
- Plots: bar chart of average home margin by season with trend line; home win % by season

### Q3: Weather and Scoring

- Method: regression of total points on wind and temperature (outdoor games only); t-test of windy (15+ mph) vs. calm games
- Metrics: points per mph of wind, points per degree, R², p-values
- Control check: compare actual total points to the betting over/under line to see whether the line already accounts for wind
- Plots: bar chart of average total points by wind speed; scatter plot of temperature vs. total points

## Results

### Q1: Point Spread Accuracy

Code: [`source/q1_point_spread.py`](source/q1_point_spread.py) (data loading and cleaning in [`source/load_data.py`](source/load_data.py)). Run it from the `source/` folder with `python q1_point_spread.py`.

Command-line output (also saved in [`output/q1_output.txt`](output/q1_output.txt)):

```
Question 1: How accurately does the point spread predict the final margin?
Method: least-squares linear fit  result = m * spread_line + b
------------------------------------------------------------------------
  Games analyzed            : 7102
  Seasons                   : 1999-2026
  Slope m                   : 1.051
  Intercept b               : -0.073 pts
  Correlation R             : 0.431
  R^2                       : 0.186
  p-value (slope)           : < 0.001
  Mean error (bias)         : 0.038 pts
  Mean absolute error       : 10.248 pts
  Median absolute error     : 8.000 pts
  Root-mean-square error    : 13.167 pts
  Favorite won outright     : 66.544 %
  Within 3 pts of spread    : 21.487 %
  Within 7 pts of spread    : 45.480 %
------------------------------------------------------------------------
Figures saved to figures/fig1_spread_vs_margin.png and figures/fig1b_spread_error_hist.png
```

![Figure 1: Point spread vs. final margin](figures/fig1_spread_vs_margin.png)

![Figure 1b: Distribution of point spread error](figures/fig1b_spread_error_hist.png)

Findings:

- **Best-fit line:** final margin = 1.05 × spread − 0.07. This is almost the same as a perfect prediction (y = x), and the average error is only +0.04 points, so the spread does not lean toward home or away teams.
- **Typical error:** the spread misses the final margin by 10.2 points on average (median 8 points, RMSE 13.2 points). Only 21.5% of games finish within 3 points of the spread and 45.5% within 7 points.
- **Strength of fit:** the slope is highly significant (p < 0.001), but R² = 0.186, so the spread explains only about 19% of the variation in final margins.
- **Favorites:** the favored team won outright in 66.5% of games.
- **Error distribution (Figure 1b):** centered on 0 and roughly bell-shaped, which confirms there is no systematic bias.

### Q2: Home-Field Advantage

Code: [`source/q2_home_field.py`](source/q2_home_field.py). Run it from the `source/` folder with `python q2_home_field.py`. Neutral-site games (international and other neutral venues) are removed, leaving 7,029 games.

Command-line output (also saved in [`output/q2_output.txt`](output/q2_output.txt)):

```
Question 2: How big is home-field advantage, and has it changed over time?
Method: one-sample t-test, Welch t-test (1999-2018 vs. 2019-present), linear trend
------------------------------------------------------------------------
  Games analyzed            : 7029 
  Mean home margin          : 2.246 pts
  95% CI lower bound        : 1.906 pts
  95% CI upper bound        : 2.587 pts
  Home win percentage       : 56.068 %
  One-sample t              : 12.929 
  p-value (margin > 0)      : < 0.001 
  Mean margin 1999-2018     : 2.555 pts
  Mean margin 2019-present  : 1.450 pts
  Welch t (early vs. recent): 2.890 
  p-value (early vs. recent): 0.004 
  Trend slope               : -0.054 pts/season
  p-value (trend)           : 0.012 
  2020 mean home margin     : 0.138 pts
  2020 home win percentage  : 50.198 %
------------------------------------------------------------------------
Figures saved to figures/fig2_home_field_by_season.png and figures/fig2b_home_win_pct.png
```

![Figure 2: Home-field advantage by season](figures/fig2_home_field_by_season.png)

![Figure 2b: Home win percentage by season](figures/fig2b_home_win_pct.png)

Findings:

- **Size of home-field advantage:** home teams win by 2.25 points on average (95% CI: 1.91 to 2.59 points) and win 56.1% of games. The one-sample t-test confirms the margin is greater than 0 (t = 12.9, p < 0.001).
- **Change over time:** the average home margin fell from 2.56 points in 1999–2018 to 1.45 points in 2019–present, a drop of about 1.1 points. The Welch t-test shows this difference is significant (p = 0.004).
- **Trend (Figure 2):** the season-by-season trend line drops about 0.05 points per season (p = 0.012), or roughly 1.4 points over the 28 seasons.
- **2020 season (few or no fans):** the home margin was only 0.14 points and home teams won 50.2% of games, which is basically no home-field advantage. This supports the idea that crowds are a large part of the advantage.
- **Home win % (Figure 2b):** home win % was between 53% and 62% in every season before 2019, but has been between 50% and 57% in every season since.
- **Note:** the 2026 season is only partly complete (128 games), so its bar in Figure 2 is less reliable than the others.

### Q3: Weather and Scoring

Code: [`source/q3_weather.py`](source/q3_weather.py). Run it from the `source/` folder with `python q3_weather.py`. Only outdoor and open-roof games with wind and temperature recorded are used (5,024 games).

Command-line output (also saved in [`output/q3_output.txt`](output/q3_output.txt)):

```
Question 3: How do wind and temperature affect total points in outdoor games?
Method: multiple linear regression  total = b0 + b1*wind + b2*temp
------------------------------------------------------------------------
  Games analyzed                : 5024 
  Intercept b0                  : 45.610 pts
  Wind coefficient b1           : -0.253 pts/mph
  Temperature coefficient b2    : -0.004 pts/deg F
  p-value (wind)                : < 0.001 
  p-value (temperature)         : 0.762 
  R^2                           : 0.009 
  Correlation r (wind)          : -0.095 
  Correlation r (temperature)   : 0.006 
  Mean total, windy (15+ mph)   : 40.421 pts
  Mean total, calm (< 15 mph)   : 43.682 pts
  Windy games                   : 649 
  Welch t (windy vs. calm)      : -5.426 
  p-value (windy vs. calm)      : < 0.001 
  Over/under line vs. wind      : -0.082 pts/mph
  p-value (line vs. wind)       : < 0.001 
  Actual - line vs. wind        : -0.170 pts/mph
  p-value (actual - line)       : < 0.001 
  Went under, windy games       : 56.231 %
  Went under, calm games        : 50.023 %
------------------------------------------------------------------------
Figures saved to figures/fig3_points_by_wind.png and figures/fig3b_temp_vs_total.png
```

![Figure 3: Total points by wind speed](figures/fig3_points_by_wind.png)

![Figure 3b: Temperature vs. total points](figures/fig3b_temp_vs_total.png)

Findings:

- **Wind:** each 1 mph of wind lowers total points by about 0.25 points (p < 0.001), so a 20 mph wind costs about 5 points compared to a calm day.
- **Windy vs. calm games (Figure 3):** games with 15+ mph wind average 40.4 total points compared to 43.7 for calm games, a difference of 3.3 points (Welch t-test p < 0.001). Average points drop in every wind bin, from 44.7 at 0–4 mph to 39.9 at 20+ mph.
- **Temperature (Figure 3b):** temperature has no measurable effect on scoring (−0.004 points per degree, p = 0.76). The fitted line is almost flat.
- **Strength of fit:** R² = 0.009, so weather explains less than 1% of the variation in total points. Wind matters on average, but most of the scoring in a game comes from other factors.
- **Over/under check:** the betting over/under line does drop in windy games, but only by about 0.08 points per mph, while actual scoring drops by about 0.25. Because of this, the actual total falls further below the line as wind increases (−0.17 points per mph, p < 0.001), and windy games went under the line 56.2% of the time compared to 50.0% for calm games. The betting market only partly accounts for wind.

## Conclusions

**Q1:** The point spread is an accurate predictor on average, since its best-fit line nearly matches y = x, but it is not precise for any single game, missing by about 10 points on a typical game. This gives us a baseline for predicting games: any model we build should be compared against the spread and would need an average error below about 10.2 points to beat it. Because the spread explains only about 19% of the variation in final margins, most of the outcome comes from factors the spread does not capture, which is what Q2 (home field) and Q3 (weather) will examine.

**Q2:** Home-field advantage is real but small, worth about 2.2 points per game and a 56% home win rate across 1999–2026. It has shrunk over time, from about 2.6 points before 2019 to about 1.5 points since, and it almost disappeared in 2020 when stadiums had few or no fans. A prediction model should give the home team about 1.5 points today, not the traditional 3 points.

**Q3:** Wind lowers scoring, by about 0.25 points per mph or about 3.3 points in games with 15+ mph wind, while temperature has no measurable effect. Weather explains less than 1% of the variation in total points, so it is a small adjustment rather than a main factor. The betting over/under only partly accounts for wind, so wind is a factor that adds information beyond the betting line for predicting total points.

**Overall:** The point spread is a good baseline for predicting games, but it misses by about 10 points on a typical game. Home field (about 1.5 points today) and wind (about 0.25 points per mph) are both measurable effects, but each is small compared to the normal game-to-game variation in NFL scores.

## Actions That Need to Be Completed

- [x] Q1: code, command-line output, plots, results and conclusions
- [x] Q2: code, command-line output, plots, results and conclusions
- [x] Q3: code, command-line output, plots, results and conclusions
- [ ] Final report and presentation

## References

- nflverse games.csv: https://github.com/nflverse/nfldata
- SciPy, pandas, NumPy, and Matplotlib documentation
