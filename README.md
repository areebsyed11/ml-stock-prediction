# Do Machine Learning Models Really Beat a Random Walk?

A leakage-free re-evaluation of stock price prediction.

Many published stock-prediction studies report near-perfect results (R² ≈ 0.99). This project shows that most of that comes from **data leakage** and **missing baselines**, then rebuilds the pipeline properly.

**Group:** 22K-4031 Arbaz Hassan Narejo · 22K-4042 Areeb Hussain · 22K-8721 Attaullah
Machine Learning course project, FAST-NUCES Karachi, Fall 2026.

## What the notebook does

1. **Replicates the "paper-style" setup**: same-day targets and a scaler fit on all data. It gets R² ≈ 0.99, but so does a no-skill "tomorrow = today" forecast.
2. **Builds a leakage-free pipeline**: next-day targets, 22 features that use only past data, tuning with `TimeSeriesSplit`, and walk-forward validation with an expanding window.
3. **Evaluates honestly**: naive baselines, the Diebold–Mariano test, classification metrics, binomial tests against the always-up baseline, and a trading backtest with transaction costs.
4. **Interprets the results**: feature importance and a demo next-day forecast.

Models: Ridge, Logistic Regression, SVR/SVC, Random Forest, XGBoost and MLP, on AAPL, MSFT, GOOGL, AMZN and JPM from 2015 to 2026. The S&P 500 and VIX are used as market-context features.

## Key results

Out-of-sample, walk-forward test period (March 2022 – November 2026), averaged over the five stocks:

| | Result |
|---|---|
| Leaky "paper-style" linear regression | R² = 0.998 |
| No-skill "tomorrow = today" forecast | R² = 0.984 |
| Best ML return model vs random walk | No model significantly better on any stock (Diebold–Mariano, p < 0.05) |
| Best direction classifier (SVC) | 52.0% accuracy vs 52.8% for "always up" |
| Best ML trading strategy (SVC) | Sharpe 0.47 vs 0.66 for buy & hold, after 5 bps costs |

Once leakage is removed and models are compared fairly, none of them beats a random walk on daily stock data.

## Repository contents

| Path | Contents |
|---|---|
| `ML_PROJECT_v2.ipynb` | The full pipeline, with outputs |
| `demo_snapshot/` | Bundled prices and saved walk-forward predictions used by demo mode |
| `results_*.csv` | Exported result tables (regression, classification, backtest, leakage comparison) |

## Running it

```bash
pip install -r requirements.txt
jupyter notebook ML_PROJECT_v2.ipynb
```

Or open it in Google Colab and run the install cell first. In Colab, upload the `demo_snapshot/` folder too, or clone the repo, so demo mode can find it.

The configuration cell has two modes:

| Mode | Setting | Runtime | What it does |
|---|---|---|---|
| Demo (default) | `DEMO_MODE = True` | a few seconds | Loads the bundled price snapshot and saved walk-forward predictions from `demo_snapshot/`. Works offline. All metrics, significance tests, the backtest and the plots are computed live from those predictions. |
| Full | `DEMO_MODE = False` | ~25 minutes | Downloads fresh prices, then tunes and retrains every model walk-forward. It also overwrites `demo_snapshot/` with the new results. |

- In full mode, prices come from Yahoo Finance and are cached in `data_cache/`. If Yahoo rate-limits you, wait about 15 minutes and re-run; tickers that already downloaded load from the cache.
- Set `DEMO_MODE = False` and `USE_SYNTHETIC = True` to test the whole pipeline offline on simulated random-walk prices.
- The last cell rewrites the `results_*.csv` tables from the current run.

> The next-day forecast is for demonstration only and is not investment advice.
