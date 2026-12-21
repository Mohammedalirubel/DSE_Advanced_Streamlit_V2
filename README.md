# DSE Advanced AI Stock Agent V2

Uses the supplied December 20, 2026 assets: 99,333 feature rows, 395 codes, 92 features, nine multi-horizon LightGBM/XGBoost models.

## Deploy to existing new-invet.com repository

1. Extract this ZIP. Copy its contents including the hidden .github directory to a local checkout of the repository. Use GitHub Desktop or git CLI, not individual browser uploads: the Parquet file exceeds the browser upload limit. Preserve folder structure. Back up the previous version.
2. Commit and push to main. Confirm app.py, requirements.txt, data/latest_features.parquet, models/advanced_horizon_models.pkl and .github/workflows/daily_update.yml in the repository.
3. In Streamlit Community Cloud use app.py, main branch, Python 3.12 (locally tested with matching package versions; training used Python 3.13). Secrets: leave empty. Reboot if needed.
4. In GitHub repository Settings > Actions > General, enable Actions and read/write workflow permissions. Under Actions select DSE after-close update > Run workflow. Disable financials for a quick price-only run. Check logs and data/update_status.json. Successful refresh commits changes; Streamlit should redeploy.
5. Schedule: Sunday–Thursday at 16:40 Bangladesh time (10:40 UTC). Company snapshots refresh Sundays and on manual requests with financials enabled. Schedule can be delayed or disabled by repository settings. Holidays may produce no new rows. No API key required.

## Local run (Python 3.12)

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

Optional manual refresh:

    python -m pip install -r requirements-update.txt
    python auto_update.py --financials

## Method and limitations

- All nine horizons failed to beat the independent test previous-close baseline. The baseline is the default; an explicit toggle reveals experimental forecasts and research ranks.
- Actual model inputs: 92 technical/market-proxy fields. EPS, dividends and official DSE indices are display-only. Paid dividends and historical face values are not verified. Price returns exclude dividends, fees and taxes.
- bdshare 1.3.1 is the version used in the supplied Colab notebook. The workflow downloads historical end-of-day OHLCV after the latest recorded date and attempts secondary index/dividend updates. It preserves earlier features, uses a raw buffer (initially available 252 observations, growing to 500 per security), and calculates appended indicators. EMA/RSI initialization and changing coverage may differ from original full-history training. New instruments may have insufficient history. No automatic retraining or correction of already loaded dates.
- Financial history is dated by collection, not original publication/payment. Weekly refresh may take several minutes; unsuccessful rows are logged and prior successful history remains. Secondary data may remain stale if calls fail.
- Price date is last observed date, not updater run date. Target date estimates use Sunday–Thursday and nearest trained observation horizon, excluding exchange holidays and suspensions from the calculation.
- This archive contains up to 252 observations per current share, not the 1.58M full historical dataset. Optional train_models.py takes the full OHLCV CSV, explicit chronological cutoffs and writes isolated research outputs. Example:

    python train_models.py --input DSE_Updated_Historical_Prices.csv --validation-start 2022-01-01 --test-start 2024-01-01 --horizons 1 20

- The retraining script was not run on the full dataset here. Do not overwrite deployed models without fresh review.

## Validation

Run python smoke_test.py. Nine horizon predictions and baseline/experimental Streamlit AppTest startup passed under Python 3.12 with matching training library versions. Simulated future rows were used only in memory for append and duplicate/no-new-session tests; no artificial data was saved. Live DSE downloads and GitHub Actions execution have not been tested here. Supplied model files, financial history and performance reports are included.
