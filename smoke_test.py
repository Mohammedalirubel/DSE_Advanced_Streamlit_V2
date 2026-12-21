"""Offline verification with supplied assets and simulated next-session rows."""
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from feature_engineering import KEYS,PRICE
from auto_update import update_prices
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parent
d=pd.read_parquet(ROOT/"data/latest_features.parquet")
d["Trading_Code"]=d.Trading_Code.astype(str);d["Date"]=pd.to_datetime(d.Date)
features=joblib.load(ROOT/"models/features.pkl")
bundles=joblib.load(ROOT/"models/advanced_horizon_models.pkl")
row=d[d.Trading_Code=="BRACBANK"].tail(1)
for h,b in bundles.items():
    assert b["features"]==features
    assert np.isfinite(b["model"].predict(row[features])).all(),h
new=d.groupby("Trading_Code").tail(1)[KEYS+PRICE].copy()
new.Date=d.Date.max()+pd.Timedelta(days=1)
updated,buffer=update_prices(d,new,features,set(d.Trading_Code))
assert updated.Date.max()==new.Date.max()
assert not updated.duplicated(KEYS).any()
assert set(features).issubset(updated.columns)
assert update_prices(d,d[KEYS+PRICE],features,set(d.Trading_Code))==(None,None)
app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=120).run()
assert not app.exception
app.checkbox[0].check().run()
assert not app.exception
print("Prediction, simulated update, and Streamlit startup/experimental checks passed.")
