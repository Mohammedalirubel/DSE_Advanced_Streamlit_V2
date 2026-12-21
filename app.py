from pathlib import Path
from datetime import timedelta
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"
st.set_page_config(page_title="DSE Advanced AI Stock Agent",page_icon="📈",layout="wide")
st.title("DSE Advanced AI Stock Agent")
st.caption("Dhaka Stock Exchange · Research dashboard")
@st.cache_resource
def models():
    # Only load the bundled, trusted model artifacts.
    bundles=joblib.load(ROOT/"models/advanced_horizon_models.pkl")
    features=joblib.load(ROOT/"models/features.pkl")
    meta=joblib.load(ROOT/"models/model_metadata.pkl")
    for h,b in bundles.items():
        m=b["model"]
        actual=list(m.feature_name_) if hasattr(m,"feature_name_") else list(m.get_booster().feature_names)
        if actual!=list(b["features"]) or actual!=list(features):
            raise ValueError(f"Feature order mismatch at horizon {h}")
    return bundles,features,meta
@st.cache_data
def read_csv(name):
    p=DATA/name
    return pd.read_csv(p) if p.exists() else pd.DataFrame()
@st.cache_data
def prices():
    d=pd.read_parquet(DATA/"latest_features.parquet")
    d["Trading_Code"]=d.Trading_Code.astype(str)
    d["Date"]=pd.to_datetime(d.Date)
    return d.sort_values(["Trading_Code","Date"])
try:
    bundles,features,meta=models()
    d=prices()
    if not set(features).issubset(d.columns): raise ValueError("Missing model inputs")
    perf=read_csv("DSE_Advanced_Model_Performance.csv")
    f=read_csv("DSE_Latest_Fundamentals.csv")
    symbols=read_csv("DSE_Latest_Market.csv")
except Exception as e:
    st.error(f"Unable to load application assets: {e}")
    st.stop()
market_date=d.Date.max()
latest=d.groupby("Trading_Code").tail(1)
if "symbol" in symbols:
    latest=latest[latest.Trading_Code.isin(symbols.symbol.astype(str))]
eligible=latest[(latest.Date==market_date)&(latest.Close>0)]
horizons=sorted(bundles)
if eligible.empty or not horizons:
    st.error("No current eligible prices or models.")
    st.stop()
st.warning("Independent testing: none of the supplied models beat the previous-close baseline. Experimental forecasts are disabled by default. EPS/dividends are display-only.")
a,b,c,e=st.columns(4)
a.metric("Latest price date",str(market_date.date()))
b.metric("Current shares",len(eligible))
c.metric("Model inputs",len(features))
e.metric("Forecast horizons",len(horizons))
now=pd.Timestamp.now(tz="Asia/Dhaka").tz_localize(None).normalize()
if (now-market_date.normalize()).days>5: st.error("Price dataset is stale. Run the GitHub update workflow before interpreting forecasts.")
code=st.sidebar.selectbox("Trading code",sorted(eligible.Trading_Code),index=sorted(eligible.Trading_Code).index("BRACBANK") if "BRACBANK" in set(eligible.Trading_Code) else 0)
row=eligible[eligible.Trading_Code==code].iloc[[-1]]
r=row.iloc[0]
mode=st.sidebar.radio("Forecast by",["Trading observations","Target date"])
if mode=="Trading observations":
    h=st.sidebar.selectbox("Horizon",horizons,index=horizons.index(20) if 20 in horizons else 0)
else:
    target=st.sidebar.date_input("Requested date",value=(market_date+timedelta(days=30)).date(),min_value=(market_date+timedelta(days=1)).date())
    n=int(np.busday_count((market_date+timedelta(days=1)).date(),(pd.Timestamp(target)+timedelta(days=1)).date(),weekmask="Sun Mon Tue Wed Thu"))
    h=min(horizons,key=lambda x:abs(x-n)) if 1<=n<=max(horizons) else None
    if h is not None: st.sidebar.caption(f"~{n} sessions; nearest model: {h}. Holidays and suspensions not included.")
    else: st.sidebar.error("Date outside trained horizons.")
exp=st.sidebar.checkbox("Show experimental ML forecasts",value=False)
tabs=st.tabs(["Forecast","History","Fundamentals","Market trends","Market ranking","Model quality"])
with tabs[0]:
    st.subheader(code)
    st.metric("Last close (BDT)",f"{r.Close:,.2f}")
    if h is None: st.info("Choose a supported forecast horizon.")
    else:
        st.metric(f"Previous-close baseline ({h} observations)",f"Tk. {r.Close:,.2f}")
        if exp:
            try:
                ret=float(bundles[h]["model"].predict(row[features])[0])
                if np.isfinite(ret) and ret>-1:
                    k,j=st.columns(2)
                    k.metric("Experimental predicted close",f"Tk. {r.Close*(1+ret):,.2f}")
                    j.metric("Experimental price return",f"{ret*100:.2f}%")
                else: st.error("Invalid model output; forecast withheld.")
            except Exception as exc: st.error(f"Forecast failed: {exc}")
        st.caption("Price returns exclude dividends, fees and taxes. Future dates are approximate; no expected investment profit is implied.")
with tabs[1]:
    history=d[d.Trading_Code==code].set_index("Date")
    st.line_chart(history[["Close","SMA_20","SMA_50"]])
    st.bar_chart(history["Volume"])
    st.dataframe(history[["Open","High","Low","Close","Volume","RSI_14","MACD"]].tail(100))
with tabs[2]:
    x=f[f.Trading_Code==code] if "Trading_Code" in f else pd.DataFrame()
    if not x.empty:
        info=x.iloc[-1]
        for col,label in [("Annual_EPS","Annual EPS (BDT)"),("NAV_Per_Share","NAV per share (BDT)"),("Cash_Dividend_Percent","Reported cash dividend (%)"),("Stock_Dividend_Percent","Reported stock dividend (%)"),("Estimated_Cash_Dividend_Per_Share","Indicative cash per share (BDT)")]:
            value=info.get(col)
            st.metric(label,f"{value:,.2f}" if pd.notna(value) and isinstance(value,(float,int,np.number)) else "Unavailable")
        st.caption(f"EPS year: {info.get('Financial_Year_EPS','—')} | Dividend year: {info.get('Financial_Year_Dividend','—')} | Snapshot: {info.get('Snapshot_Date_EPS','—')} / {info.get('Snapshot_Date_Dividend','—')}")
    else: st.info("No financial snapshot for this code.")
    st.caption("Cash per share is estimated using current face value; payment and historical face value are not verified.")
    for filename,label in [("DSE_Annual_EPS.csv","Annual EPS history"),("DSE_Dividend_History.csv","Dividend history"),("DSE_Dividend_Declaration_Dates.csv","Dividend announcements")]:
        t=read_csv(filename); st.subheader(label)
        if "Trading_Code" in t: st.dataframe(t[t.Trading_Code==code],hide_index=True)
with tabs[3]:
    m=read_csv("DSE_Market_Features.csv")
    if not m.empty:
        m["Date"]=pd.to_datetime(m.Date)
        st.caption(f"Official index data through {m.Date.max().date()}")
        for col in ["DSEX","DSES","DS30"]:
            if col in m: st.line_chart(m.set_index("Date")[col])
    st.subheader("Latest market table")
    st.dataframe(symbols,hide_index=True)
with tabs[4]:
    if not exp or h is None: st.info("Enable experimental forecasts in the sidebar to inspect model rankings.")
    else:
        pool=eligible.copy()
        try:
            ret=bundles[h]["model"].predict(pool[features])
            pool["Experimental_Return_Pct"]=ret*100
            pool["Experimental_Close"]=pool.Close*(1+ret)
            pool=pool[np.isfinite(pool.Experimental_Close)&(pool.Experimental_Close>0)]
            result=pool[["Trading_Code","Date","Close","Experimental_Close","Experimental_Return_Pct"]].sort_values("Experimental_Return_Pct",ascending=False)
            st.warning("Research ranking only; these models failed to beat the test baseline.")
            st.dataframe(result,hide_index=True)
            st.download_button("Export research ranking",result.to_csv(index=False),"research_ranking.csv","text/csv")
        except Exception as exc: st.error(str(exc))
with tabs[5]:
    st.subheader("Independent test results")
    if not perf.empty:
        st.line_chart(perf.pivot(index="Horizon",columns="Model",values="Return_RMSE"))
        st.dataframe(perf,hide_index=True)
    st.dataframe(read_csv("Model_Verification.csv"),hide_index=True)
    st.write("Model evaluation data through:",meta.get("dataset_end_date"))
    st.write("The scheduled updater refreshes prices and financial snapshots; it does not retrain or revalidate the models.")
    p=DATA/"update_status.json"
    if p.exists(): st.json(json.loads(p.read_text()))
    st.caption("Updated technical features are recalculated from a bounded history buffer; EMA/RSI warm-up and market-universe changes may cause differences from training features.")
