"""Recreate the notebook's price and collective-market features."""
import numpy as np
import pandas as pd

KEYS = ["Trading_Code", "Date"]
PRICE = ["Open", "High", "Low", "Close", "Volume"]

def clean_prices(frame):
    d = frame.rename(columns={"symbol":"Trading_Code","date":"Date", **{c.lower():c for c in PRICE}}).copy()
    if "Date" not in d and d.index.name == "date":
        d = d.reset_index().rename(columns={"date":"Date"})
    d = d[KEYS+PRICE].copy()
    d["Date"] = pd.to_datetime(d["Date"], errors="coerce").dt.normalize()
    d["Trading_Code"] = d["Trading_Code"].astype("string").str.strip().str.upper()
    for c in PRICE:
        d[c] = pd.to_numeric(d[c].astype(str).str.replace(",","",regex=False), errors="coerce")
    return (d.dropna(subset=KEYS+["Close"]).loc[lambda x:(x.Close>0)&x.Trading_Code.ne("")]
            .drop_duplicates(KEYS,keep="last").sort_values(KEYS).reset_index(drop=True))

def technical(raw):
    d = clean_prices(raw)
    g = d.groupby("Trading_Code", observed=True)
    c = g.Close
    out = {}
    for p in [1,3,5,10,20,60,120]:
        out[f"Return_{p}"] = c.pct_change(p,fill_method=None)
    out["Daily_Return"] = out["Return_1"]
    out["Log_Return"] = np.log(d.Close/c.shift(1))
    for w in [5,10,20,50,100,200]:
        sma = c.transform(lambda s:s.rolling(w).mean())
        out[f"SMA_{w}"] = sma
        out[f"EMA_{w}"] = c.transform(lambda s:s.ewm(span=w,adjust=False).mean())
        out[f"SMA_Ratio_{w}"] = d.Close/sma-1
    delta = c.diff()
    gain = delta.clip(lower=0).groupby(d.Trading_Code).transform(lambda s:s.ewm(alpha=1/14,adjust=False,min_periods=14).mean())
    loss = (-delta.clip(upper=0)).groupby(d.Trading_Code).transform(lambda s:s.ewm(alpha=1/14,adjust=False,min_periods=14).mean())
    out["RSI_14"] = (100-100/(1+gain/loss)).mask((gain==0)&(loss==0),50)
    macd = c.transform(lambda s:s.ewm(span=12,adjust=False).mean())-c.transform(lambda s:s.ewm(span=26,adjust=False).mean())
    out["MACD"] = macd
    out["MACD_Signal"] = macd.groupby(d.Trading_Code).transform(lambda s:s.ewm(span=9,adjust=False).mean())
    out["MACD_Histogram"] = macd-out["MACD_Signal"]
    mid = out["SMA_20"]; std = c.transform(lambda s:s.rolling(20).std())
    out.update(BB_Middle=mid,BB_Upper=mid+2*std,BB_Lower=mid-2*std,BB_Width=4*std/mid)
    for w in [5,10,20,60]:
        out[f"Volatility_{w}"] = out["Daily_Return"].groupby(d.Trading_Code).transform(lambda s:s.rolling(w).std())
    for w in [5,10,20,50]:
        out[f"Volume_SMA_{w}"] = g.Volume.transform(lambda s:s.rolling(w).mean())
    out["Volume_Ratio"] = d.Volume/out["Volume_SMA_20"]
    out["Volume_Change"] = g.Volume.pct_change(fill_method=None)
    out["Intraday_Range"] = (d.High-d.Low)/d.Close
    for p in PRICE:
        for lag in [1,2,3,5,10,20]:
            out[f"{p}_Lag_{lag}"] = g[p].shift(lag)
    return pd.concat([d,pd.DataFrame(out)],axis=1).replace([np.inf,-np.inf],np.nan)

MARKET_BASE = ["Market_Return","Market_Median_Return","Market_Total_Volume","Market_Advancing_Ratio","Market_Declining_Ratio","Market_Unchanged_Ratio"]
def calculate_market(d, old_market=None, cutoff=None):
    m = d.dropna(subset=["Daily_Return"]).groupby("Date").agg(
        Market_Return=("Daily_Return","mean"),
        Market_Median_Return=("Daily_Return","median"),
        Market_Total_Volume=("Volume","sum"),
        Market_Advancing_Ratio=("Daily_Return",lambda s:(s>0).mean()),
        Market_Declining_Ratio=("Daily_Return",lambda s:(s<0).mean()),
        Market_Unchanged_Ratio=("Daily_Return",lambda s:(s==0).mean())).reset_index()
    if old_market is not None and cutoff is not None:
        m = pd.concat([old_market[["Date"]+MARKET_BASE],m[m.Date>cutoff]],ignore_index=True)
    m = m.drop_duplicates("Date",keep="last").sort_values("Date")
    for w in [5,10,20,60]:
        m[f"Market_Trend_{w}"] = m.Market_Return.rolling(w).mean()
    m["Market_Volatility_20"] = m.Market_Return.rolling(20).std()
    return m

def build_features(raw, old_market=None, cutoff=None):
    d=technical(raw)
    return d.merge(calculate_market(d,old_market,cutoff),on="Date",how="left",validate="many_to_one").replace([np.inf,-np.inf],np.nan)
