"""Scheduled after-close DSE refresh. No automatic retraining."""
import argparse
import json
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import numpy as np
import joblib
from feature_engineering import KEYS, PRICE, MARKET_BASE, clean_prices, build_features

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"data"

def merge_csv(name, rows, keys):
    if rows is None or len(rows)==0: return
    path=DATA/name
    old=pd.read_csv(path) if path.exists() else pd.DataFrame()
    result=pd.concat([old,pd.DataFrame(rows)],ignore_index=True)
    result=result.drop_duplicates(keys,keep="last")
    result.to_csv(path,index=False)

def update_financials(codes, today, get_company_details):
    eps=[]; div=[]; profiles=[]; failures=[]
    for code in sorted(codes):
        try:
            t=get_company_details(code)
            if not t or str(t.get("code","")).upper()!=code:
                raise ValueError("Missing/mismatched company profile")
            ep=pd.DataFrame(t.get("multiYearFinancials"))
            di=pd.DataFrame(t.get("dividendHistory"))
            base={"Trading_Code":code,"Snapshot_Date":today}
            for row in ep.to_dict("records"):
                eps.append({**base,"Financial_Year":row.get("year"),"Annual_EPS":row.get("epsBasic"),"EPS_Original":row.get("epsBasicOriginal"),"EPS_Restated":row.get("epsBasicRestated"),"EPS_Continuing_Original":row.get("epsContBasicOriginal"),"EPS_Continuing_Restated":row.get("epsContBasicRestated"),"NAV_Per_Share":row.get("nav"),"Net_Profit":row.get("profit"),"Annual_PE":row.get("pe"),"Dividend_Raw":row.get("dividendPct")})
            for row in di.to_dict("records"):
                div.append({**base,"Financial_Year":row.get("year"),"Cash_Dividend_Percent":row.get("cash"),"Stock_Dividend_Percent":row.get("stock"),"Dividend_Yield":row.get("yieldPct"),"Current_Face_Value":t.get("faceValue")})
            profiles.append({**base,"Company_Name":t.get("name"),"Sector":t.get("sector"),"Instrument_Type":t.get("instrumentType"),"Face_Value":t.get("faceValue"),"Latest_EPS":t.get("eps"),"Latest_PE":t.get("pe"),"Latest_NAV":t.get("nav")})
        except Exception as e:
            failures.append({"Trading_Code":code,"Error":str(e)})
        time.sleep(2)
    if not profiles: raise RuntimeError("No financial profiles retrieved; retaining existing data")
    merge_csv("DSE_Annual_EPS.csv",eps,["Trading_Code","Financial_Year","Snapshot_Date"])
    merge_csv("DSE_Dividend_History.csv",div,["Trading_Code","Financial_Year","Snapshot_Date"])
    merge_csv("DSE_Company_Profiles.csv",profiles,["Trading_Code","Snapshot_Date"])
    ep=pd.read_csv(DATA/"DSE_Annual_EPS.csv")
    di=pd.read_csv(DATA/"DSE_Dividend_History.csv")
    for table in (ep,di):
        table["Financial_Year"]=pd.to_numeric(table.Financial_Year,errors="coerce")
    ep["Annual_EPS"]=pd.to_numeric(ep.Annual_EPS,errors="coerce")
    for c in ["Cash_Dividend_Percent","Stock_Dividend_Percent","Current_Face_Value"]:
        di[c]=pd.to_numeric(di[c],errors="coerce")
    di["Estimated_Cash_Dividend_Per_Share"]=di.Cash_Dividend_Percent*di.Current_Face_Value/100
    # Latest observation for latest available financial year, retaining older data if a fetch fails.
    def latest_year(t,col):
        return t.dropna(subset=["Financial_Year",col]).sort_values(["Trading_Code","Financial_Year","Snapshot_Date"]).groupby("Trading_Code").tail(1)
    left=latest_year(ep,"Annual_EPS")
    right=latest_year(di,"Cash_Dividend_Percent")[["Trading_Code","Financial_Year","Cash_Dividend_Percent","Stock_Dividend_Percent","Estimated_Cash_Dividend_Per_Share","Snapshot_Date"]]
    left.merge(right,on="Trading_Code",how="outer",suffixes=("_EPS","_Dividend"),validate="one_to_one").to_csv(DATA/"DSE_Latest_Fundamentals.csv",index=False)
    pd.DataFrame(failures,columns=["Trading_Code","Error"]).to_csv(DATA/"financial_update_failures.csv",index=False)
    return len(profiles),len(failures)

def update_indices(start,end,get_market_info_more_data):
    t=get_market_info_more_data(start,end)
    if t is None or t.empty: return
    t=t.rename(columns={"DSEX Index":"DSEX","DSES Index":"DSES","DS30 Index":"DS30","Total Trade":"Market_Trade","Total Volume":"Market_Volume","Total Value in Taka(mn)":"Market_Value","Total Market Cap. in Taka(mn)":"Market_Cap"})
    t["Date"]=pd.to_datetime(t.Date,format="%d-%m-%Y",errors="coerce")
    t=t.dropna(subset=["Date"])
    old=pd.read_csv(DATA/"DSE_Market_Features.csv",parse_dates=["Date"])
    merged=pd.concat([old,t],ignore_index=True).drop_duplicates("Date",keep="last").sort_values("Date")
    for c in ["DSEX","DSES","DS30"]:
        merged[c]=pd.to_numeric(merged[c],errors="coerce")
        merged[c+"_Return"]=merged[c].pct_change(fill_method=None)
        for w in [5,10,20,50]:
            merged[f"{c}_SMA_{w}"]=merged[c].rolling(w).mean()
        merged[c+"_Volatility_20"]=merged[c+"_Return"].rolling(20).std()
    merged.drop(columns=["Unnamed: 0"],errors="ignore").to_csv(DATA/"DSE_Market_Features.csv",index=False)

def update_prices(existing, incoming, features, codes, buffer=None):
    cutoff=existing.Date.max()
    new=clean_prices(incoming)
    new=new[new.Date>cutoff]
    if new.empty: return None,None
    old_raw=clean_prices(existing if buffer is None else buffer)
    raw=clean_prices(pd.concat([old_raw,new],ignore_index=True))
    # Preserve the original historical features/market data. Only append computed new rows.
    historical_market=existing.dropna(subset=["Market_Return"])[["Date"]+MARKET_BASE].drop_duplicates("Date")
    recalc=build_features(raw,historical_market,cutoff)
    add=recalc[recalc.Date>cutoff]
    if not set(features).issubset(add): raise ValueError("Feature schema mismatch")
    cols=KEYS+list(features)
    combined=pd.concat([existing[cols],add[cols]],ignore_index=True).sort_values(KEYS)
    combined=combined.drop_duplicates(KEYS,keep="last")
    combined=combined[combined.Trading_Code.isin(codes)].groupby("Trading_Code",observed=True).tail(252)
    for c in features: combined[c]=combined[c].astype("float32")
    # Preserve up to 500 observations for the next warm-up; never change older assets.
    buf=raw.groupby("Trading_Code",observed=True).tail(500)
    return combined,buf

def main():
    from bdshare import get_historical_data,get_current_trade_data,get_company_details,get_market_info_more_data,get_dividend_declarations
    ap=argparse.ArgumentParser()
    ap.add_argument("--financials",action="store_true")
    args=ap.parse_args()
    now=datetime.now(ZoneInfo("Asia/Dhaka"))
    today=now.date().isoformat()
    # Avoid treating an in-progress trading session as an end-of-day close.
    end=pd.Timestamp(today)
    if now.hour<16: end-=pd.Timedelta(days=1)
    end_s=end.date().isoformat()
    old=pd.read_parquet(DATA/"latest_features.parquet")
    old["Date"]=pd.to_datetime(old.Date)
    old["Trading_Code"]=old.Trading_Code.astype(str)
    cutoff=old.Date.max()
    features=joblib.load(ROOT/"models/features.pkl")
    previous_market=pd.read_csv(DATA/"DSE_Latest_Market.csv")
    codes=set(previous_market.symbol.astype(str).str.strip().str.upper())
    start=cutoff+pd.Timedelta(days=1)
    parts=[]
    while start<=end:
        finish=min(start+pd.offsets.MonthEnd(0),end)
        t=get_historical_data(start.date().isoformat(),finish.date().isoformat())
        if t is not None and not t.empty:
            parts.append(clean_prices(t.reset_index() if "date" not in t.columns else t))
        elif (finish-start).days >= 7:
            raise RuntimeError(f"No historical prices for {start.date()}–{finish.date()}; refusing a partial backfill")
        start=finish+pd.Timedelta(days=1)
        time.sleep(3)
    status={"attempted_at":now.isoformat(),"previous_price_date":str(cutoff.date()),"price_date":str(cutoff.date()),"models_retrained":False}
    if parts:
        incoming=clean_prices(pd.concat(parts,ignore_index=True))
        incoming=incoming[incoming.Date<=end]
        if not incoming.empty and incoming.Date.max()>cutoff:
            m=get_current_trade_data()
            if m is None or m.empty or "symbol" not in m: raise RuntimeError("Current market list unavailable")
            fresh_codes=set(m.symbol.dropna().astype(str).str.strip().str.upper())
            if len(fresh_codes)<0.7*len(codes): raise RuntimeError("Suspiciously incomplete market list")
            final=incoming[incoming.Date==incoming.Date.max()]
            coverage=final.Trading_Code.isin(fresh_codes).sum()/len(fresh_codes)
            if coverage<0.7: raise RuntimeError("Incomplete latest price session; not publishing")
            buffer_path=DATA/"price_buffer.parquet"
            buffer=pd.read_parquet(buffer_path) if buffer_path.exists() else None
            updated,buf=update_prices(old,incoming,features,fresh_codes,buffer)
            if updated is not None:
                updated.to_parquet(DATA/"latest_features.parquet",index=False,compression="snappy")
                buf.to_parquet(buffer_path,index=False,compression="snappy")
                # Use historical end-of-day rows, not intraday current prices.
                final[final.Trading_Code.isin(fresh_codes)].rename(columns={"Trading_Code":"symbol",**{c:c.lower() for c in PRICE}}).to_csv(DATA/"DSE_Latest_Market.csv",index=False)
                codes=fresh_codes
                status["price_date"]=str(updated.Date.max().date())
                status["new_price_rows"]=int(len(incoming[incoming.Date>cutoff]))
    # Secondary feeds may fail without rolling back the successful price update.
    secondary_errors=[]
    try:
        start_idx=(pd.Timestamp(status["price_date"])-pd.Timedelta(days=10)).date().isoformat()
        update_indices(start_idx,end_s,get_market_info_more_data)
    except Exception as e: secondary_errors.append("Indices: "+str(e))
    try:
        begin=(end-pd.Timedelta(days=30)).date().isoformat()
        dec=get_dividend_declarations(start=begin,end=end_s)
        if dec is not None and not dec.empty:
            dec=dec.rename(columns={"symbol":"Trading_Code","company":"Company_Name","yearEnd":"Financial_Year_End","dividend":"Dividend_Declaration","date":"Declaration_Date","recordDate":"Record_Date","agmDate":"AGM_Date"})
            for c in ["Financial_Year_End","Declaration_Date","Record_Date","AGM_Date"]:
                dec[c]=pd.to_datetime(dec[c],format="mixed",dayfirst=True,errors="coerce")
            dec["Financial_Year"]=dec.Financial_Year_End.dt.year
            merge_csv("DSE_Dividend_Declaration_Dates.csv",dec,["Trading_Code","Financial_Year_End","Declaration_Date","Dividend_Declaration"])
    except Exception as e: secondary_errors.append("Declarations: "+str(e))
    if args.financials:
        try:
            ok,failed=update_financials(codes,today,get_company_details)
            status.update(financial_profiles=ok,financial_failures=failed)
        except Exception as e: secondary_errors.append("Financials: "+str(e))
    status["secondary_errors"]=secondary_errors
    (DATA/"update_status.json").write_text(json.dumps(status,indent=2))
    print(json.dumps(status,indent=2))

if __name__=="__main__": main()
