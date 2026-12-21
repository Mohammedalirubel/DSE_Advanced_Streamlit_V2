"""Optional research retraining using a FULL historical price CSV."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error
from feature_engineering import build_features

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--input",required=True)
    p.add_argument("--output",default="research_models")
    p.add_argument("--validation-start",required=True)
    p.add_argument("--test-start",required=True)
    p.add_argument("--horizons",nargs="+",type=int,default=[1,5,10,20,30,60,120,180,252])
    args=p.parse_args()
    root=Path(__file__).resolve().parent
    out=Path(args.output).resolve()
    if out==root/"models": raise ValueError("Use separate research output")
    out.mkdir(parents=True,exist_ok=True)
    features=joblib.load(root/"models/features.pkl")
    d=build_features(pd.read_csv(args.input))
    d[features]=d[features].astype("float32")
    v,t=pd.Timestamp(args.validation_start),pd.Timestamp(args.test_start)
    if not d.Date.min()<v<t<d.Date.max(): raise ValueError("Invalid chronological cutoffs")
    models={}; rows=[]
    for h in args.horizons:
        if h<1: raise ValueError("Horizon must be positive")
        g=d.groupby("Trading_Code",observed=True)
        y=g.Close.shift(-h)/d.Close-1; td=g.Date.shift(-h)
        ok=np.isfinite(y)&td.notna()
        tr=ok&(d.Date<v)&(td<v); va=ok&(d.Date>=v)&(d.Date<t)&(td<t); te=ok&(d.Date>=t)
        if min(tr.sum(),va.sum(),te.sum())<100: print("Insufficient data:",h);continue
        xtr,xva,xte=(d.loc[mask,features] for mask in [tr,va,te])
        ytr,yva,yte=(y[mask] for mask in [tr,va,te])
        candidates={
            "LightGBM":lgb.LGBMRegressor(n_estimators=1500,learning_rate=.03,max_depth=8,num_leaves=31,min_child_samples=100,subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_alpha=.1,reg_lambda=1,n_jobs=2,random_state=42,verbosity=-1),
            "XGBoost":XGBRegressor(n_estimators=1500,learning_rate=.03,max_depth=6,subsample=.8,colsample_bytree=.8,reg_alpha=.1,reg_lambda=1,tree_method="hist",objective="reg:squarederror",eval_metric="rmse",early_stopping_rounds=50,n_jobs=2,random_state=42)
        }
        scores={}
        bv=float(np.sqrt(np.mean(yva**2))); bt=float(np.sqrt(np.mean(yte**2)))
        for name,model in candidates.items():
            if name=="LightGBM": model.fit(xtr,ytr,eval_set=[(xva,yva)],callbacks=[lgb.early_stopping(50,verbose=False)])
            else: model.fit(xtr,ytr,eval_set=[(xva,yva)],verbose=False)
            scores[name]=float(np.sqrt(mean_squared_error(yva,model.predict(xva))))
            test=float(np.sqrt(mean_squared_error(yte,model.predict(xte))))
            rows.append(dict(Horizon=h,Model=name,Validation_RMSE=scores[name],Test_RMSE=test,Baseline_Test_RMSE=bt))
        selected=min(scores,key=scores.get)
        models[h]={"model":candidates[selected],"model_name":selected,"features":features,"validation_rmse":scores[selected],"baseline_validation_rmse":bv,"beats_validation_baseline":scores[selected]<bv}
        rows.append(dict(Horizon=h,Model="Previous Close Baseline",Validation_RMSE=bv,Test_RMSE=bt,Baseline_Test_RMSE=bt))
        joblib.dump(models,out/"advanced_horizon_models.pkl")
        joblib.dump(features,out/"features.pkl")
        pd.DataFrame(rows).to_csv(out/"research_performance.csv",index=False)
        print("Completed",h,selected)
    print("Research only. Review before replacing deployed models.")
if __name__=="__main__":main()
