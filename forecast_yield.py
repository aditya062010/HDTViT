"""Chronological holdout forecasting on real district/date/yield observations."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def metrics(y,p):
    y=np.asarray(y,float); p=np.asarray(p,float); valid=y!=0
    return {'n':len(y),'MAE':mean_absolute_error(y,p),'RMSE':mean_squared_error(y,p)**.5,'R2':r2_score(y,p) if len(y)>1 and np.var(y)>0 else np.nan,'MAPE_percent':100*np.mean(np.abs((y[valid]-p[valid])/y[valid])) if valid.any() else np.nan,'MAPE_n':int(valid.sum())}

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--csv',type=Path,required=True); ap.add_argument('--horizon',type=int,default=6,help='Number of observations held out per district, not necessarily months'); ap.add_argument('--out',type=Path,default=Path('yield_results')); a=ap.parse_args()
    from prophet import Prophet
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    df=pd.read_csv(a.csv); required={'district','date','yield'}
    if not required<=set(df): raise ValueError('CSV columns: district,date,yield')
    df['date']=pd.to_datetime(df.date,errors='raise'); df['yield']=pd.to_numeric(df['yield'],errors='raise')
    if df[['district','date','yield']].isna().any().any() or not np.isfinite(df['yield']).all(): raise ValueError('Missing/nonfinite observations')
    if df.duplicated(['district','date']).any(): raise ValueError('Duplicate district/date observations')
    if a.horizon<1: raise ValueError('Positive holdout required')
    a.out.mkdir(parents=True,exist_ok=True); records=[]; predictions=[]
    for number,(district,g) in enumerate(df.groupby('district')):
        g=g.sort_values('date'); train=g.iloc[:-a.horizon].rename(columns={'date':'ds','yield':'y'}); test=g.iloc[-a.horizon:]
        if len(train)<12: raise ValueError(f'{district}: need at least 12 training observations plus holdout; more for seasonal inference')
        annual_or_sparse = train.ds.diff().dropna().dt.days.median() >= 300
        model=Prophet(yearly_seasonality=False if annual_or_sparse else 'auto',seasonality_mode='multiplicative',seasonality_prior_scale=10,changepoint_prior_scale=.05,weekly_seasonality=False,daily_seasonality=False)
        model.fit(train[['ds','y']]); future=pd.DataFrame({'ds':test.date.to_numpy()}); fc=model.predict(future)
        y=test['yield'].to_numpy(); methods={'Prophet':fc.yhat.to_numpy(),'LastObservation':np.repeat(train.y.iloc[-1],len(test))}
        out=pd.DataFrame({'district':district,'date':test.date.to_numpy(),'actual':y,**methods}); predictions.append(out)
        for name,p in methods.items(): records.append({'district':district,'model':name,**metrics(y,p)})
        fig,ax=plt.subplots(figsize=(8,4)); ax.plot(train.ds,train.y,label='Train'); ax.plot(test.date,y,'o-',label='Held-out actual'); ax.plot(test.date,methods['Prophet'],'o-',label='Prophet'); ax.plot(test.date,methods['LastObservation'],'--',label='Last observation'); ax.legend(); ax.set_title(str(district)); ax.set_ylabel('Yield (source units)'); fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(a.out/f'district_{number}.png',dpi=240); plt.close(fig)
    combined=pd.concat(predictions,ignore_index=True); combined.to_csv(a.out/'predictions.csv',index=False)
    for name in ('Prophet','LastObservation'): records.append({'district':'POOLED','model':name,**metrics(combined.actual,combined[name])})
    pd.DataFrame(records).to_csv(a.out/'metrics.csv',index=False)
    print(pd.DataFrame(records).to_string(index=False))
if __name__=='__main__': main()
