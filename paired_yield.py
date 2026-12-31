"""Aligned real observations: compare lag baseline, weather-only and image+weather residual ridge.
CSV: district,origin,target_date,yield,baseline,split,x_* (covariates),v_* (image embeddings).
Baseline and features must have been generated using only data available at origin.
"""
import argparse
from pathlib import Path
import pandas as pd, numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from forecast_yield import metrics

def main():
    p=argparse.ArgumentParser(); p.add_argument('--csv',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args()
    d=pd.read_csv(a.csv); cols=['district','origin','target_date','yield','baseline','split']; assert set(cols)<=set(d); assert set(d.split)=={'train','val','test'}
    for c in ['origin','target_date']: d[c]=pd.to_datetime(d[c],errors='raise')
    assert (d.origin<d.target_date).all() and not d.duplicated(['district','origin','target_date']).any()
    tr,va,te=[d[d.split==s].copy() for s in ['train','val','test']]
    if not (tr.target_date.max()<va.origin.min() and va.target_date.max()<te.origin.min()): raise ValueError('Temporal leakage: train target dates must precede validation origins; validation targets must precede test origins')
    x=[c for c in d if c.startswith('x_')]; v=[c for c in d if c.startswith('v_')]; assert x and v
    dnum=d[['yield','baseline']+x+v].to_numpy(float); assert np.isfinite(dnum).all()
    out=te[['district','origin','target_date','yield','baseline']].copy(); records=[{'model':'baseline',**metrics(te['yield'],te.baseline)}]
    for name,features in [('covariates',x),('image_covariates',x+v)]:
        best=None
        for alpha in [.1,1,10,100]:
            model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)); model.fit(tr[features],tr['yield']-tr.baseline); pred=va.baseline+model.predict(va[features]); err=metrics(va['yield'],pred)['RMSE']
            if best is None or err<best[0]: best=(err,alpha,model)
        pred=te.baseline+best[2].predict(te[features]); out[name]=pred; records.append({'model':name,'alpha':best[1],**metrics(te['yield'],pred)})
    a.out.mkdir(parents=True,exist_ok=True); out.to_csv(a.out/'predictions.csv',index=False); pd.DataFrame(records).to_csv(a.out/'metrics.csv',index=False)
if __name__=='__main__': main()
