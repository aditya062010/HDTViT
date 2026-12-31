"""Construct grouped splits from an audited catalog, not from filename guesses.
Catalog: path,label,group; paths relative to catalog or absolute. Optional existing split.
Group must represent actual parent photo/plant/plot/session; derive from metadata and audit.
"""
from pathlib import Path
import argparse, hashlib, os
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from PIL import Image

def main():
    p=argparse.ArgumentParser();p.add_argument('--catalog',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=42);a=p.parse_args();df=pd.read_csv(a.catalog,dtype=str,keep_default_na=False)
    assert {'path','label','group'}<=set(df) and not (df[['path','label','group']]=='').any().any()
    hashes=[];paths=[]
    for r in df.itertuples():
        q=(a.catalog.parent/r.path).resolve();paths.append(q);hashes.append(hashlib.sha256(q.read_bytes()).hexdigest());Image.open(q).verify()
    df['digest']=hashes
    if (df.groupby('digest').label.nunique()>1).any():raise ValueError('Conflicting labels on identical files')
    if (df.groupby('digest').group.nunique()>1).any():raise ValueError('Exact duplicate spans groups; reconcile parent IDs first')
    df['path']=[os.path.relpath(q,a.out.parent.resolve()) for q in paths];df=df.drop_duplicates('digest').reset_index(drop=True)
    if 'split' not in df:
        folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=a.seed).split(df,df.label,df.group));df['split']='train';df.loc[folds[0][1],'split']='test';df.loc[folds[1][1],'split']='val'
    if set(df.split)!={'train','val','test'} or df.groupby('group').split.nunique().max()>1:raise ValueError('Invalid group partition')
    for s in ['train','val','test']:
        if set(df.loc[df.split==s,'label'])!=set(df.label):raise ValueError('Missing class in '+s+'; revise split before training')
    a.out.parent.mkdir(parents=True,exist_ok=True);df[['path','label','group','split']].to_csv(a.out,index=False);print(pd.crosstab(df.label,df.split))
if __name__=='__main__':main()
