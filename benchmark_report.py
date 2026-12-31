"""Post-process real held-out predictions from train_hdtvit.py.
No training, no invented scores. Uses a specified seed for diagnostic figures and
all available runs for aggregate reporting. Does not modify test labels.
"""
from pathlib import Path
import argparse, json
import numpy as np,pandas as pd
from sklearn.metrics import confusion_matrix,roc_curve,auc,log_loss,f1_score
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def save(fig,out,name):
    fig.tight_layout()
    for ext in ('pdf','png','svg'): fig.savefig(out/(name+'.'+ext),bbox_inches='tight',dpi=600)
    plt.close(fig)
def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=11);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    d=pd.read_csv(a.runs/'all_runs.csv');modes=list(d['mode'].unique());mp=json.loads((a.runs/'class_mapping.json').read_text());names=[k for k,v in sorted(mp.items(),key=lambda x:x[1])];K=len(names);records=[];curves=[];hist=[];preds={};
    for row in d.itertuples():
        r=a.runs/f'{row.mode}_{row.seed}';q=pd.read_csv(r/'predictions.csv');y=q.true_id.to_numpy();prob=q[[f'prob_{i}' for i in range(K)]].to_numpy();pr=q.pred_id.to_numpy();conf=prob.max(1);correct=pr==y;ece=0;bins=[]
        for j in range(10):
            v=(conf>=j/10)&((conf<(j+1)/10) if j<9 else (conf<=1))
            if v.any():bins.append((conf[v].mean(),correct[v].mean()));ece+=v.mean()*abs(conf[v].mean()-correct[v].mean())
        cm=confusion_matrix(y,pr,labels=range(K));fpr,tpr,_=roc_curve(np.eye(K)[y].ravel(),prob.ravel());records.append(dict(mode=row.mode,seed=row.seed,ECE=ece,NLL=log_loss(y,prob,labels=range(K)),micro_AUC=auc(fpr,tpr)));h=pd.read_csv(r/'history.csv');h['mode']=row.mode;h['seed']=row.seed;hist.append(h)
        if row.seed==a.seed:preds[row.mode]=(q,cm,prob,bins,fpr,tpr,np.load(r/'features.npy'))
    if set(preds)!=set(modes):raise ValueError('Selected seed must exist for each mode')
    baseline=next(iter(preds.values()))[0][['path','true_id']].reset_index(drop=True)
    for q,*_ in preds.values():
        if not q[['path','true_id']].reset_index(drop=True).equals(baseline):raise ValueError('Test rows do not align between modes')
    cal=pd.DataFrame(records);cal.to_csv(a.out/'calibration_runs.csv',index=False);d=d.merge(cal,on=['mode','seed']);metrics=['accuracy','macro_precision','macro_recall','macro_f1','params','latency_ms','ECE','NLL','micro_AUC'];summary=d.groupby('mode')[metrics].agg(['mean','std']);summary.to_csv(a.out/'summary.csv')
    means=d.groupby('mode')[metrics].mean().loc[modes];sd=d.groupby('mode')[metrics].std().fillna(0).loc[modes];x=np.arange(len(modes));fig,ax=plt.subplots(figsize=(7,4));ax.bar(x-.2,means.accuracy,.4,yerr=sd.accuracy,label='Accuracy');ax.bar(x+.2,means.macro_f1,.4,yerr=sd.macro_f1,label='Macro-F1');ax.set_xticks(x,modes,rotation=25);ax.set_ylim(0,1.1);ax.legend();save(fig,a.out,'01_accuracy_f1')
    h=pd.concat(hist);fig,ax=plt.subplots(figsize=(6,4));
    for m in modes:
        z=h[h['mode']==m].groupby('epoch').val_macro_f1.agg(['mean','std']);ax.plot(z.index,z['mean'],label=m)
    ax.legend();ax.set(xlabel='Epoch',ylabel='Validation macro-F1');save(fig,a.out,'02_learning')
    recalls={}
    for m,(q,cm,prob,bins,fpr,tpr,f) in preds.items():
        recalls[m]=np.divide(cm.diagonal(),cm.sum(1),out=np.zeros(K,float),where=cm.sum(1)>0);fig,ax=plt.subplots(figsize=(max(5,K*.28),max(4,K*.28)));im=ax.imshow(cm,cmap='Blues');ax.set_xticks(range(K),range(K));ax.set_yticks(range(K),range(K));ax.set(xlabel='Predicted',ylabel='True',title=m);fig.colorbar(im,ax=ax);save(fig,a.out,'03_confusion_'+m);pd.DataFrame(cm,index=names,columns=names).to_csv(a.out/f'confusion_{m}.csv')
        if len(f)>=3:
            z=PCA(n_components=2).fit_transform(f);fig,ax=plt.subplots();ax.scatter(z[:,0],z[:,1],c=q.true_id,s=7,cmap='tab20');ax.set(title=m,xlabel='PC1',ylabel='PC2');save(fig,a.out,'04_pca_'+m)
    pd.DataFrame(recalls,index=names).to_csv(a.out/'class_recall.csv');fig,ax=plt.subplots(figsize=(max(7,K*.28),4));pd.DataFrame(recalls,index=range(K)).plot.bar(ax=ax);ax.set_ylabel('Class recall');save(fig,a.out,'05_class_recall')
    fig,ax=plt.subplots();ax.plot([0,1],[0,1],'--',color='gray');
    for m,(_,_,_,bins,_,_,_) in preds.items():ax.plot([x[0] for x in bins],[x[1] for x in bins],marker='o',label=m)
    ax.set(xlabel='Mean confidence',ylabel='Accuracy');ax.legend();save(fig,a.out,'06_reliability')
    fig,ax=plt.subplots();
    for m,(_,_,_,_,fpr,tpr,_) in preds.items():ax.plot(fpr,tpr,label=f'{m}: {auc(fpr,tpr):.3f}')
    ax.set(xlabel='FPR',ylabel='TPR');ax.legend();save(fig,a.out,'07_micro_roc')
    fig,axs=plt.subplots(1,2,figsize=(8,4));axs[0].bar(modes,means.params/1e6);axs[0].set_ylabel('Parameters (M)');axs[1].bar(modes,means.latency_ms,yerr=sd.latency_ms);axs[1].set_ylabel('Latency (ms)');
    for ax in axs:ax.tick_params(axis='x',rotation=30)
    save(fig,a.out,'08_cost');fig,ax=plt.subplots();
    for m in modes:
        q=d[d['mode']==m];ax.scatter(q.params/1e6,q.macro_f1,label=m)
    ax.set(xlabel='Parameters (M)',ylabel='Macro-F1');ax.legend();save(fig,a.out,'09_tradeoff')
    print('Wrote real prediction analysis; no external or corruption results inferred.')
if __name__=='__main__':main()
