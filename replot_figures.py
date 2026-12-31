"""Regenerate the 13 manuscript figure designs from original archived observations.
No training, torch, or new numerical results. Matplotlib versions may change layout.
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
MODES=['local','global','fixed','adaptive']; NAMES=['CNN','ViT','Fixed','HDTViT']; COLORS=['#526F91','#B66A43','#648B67','#755CA8']
def calibration(p,y):
    c=p.max(1);a=p.argmax(1)==y;rows=[];err=0
    for i in range(10):
        m=(c>=i/10)&((c<(i+1)/10) if i<9 else (c<=1))
        if m.any():rows.append((c[m].mean(),a[m].mean()));err+=m.mean()*abs(c[m].mean()-a[m].mean())
    return err,rows
def save(fig,out,num):
    fig.tight_layout()
    for ext in ('pdf','png','svg'):
        fig.savefig(out/f'R{num:02}.{ext}', bbox_inches='tight', dpi=600)
    plt.close(fig)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    root=Path(__file__).resolve().parent
    p.add_argument('--reference',type=Path,default=root/'reference_results')
    p.add_argument('--dataset',type=Path,default=root/'data'/'synthetic_dataset.npz')
    p.add_argument('--out',type=Path,default=root/'figures'/'replotted')
    a=p.parse_args(); ref=a.reference;out=a.out
    out.mkdir(parents=True,exist_ok=True)
    from dataset_tools import validate_synthetic
    validate_synthetic(a.dataset)
    with np.load(a.dataset,allow_pickle=False) as z:
        t,ty,s,sy=(z[k] for k in ('test_x','test_y','shift_x','shift_y'))
    Y=ty
    df=pd.read_csv(ref/'diagnostic_runs.csv')
    h=pd.read_csv(ref/'learning.csv')
    st=pd.read_csv(ref/'noise.csv')
    means=pd.read_csv(ref/'means.csv',index_col=0).loc[MODES]
    sd=pd.read_csv(ref/'std.csv',index_col=0).loc[MODES]
    stored={}
    for m in MODES:
        with np.load(ref/f'{m}_seed11.npz',allow_pickle=False) as z:
            if not np.array_equal(z['true'],Y):
                raise ValueError(f'Archived labels do not match the dataset for {m}')
            stored[m]=(z['prob'],z['features'])
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42});pos=np.arange(4)
    fig,axs=plt.subplots(2,4,figsize=(7,3.3))
    for c in range(4):
        for k,(im,lab) in enumerate([(t,ty),(s,sy)]):
            ix=int(np.flatnonzero(lab==c)[0]);axs[k,c].imshow(im[ix].transpose(1,2,0));axs[k,c].axis('off');axs[k,c].set_title(('H-small','H-large','V-small','V-large')[c] if k==0 else 'Shifted')
    save(fig,out,1)
    fig,ax=plt.subplots(figsize=(5,3));ax.bar(pos-.18,means.accuracy,.36,yerr=sd.accuracy,label='Accuracy',color=COLORS[0],capsize=3);ax.bar(pos+.18,means.macro_f1,.36,yerr=sd.macro_f1,label='Macro-F1',color=COLORS[1],capsize=3);ax.set_xticks(pos,NAMES);ax.set_ylim(0,1.12);ax.legend();ax.set_ylabel('Score');save(fig,out,2)
    fig,ax=plt.subplots(figsize=(5,3))
    for m,n,c in zip(MODES,NAMES,COLORS):
        g=h[h['mode']==m].groupby('epoch').val_f1.agg(['mean','std']);ax.plot(g.index,g['mean'],label=n,color=c);ax.fill_between(g.index.to_numpy(),(g['mean']-g['std']).to_numpy(),(g['mean']+g['std']).to_numpy(),color=c,alpha=.12)
    ax.set(xlabel='Epoch',ylabel='Validation macro-F1',ylim=(0,1.05));ax.legend(ncol=2);save(fig,out,3)
    fig,axs=plt.subplots(2,2,figsize=(5,4.6))
    for ax,m,n in zip(axs.ravel(),MODES,NAMES):
        cm=confusion_matrix(Y,stored[m][0].argmax(1),labels=range(4));ax.imshow(cm,vmin=0,vmax=30,cmap='Blues');ax.set_title(n);ax.set_xticks(range(4));ax.set_yticks(range(4))
        for i in range(4):
            for j in range(4):ax.text(j,i,cm[i,j],ha='center',va='center',color='white' if cm[i,j]>18 else 'black')
    fig.supxlabel('Predicted class');fig.supylabel('True class');save(fig,out,4)
    fig,ax=plt.subplots(figsize=(5,3))
    for m,n,c in zip(MODES,NAMES,COLORS):
        g=st[st['mode']==m].groupby('sigma').macro_f1.agg(['mean','std']);ax.errorbar(g.index,g['mean'],yerr=g['std'],marker='o',label=n,color=c,capsize=2)
    ax.set(xlabel='Added Gaussian noise SD',ylabel='Macro-F1',ylim=(0,1.1));ax.legend(ncol=2);save(fig,out,5)
    fig,ax=plt.subplots(figsize=(5,3));ax.bar(pos-.18,means.macro_f1,.36,yerr=sd.macro_f1,label='Original',color=COLORS[0]);ax.bar(pos+.18,means.external_f1,.36,yerr=sd.external_f1,label='Shifted',color=COLORS[1]);ax.set_xticks(pos,NAMES);ax.set_ylim(0,1.12);ax.set_ylabel('Macro-F1');ax.legend();save(fig,out,6)
    fig,ax=plt.subplots(figsize=(5,3));ax.plot([0,1],[0,1],'--',color='gray')
    for m,n,c in zip(MODES,NAMES,COLORS):
        q=calibration(stored[m][0],Y)[1];ax.plot([z[0] for z in q],[z[1] for z in q],marker='o',label=n,color=c)
    ax.set(xlabel='Mean confidence',ylabel='Observed accuracy',xlim=(0,1),ylim=(0,1));ax.legend(ncol=2);save(fig,out,7)
    fig,ax=plt.subplots(figsize=(5,3))
    for m,n,c in zip(MODES,NAMES,COLORS):
        xx,yy,_=roc_curve(np.eye(4)[Y].ravel(),stored[m][0].ravel());ax.plot(xx,yy,label=f'{n} ({auc(xx,yy):.3f})',color=c)
    ax.plot([0,1],[0,1],'--',color='gray');ax.set(xlabel='False positive rate',ylabel='True positive rate');ax.legend(fontsize=8);save(fig,out,8)
    fig,axs=plt.subplots(2,2,figsize=(5,4.3))
    for ax,m,n in zip(axs.ravel(),MODES,NAMES):
        z=PCA(n_components=2).fit_transform(stored[m][1]);ax.scatter(z[:,0],z[:,1],c=Y,cmap='tab10',s=9,alpha=.75);ax.set_title(n);ax.set_xticks([]);ax.set_yticks([])
    save(fig,out,9)
    fig,axs=plt.subplots(1,2,figsize=(5.4,2.7));axs[0].bar(NAMES,means.params/1e6,color=COLORS);axs[0].set_ylabel('Parameters (million)');axs[1].bar(NAMES,means.latency_ms,yerr=sd.latency_ms,color=COLORS,capsize=2);axs[1].set_ylabel('CPU latency (ms/image)')
    for ax in axs:ax.tick_params(axis='x',rotation=25)
    save(fig,out,10)
    gate=np.load(ref/'adaptive_gate_seed11.npy');fig,axs=plt.subplots(1,2,figsize=(5.4,2.6));axs[0].hist(gate.ravel(),bins=30,color=COLORS[-1]);axs[0].set(xlabel='Gate value',ylabel='Count');im=axs[1].imshow(gate.mean((0,2)).reshape(4,4),vmin=0,vmax=1,cmap='viridis');axs[1].set_title('Mean spatial gate');fig.colorbar(im,ax=axs[1],fraction=.046);save(fig,out,11)
    fig,ax=plt.subplots(figsize=(5,3))
    for m,n,c in zip(MODES,NAMES,COLORS):
        q=df[df['mode']==m];ax.scatter(q.params/1e6,q.macro_f1,label=n,color=c,s=35,alpha=.8)
    ax.set(xlabel='Parameters (million)',ylabel='Macro-F1',ylim=(0,1.05));ax.legend(ncol=2);save(fig,out,12)
    rows=[]
    for m in MODES:
        c=confusion_matrix(Y,stored[m][0].argmax(1),labels=range(4))
        rows.append(c.diagonal()/c.sum(1))
    d=pd.DataFrame(rows,index=NAMES,columns=['H-small','H-large','V-small','V-large'])
    ax=d.T.plot.bar(figsize=(5,3.2),color=COLORS)
    ax.set(ylabel='Recall',ylim=(0,1.05))
    ax.tick_params(axis='x',rotation=25)
    ax.legend(ncol=2,fontsize=8)
    save(ax.figure,out,13)
    print(f'Exported 13 replotted figures in three formats to {out.resolve()}')
if __name__=='__main__': main()
