"""Executed controlled synthetic-image diagnostic, not a crop benchmark."""
import argparse, copy, json, time, platform
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, roc_curve, auc, log_loss
from sklearn.decomposition import PCA
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from train_hdtvit import HDTViT, seed_all
MODES=['local','global','fixed','adaptive']; NAMES=['CNN','ViT','Fixed','HDTViT']; COLORS=['#526F91','#B66A43','#648B67','#755CA8']
def make(n,seed,shift=False):
    rng=np.random.default_rng(seed); yy,xx=np.mgrid[0:64,0:64]; X=[]; Y=[]
    for j in range(n):
        c=j%4; cx,cy=rng.uniform(27,37,2); rx,ry=(22,11) if c//2==0 else (11,22)
        if shift: rx,ry=rx*.83,ry*.83
        leaf=((xx-cx)/rx)**2+((yy-cy)/ry)**2<=1
        a=np.broadcast_to(rng.uniform(.12,.35,3),(64,64,3)).copy(); tint=rng.uniform(.28,.66,3);tint[1]=rng.uniform(.52,.82);a[leaf]=tint
        sx,sy=cx+rng.uniform(-5,5),cy+rng.uniform(-5,5); spot=((xx-sx)**2+(yy-sy)**2<=(2+3*(c%2))**2)&leaf;a[spot]=rng.uniform(.15,.32,3)
        if shift:a=a*.72+.12+.04*np.sin(xx/3)[...,None]
        a+=rng.normal(0,.045 if not shift else .075,a.shape);X.append(np.clip(a,0,1).transpose(2,0,1));Y.append(c)
    order=rng.permutation(n);return torch.tensor(np.array(X)[order],dtype=torch.float32),torch.tensor(np.array(Y)[order])
def load_archive(path):
    from dataset_tools import validate_synthetic
    validate_synthetic(path)
    with np.load(path,allow_pickle=False) as z:
        return tuple(torch.from_numpy(z[k].copy()) for k in ('train_x','train_y','val_x','val_y','test_x','test_y','shift_x','shift_y'))
def predict(net,x):
    net.eval(); probs=[]; feats=[]
    with torch.no_grad():
        for v in x.split(64):
            p,f=net(v,True);probs.append(p.softmax(-1).numpy());feats.append(f.numpy())
    return np.concatenate(probs),np.concatenate(feats)
def calibration(p,y):
    c=p.max(1);a=p.argmax(1)==y;rows=[];err=0
    for i in range(10):
        m=(c>=i/10)&((c<(i+1)/10) if i<9 else (c<=1))
        if m.any():rows.append((c[m].mean(),a[m].mean()));err+=m.mean()*abs(c[m].mean()-a[m].mean())
    return err,rows
def save(fig,out,num):
    fig.tight_layout();
    for ext in ('pdf','png','svg'): fig.savefig(out/f'R{num:02}.{ext}',bbox_inches='tight',dpi=600)
    plt.close(fig)
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results'));p.add_argument('--epochs',type=int,default=5);p.add_argument('--dataset',type=Path,default=Path(__file__).resolve().parent/'data'/'synthetic_dataset.npz');a=p.parse_args();out=a.out;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(3); x,y,v,vy,t,ty,s,sy=load_archive(a.dataset);Y=ty.numpy();rows=[];hist=[];stress=[];stored={};noise=torch.randn(t.shape,generator=torch.Generator().manual_seed(908))
    for seed in [11,22,33]:
        for mode in MODES:
            seed_all(seed);net=HDTViT(4,mode,size=64);opt=torch.optim.AdamW(net.parameters(),lr=1e-3,weight_decay=1e-4);best=-1;state=None;loader=DataLoader(TensorDataset(x,y),batch_size=32,shuffle=True,generator=torch.Generator().manual_seed(seed))
            for ep in range(a.epochs):
                net.train();losses=[]
                for xb,yb in loader:
                    opt.zero_grad();loss=nn.functional.cross_entropy(net(xb),yb);loss.backward();opt.step();losses.append(loss.item())
                vp,_=predict(net,v);score=f1_score(vy,vp.argmax(1),average='macro');hist.append([seed,mode,ep+1,np.mean(losses),score])
                if score>best:best=score;state=copy.deepcopy(net.state_dict())
            net.load_state_dict(state);prob,features=predict(net,t);pred=prob.argmax(1);ext,_=predict(net,s)
            with torch.no_grad():
                for _ in range(5):net(t[:1])
                start=time.perf_counter()
                for _ in range(30):net(t[:1])
                ms=(time.perf_counter()-start)*1000/30
            rows.append(dict(seed=seed,mode=mode,accuracy=accuracy_score(Y,pred),macro_f1=f1_score(Y,pred,average='macro'),external_f1=f1_score(sy,ext.argmax(1),average='macro'),ece=calibration(prob,Y)[0],nll=log_loss(Y,prob,labels=range(4)),params=sum(p.numel() for p in net.parameters()),latency_ms=ms))
            for sig in [0,.05,.10,.20,.30]:
                q,_=predict(net,(t+sig*noise).clamp(0,1));stress.append(dict(seed=seed,mode=mode,sigma=sig,macro_f1=f1_score(Y,q.argmax(1),average='macro')))
            if seed==11:
                stored[mode]=(prob,features);np.savez_compressed(out/f'{mode}_seed11.npz',prob=prob,features=features,true=Y)
                if mode=='adaptive':
                    with torch.no_grad():
                        l=net.local_norm(net.cnn(t).flatten(2).transpose(1,2));g=net.global_norm(net.encoder(net.patch(t).flatten(2).transpose(1,2)+net.pos));gate=torch.sigmoid(net.gate(torch.cat([l,g,(l-g).abs()],-1))).numpy()
                    np.save(out/'adaptive_gate_seed11.npy',gate)
            print(seed,mode,rows[-1]['macro_f1'],flush=True)
    df=pd.DataFrame(rows);df.to_csv(out/'diagnostic_runs.csv',index=False);h=pd.DataFrame(hist,columns=['seed','mode','epoch','loss','val_f1']);h.to_csv(out/'learning.csv',index=False);st=pd.DataFrame(stress);st.to_csv(out/'noise.csv',index=False);means=df.groupby('mode').mean(numeric_only=True).loc[MODES];sd=df.groupby('mode').std(numeric_only=True).loc[MODES];means.to_csv(out/'means.csv');sd.to_csv(out/'std.csv');(out/'provenance.json').write_text(json.dumps({'source':'bundled synthetic_dataset.npz (artificial shapes, not crops)','train':256,'validation':80,'test':120,'shifted':120,'epochs':a.epochs,'seeds':[11,22,33],'torch':torch.__version__,'python':platform.python_version(),'threads':3,'device':'CPU'},indent=2))
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42});pos=np.arange(4)
    fig,axs=plt.subplots(2,4,figsize=(7,3.3))
    for c in range(4):
        for k,(im,lab) in enumerate([(t,ty),(s,sy)]):
            ix=int(torch.where(lab==c)[0][0]);axs[k,c].imshow(im[ix].permute(1,2,0));axs[k,c].axis('off');axs[k,c].set_title(('H-small','H-large','V-small','V-large')[c] if k==0 else 'Shifted')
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
    gate=np.load(out/'adaptive_gate_seed11.npy');fig,axs=plt.subplots(1,2,figsize=(5.4,2.6));axs[0].hist(gate.ravel(),bins=30,color=COLORS[-1]);axs[0].set(xlabel='Gate value',ylabel='Count');im=axs[1].imshow(gate.mean((0,2)).reshape(4,4),vmin=0,vmax=1,cmap='viridis');axs[1].set_title('Mean spatial gate');fig.colorbar(im,ax=axs[1],fraction=.046);save(fig,out,11)
    fig,ax=plt.subplots(figsize=(5,3))
    for m,n,c in zip(MODES,NAMES,COLORS):
        q=df[df['mode']==m];ax.scatter(q.params/1e6,q.macro_f1,label=n,color=c,s=35,alpha=.8)
    ax.set(xlabel='Parameters (million)',ylabel='Macro-F1',ylim=(0,1.05));ax.legend(ncol=2);save(fig,out,12)
    lines=[]
    for m,n in zip(MODES,['Local','Global','Fixed','Adaptive']):
        for metric,k in [('accuracy','Acc'),('macro_f1','Fone'),('external_f1','Shift'),('ece','Ece'),('nll','Nll'),('params','Params'),('latency_ms','Latency')]:
            value=means.loc[m,metric];lines.append('\\newcommand{\\'+n+k+'}{'+(f'{value:,.0f}' if metric=='params' else f'{value:.3f}')+'}')
            if metric!='params':lines.append('\\newcommand{\\'+n+k+'Sd}{'+f'{sd.loc[m,metric]:.3f}'+'}')
    (out/'numbers.tex').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
