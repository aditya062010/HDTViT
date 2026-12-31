"""Train/test four controlled HDTViT variants on actual, grouped image data."""
import argparse, copy, hashlib, json, random, time, platform
import torchvision
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

MODES = ('local','global','fixed','adaptive')
BASELINES=('resnet50','efficientnet_v2_s','vit_b_16','swin_t')

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

class HDTViT(nn.Module):
    def __init__(self, classes, mode='adaptive', size=128, dim=96, heads=4, depth=2):
        super().__init__()
        assert size % 16 == 0 and dim % heads == 0 and mode in MODES
        self.mode = mode
        n = (size//16)**2
        if mode != 'global':
            layers=[]; cin=3
            for cout in (32,64,96,dim):
                layers.extend([nn.Conv2d(cin,cout,3,2,1),nn.BatchNorm2d(cout),nn.GELU()]); cin=cout
            self.cnn=nn.Sequential(*layers); self.local_norm=nn.LayerNorm(dim)
        if mode != 'local':
            self.patch=nn.Conv2d(3,dim,16,16)
            self.pos=nn.Parameter(torch.zeros(1,n,dim)); nn.init.trunc_normal_(self.pos,std=.02)
            layer=nn.TransformerEncoderLayer(dim,heads,4*dim,dropout=.1,activation='gelu',batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,depth,enable_nested_tensor=False)
            self.global_norm=nn.LayerNorm(dim)
        if mode=='adaptive': self.gate=nn.Linear(3*dim,dim)
        self.head=nn.Linear(dim,classes)

    def forward(self,x,return_features=False):
        if self.mode!='global':
            l=self.local_norm(self.cnn(x).flatten(2).transpose(1,2))
        if self.mode!='local':
            t=self.global_norm(self.encoder(self.patch(x).flatten(2).transpose(1,2)+self.pos))
        if self.mode=='adaptive':
            g=torch.sigmoid(self.gate(torch.cat((l,t,(l-t).abs()),dim=-1)))
            f=g*l+(1-g)*t
        elif self.mode=='fixed': f=(l+t)/2
        elif self.mode=='local': f=l
        else: f=t
        u=f.mean(1); logits=self.head(u)
        return (logits,u) if return_features else logits

class VisionBaseline(nn.Module):
    def __init__(self,name,classes,size):
        super().__init__()
        from torchvision import models
        self.net=getattr(models,name)(weights=None, **({'image_size':size} if name=='vit_b_16' else {}))
        if name=='resnet50': dim=self.net.fc.in_features; self.net.fc=nn.Identity()
        elif name=='efficientnet_v2_s': dim=self.net.classifier[-1].in_features; self.net.classifier=nn.Identity()
        elif name=='vit_b_16': dim=self.net.heads.head.in_features; self.net.heads=nn.Identity()
        else: dim=self.net.head.in_features; self.net.head=nn.Identity()
        self.head=nn.Linear(dim,classes); self.mode=name
    def forward(self,x,return_features=False):
        f=self.net(x); p=self.head(f); return (p,f) if return_features else p

class Images(Dataset):
    def __init__(self,df,root,mapping,size,train=False):
        self.df=df.reset_index(drop=True); self.root=root; self.mapping=mapping; self.size=size; self.train=train
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]
        with Image.open(self.root/r.path) as im:
            im=im.convert('RGB').resize((self.size,self.size),Image.Resampling.BILINEAR)
            if self.train and random.random()<.5: im=ImageOps.mirror(im)
            x=np.asarray(im,dtype=np.float32)/255.
        x=(x-np.array([.485,.456,.406],dtype=np.float32))/np.array([.229,.224,.225],dtype=np.float32)
        return torch.from_numpy(x.transpose(2,0,1).copy()),self.mapping[r.label],i

def read_manifest(path):
    df=pd.read_csv(path,dtype=str,keep_default_na=False)
    needed=['path','label','group','split']
    if not set(needed)<=set(df): raise ValueError(f'Required columns: {needed}')
    if (df[needed]=='').any().any(): raise ValueError('Blank manifest field')
    if set(df.split)!={'train','val','test'}: raise ValueError('Need train, val, test splits')
    if df.groupby('group').split.nunique().max()>1: raise ValueError('Group leakage across splits')
    if df.path.duplicated().any(): raise ValueError('Repeated image path')
    # Exact duplicate bytes: reject if crossing a split. Near duplicates require separate audit.
    seen={}
    from tqdm import tqdm
    print("Starting dataset integrity verification...", flush=True)
    for r in tqdm(
        df.itertuples(),
        total=len(df),
        desc="Verifying dataset",
        unit="image",
        dynamic_ncols=True
    ):
        key=hashlib.sha256((path.parent/r.path).read_bytes()).hexdigest()
        if key in seen and seen[key]!=r.split: raise ValueError('Exact duplicate across splits: '+r.path)
        seen[key]=r.split
    names=sorted(df[df.split=='train'].label.unique())
    if len(names)<2: raise ValueError('Need at least two training classes')
    for split in ('val','test'):
        if set(df[df.split==split].label)!=set(names): raise ValueError('Every split must include the same label taxonomy')
    return df,{n:i for i,n in enumerate(names)}

def score(y,p,k):
    pr,re,f,_=precision_recall_fscore_support(y,p,labels=range(k),average='macro',zero_division=0)
    return dict(accuracy=accuracy_score(y,p),macro_precision=pr,macro_recall=re,macro_f1=f)

@torch.no_grad()
def evaluate(model,loader,device):
    model.eval(); ys=[]; ps=[]; fs=[]; ids=[]; probs=[]
    for x,y,idx in loader:
        logits,features=model(x.to(device),True)
        prob=logits.softmax(-1).cpu().numpy()
        ys.extend(y.numpy()); ps.extend(prob.argmax(1)); fs.extend(features.cpu().numpy()); ids.extend(idx.numpy()); probs.extend(prob)
    return np.array(ys),np.array(ps),np.array(fs),np.array(ids),np.array(probs)

def plot_outputs(out,y,p,f,labels):
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    cm=confusion_matrix(y,p,labels=range(len(labels)))
    pd.DataFrame(cm,index=labels,columns=labels).to_csv(out/'confusion.csv')
    fig,ax=plt.subplots(figsize=(max(5,len(labels)*.4),max(4,len(labels)*.4)))
    ax.imshow(cm,cmap='Blues'); ax.set_xticks(range(len(labels)),labels,rotation=90); ax.set_yticks(range(len(labels)),labels); ax.set(xlabel='Predicted',ylabel='True'); fig.tight_layout(); fig.savefig(out/'confusion.png',dpi=240); plt.close(fig)
    if len(f)>=6:
        idx=np.random.default_rng(0).choice(len(f),min(len(f),2000),replace=False)
        z=TSNE(n_components=2,perplexity=min(30,max(2,(len(idx)-1)//3)),random_state=0,init='pca',learning_rate='auto').fit_transform(f[idx])
        pd.DataFrame({'x':z[:,0],'y':z[:,1],'label':y[idx]}).to_csv(out/'tsne.csv',index=False)
        fig,ax=plt.subplots(); ax.scatter(z[:,0],z[:,1],c=y[idx],s=7,cmap='tab20'); ax.set_title('Held-out features (t-SNE)'); fig.tight_layout(); fig.savefig(out/'tsne.png',dpi=240); plt.close(fig)

def gradcam(model,x,out):
    if not hasattr(model,'cnn'): return
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    features=[]
    hook=model.cnn.register_forward_hook(lambda m,a,b: features.append(b))
    model.eval(); model.zero_grad(set_to_none=True)
    logits=model(x); activation=features[0]; c=logits.argmax(1).item()
    grad=torch.autograd.grad(logits[0,c],activation)[0]
    heat=(grad.mean((2,3),keepdim=True)*activation).sum(1).relu()
    heat=nn.functional.interpolate(heat[:,None],size=x.shape[-2:],mode='bilinear',align_corners=False)[0,0].detach().cpu().numpy()
    heat=(heat-heat.min())/max(float(heat.max()-heat.min()),1e-8)
    rgb=x[0].detach().cpu().permute(1,2,0).numpy()*np.array([.229,.224,.225])+np.array([.485,.456,.406])
    plt.imshow(np.clip(rgb,0,1)); plt.imshow(heat,cmap='jet',alpha=.45); plt.axis('off'); plt.title(f'Local-branch Grad-CAM: class {c}'); plt.savefig(out/'gradcam.png',dpi=240,bbox_inches='tight'); plt.close(); hook.remove()

def latency(model,x,device):
    model.eval()
    def sync():
        if device.type=='cuda': torch.cuda.synchronize()
    with torch.no_grad():
        for _ in range(5): model(x)
        sync(); start=time.perf_counter()
        for _ in range(20): model(x)
        sync()
    return (time.perf_counter()-start)*1000/20

def atomic_text(path, text):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(text,encoding='utf-8')
    temp.replace(path)

def manifest_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def save_records(records,out):
    results=pd.DataFrame(records)
    text=results.to_csv(index=False)
    atomic_text(out/'all_runs.csv',text)
    metrics=['accuracy','macro_precision','macro_recall','macro_f1','params','latency_ms']
    atomic_text(out/'summary.csv',results.groupby('mode')[metrics].agg(['mean','std']).to_csv())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--manifest',type=Path,required=True); ap.add_argument('--out',type=Path,default=Path('classification_results')); ap.add_argument('--modes',nargs='+',choices=MODES+BASELINES,default=list(MODES)); ap.add_argument('--seeds',nargs='+',type=int,default=[11,22,33]); ap.add_argument('--epochs',type=int,default=30); ap.add_argument('--batch',type=int,default=32); ap.add_argument('--size',type=int,default=128); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); ap.add_argument('--skip-plots',action='store_true'); ap.add_argument('--resume',action='store_true',help='Reuse completed model/seed runs only when configuration and manifest match'); a=ap.parse_args()
    if a.epochs<1 or a.batch<1: raise ValueError('Positive epochs and batch required')
    a.manifest=a.manifest.resolve(); a.out=a.out.resolve()
    df,mapping=read_manifest(a.manifest); device=torch.device(a.device); a.out.mkdir(parents=True,exist_ok=True); k=len(mapping); records=[]
    config={**vars(a),'manifest':str(a.manifest),'manifest_sha256':manifest_digest(a.manifest),'out':str(a.out),
            'torch':str(torch.__version__),'torchvision':str(torchvision.__version__),'python':platform.python_version(),
            'platform':platform.platform(),'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else platform.processor(),
            'trainer_sha256':manifest_digest(Path(__file__))}
    config.pop('resume',None)
    config_path=a.out/'config.json'
    if config_path.exists():
        if not a.resume: raise ValueError('Existing experiment: use --resume or a new --out directory.')
        previous=json.loads(config_path.read_text(encoding='utf-8'))
        if previous!=config:
            raise ValueError('Existing configuration differs. Use a new --out directory to avoid mixing runs.')
    else:
        if any(a.out.iterdir()): raise ValueError('Output directory is nonempty without matching provenance.')
        atomic_text(config_path,json.dumps(config,indent=2))
    atomic_text(a.out/'class_mapping.json',json.dumps(mapping,indent=2))
    total_runs=len(a.seeds)*len(a.modes)
    for seed in a.seeds:
        for mode in a.modes:
            seed_all(seed); out=a.out/f'{mode}_{seed}'; out.mkdir(exist_ok=True)
            complete=out/'completed.json'
            required=('history.csv','predictions.csv','checkpoint.pt','features.npy','confusion.csv','metrics.json')
            if a.resume and complete.is_file():
                marker=json.loads(complete.read_text(encoding='utf-8'))
                if marker.get('mode')!=mode or marker.get('seed')!=seed or not all((out/name).is_file() for name in required):
                    raise ValueError(f'Incomplete or inconsistent completion marker: {out}')
                result=json.loads((out/'metrics.json').read_text(encoding='utf-8'))
                if result.get('mode')!=mode or result.get('seed')!=seed:
                    raise ValueError(f'Completed run metrics mismatch: {out}')
                records.append(result); save_records(records,a.out)
                print(f'[{len(records)}/{total_runs}] Reused completed {mode}, seed {seed}',flush=True)
                continue
            print(f'[{len(records)+1}/{total_runs}] Training {mode}, seed {seed} on {device}',flush=True)
            ds={s:Images(df[df.split==s],a.manifest.parent,mapping,a.size,s=='train') for s in ('train','val','test')}
            loaders={s:DataLoader(ds[s],batch_size=a.batch,shuffle=s=='train',generator=torch.Generator().manual_seed(seed),num_workers=0) for s in ds}
            net=(HDTViT(k,mode,a.size) if mode in MODES else VisionBaseline(mode,k,a.size)).to(device); opt=torch.optim.AdamW(net.parameters(),lr=3e-4,weight_decay=1e-4); lossfn=nn.CrossEntropyLoss(); best=-1; state=None; hist=[]
            for epoch in range(a.epochs):
                net.train(); total=0; count=0
                from tqdm import tqdm
                progress = tqdm(
                    loaders['train'],
                    desc=f"Run {len(records)+1}/{total_runs} | {mode} | Seed {seed} | Epoch {epoch+1}/{a.epochs}",
                    unit="batch",
                    dynamic_ncols=True,
                    mininterval=0.5
                )
                for x,y,_ in progress:
                    x=x.to(device); y=y.to(device); opt.zero_grad(set_to_none=True); loss=lossfn(net(x),y); loss.backward(); opt.step(); total+=loss.item()*len(y); count+=len(y)
                print("Validating epoch results...", flush=True)
                y,p,*_=evaluate(net,loaders['val'],device); val=score(y,p,k)['macro_f1']; hist.append({'epoch':epoch+1,'train_loss':total/count,'val_macro_f1':val})
                if val>best: best=val; state={key:value.detach().cpu().clone() for key,value in net.state_dict().items()}
                print(f'{mode} seed={seed} epoch={epoch+1}/{a.epochs} loss={total/count:.5f} val_macro_f1={val:.5f}',flush=True)
            if state is None: raise ValueError('Epoch count must be positive')
            net.load_state_dict(state); torch.save({'model':state,'mapping':mapping,'mode':mode,'size':a.size},out/'checkpoint.pt'); pd.DataFrame(hist).to_csv(out/'history.csv',index=False)
            y,p,f,idx,prob=evaluate(net,loaders['test'],device); result=score(y,p,k)
            x=ds['test'][0][0].unsqueeze(0).to(device); result.update(mode=mode,seed=seed,params=sum(q.numel() for q in net.parameters()),latency_ms=latency(net,x,device),val_macro_f1=best)
            pred=ds['test'].df.iloc[idx][['path','group','label']].reset_index(drop=True); pred['true_id']=y; pred['pred_id']=p
            for j in range(k): pred[f'prob_{j}']=prob[:,j]
            pred.to_csv(out/'predictions.csv',index=False); np.save(out/'features.npy',f)
            pd.DataFrame(confusion_matrix(y,p,labels=range(k)),index=list(mapping),columns=list(mapping)).to_csv(out/'confusion.csv')
            atomic_text(out/'metrics.json',json.dumps(result,indent=2))
            if not a.skip_plots: plot_outputs(out,y,p,f,list(mapping)); gradcam(net,x,out)
            atomic_text(complete,json.dumps({'mode':mode,'seed':seed},indent=2))
            records.append(result); save_records(records,a.out)
            print(result,flush=True)
            del net,opt,state,loaders,ds
            if device.type=='cuda': torch.cuda.empty_cache()

if __name__=='__main__': main()
