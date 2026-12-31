"""Class-conditioned GAN / DDPM trained only on original training images; export a candidate manifest for audit."""
import argparse, random
from pathlib import Path
import pandas as pd, numpy as np, torch
from torch import nn
from torch.utils.data import DataLoader
from PIL import Image
from train_hdtvit import read_manifest, Images, seed_all

class Gen(nn.Module):
    def __init__(self,k):
        super().__init__(); self.emb=nn.Embedding(k,32); self.net=nn.Sequential(nn.Linear(128+32,128*4*4),nn.Unflatten(1,(128,4,4)),nn.ConvTranspose2d(128,64,4,2,1),nn.BatchNorm2d(64),nn.ReLU(),nn.ConvTranspose2d(64,32,4,2,1),nn.BatchNorm2d(32),nn.ReLU(),nn.ConvTranspose2d(32,3,4,2,1),nn.Tanh())
    def forward(self,z,c): return self.net(torch.cat([z,self.emb(c)],1))
class Disc(nn.Module):
    def __init__(self,k):
        super().__init__(); self.emb=nn.Embedding(k,32); self.net=nn.Sequential(nn.Conv2d(3,32,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(32,64,4,2,1),nn.LeakyReLU(.2),nn.Conv2d(64,128,4,2,1),nn.LeakyReLU(.2),nn.Flatten()); self.out=nn.Linear(128*4*4+32,1)
    def forward(self,x,c): return self.out(torch.cat([self.net(x),self.emb(c)],1)).flatten()
class Denoise(nn.Module):
    def __init__(self,k,steps):
        super().__init__(); self.cls=nn.Embedding(k,32); self.time=nn.Embedding(steps,32); self.net=nn.Sequential(nn.Conv2d(67,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,64,3,padding=1),nn.GroupNorm(8,64),nn.SiLU(),nn.Conv2d(64,3,3,padding=1))
    def forward(self,x,t,c):
        e=torch.cat([self.cls(c),self.time(t)],1)[:,:,None,None].expand(-1,-1,x.shape[2],x.shape[3]); return self.net(torch.cat([x,e],1))
def main():
    p=argparse.ArgumentParser(); p.add_argument('--manifest',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--method',choices=['gan','diffusion'],required=True); p.add_argument('--epochs',type=int,default=30); p.add_argument('--per-class',type=int,default=100); p.add_argument('--steps',type=int,default=100); p.add_argument('--seed',type=int,default=11); a=p.parse_args(); seed_all(a.seed)
    if min(a.epochs,a.per_class,a.steps)<1: raise ValueError('Positive settings required')
    df,mapping=read_manifest(a.manifest); k=len(mapping); dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); a.out.mkdir(parents=True,exist_ok=True)
    ds=Images(df[df.split=='train'],a.manifest.parent,mapping,32,False); loader=DataLoader(ds,batch_size=32,shuffle=True)
    mean=torch.tensor([.485,.456,.406],device=dev)[None,:,None,None]; std=torch.tensor([.229,.224,.225],device=dev)[None,:,None,None]
    if a.method=='gan':
        g=Gen(k).to(dev); d=Disc(k).to(dev); go=torch.optim.Adam(g.parameters(),2e-4,betas=(.5,.999)); do=torch.optim.Adam(d.parameters(),2e-4,betas=(.5,.999)); bce=nn.BCEWithLogitsLoss()
    else:
        g=Denoise(k,a.steps).to(dev); go=torch.optim.AdamW(g.parameters(),lr=2e-4); beta=torch.linspace(.0001,.02,a.steps,device=dev); alpha=1-beta; abar=alpha.cumprod(0)
    for epoch in range(a.epochs):
        g.train()
        for x,c,_ in loader:
            x=(x.to(dev)*std+mean)*2-1; c=c.to(dev); n=len(c); go.zero_grad()
            if a.method=='gan':
                fake=g(torch.randn(n,128,device=dev),c); do.zero_grad(); dl=bce(d(x,c),torch.ones(n,device=dev))+bce(d(fake.detach(),c),torch.zeros(n,device=dev)); dl.backward(); do.step(); loss=bce(d(fake,c),torch.ones(n,device=dev))
            else:
                t=torch.randint(a.steps,(n,),device=dev); eps=torch.randn_like(x); a_t=abar[t,None,None,None]; loss=nn.functional.mse_loss(g(a_t.sqrt()*x+(1-a_t).sqrt()*eps,t,c),eps)
            loss.backward(); go.step()
        print(epoch+1,float(loss),flush=True)
    g.eval(); torch.save(g.state_dict(),a.out/'generator.pt'); rows=[]
    with torch.no_grad():
        for label,i in mapping.items():
            for start in range(0,a.per_class,32):
                n=min(32,a.per_class-start); c=torch.full((n,),i,device=dev,dtype=torch.long)
                if a.method=='gan': x=g(torch.randn(n,128,device=dev),c)
                else:
                    x=torch.randn(n,3,32,32,device=dev)
                    for t in reversed(range(a.steps)):
                        x=(x-beta[t]/(1-abar[t]).sqrt()*g(x,torch.full_like(c,t),c))/alpha[t].sqrt()
                        if t>0: x=x+(beta[t]*(1-abar[t-1])/(1-abar[t])).sqrt()*torch.randn_like(x)
                for j,im in enumerate(((x.clamp(-1,1)+1)*127.5).byte().cpu().permute(0,2,3,1).numpy()):
                    path=(a.out/f'{a.method}_{i}_{start+j}.png').resolve(); Image.fromarray(im).save(path); rows.append(dict(path=str(path),label=label,group=f'synthetic_{a.method}_{a.seed}',split='train',origin=a.method))
    df['path']=df.path.map(lambda p:str((a.manifest.parent/p).resolve())); df['origin']='real'; pd.concat([df,pd.DataFrame(rows)],ignore_index=True).to_csv(a.out/'candidate_manifest.csv',index=False)
    print('Audit synthetic images and near duplicates before using candidate_manifest.csv for classifier training.')
if __name__=='__main__': main()
