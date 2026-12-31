"""Aggregate frozen HDTViT embeddings from timestamped images for paired_yield.py.
Requires paired rows with pair_id,district,origin,target_date,yield,baseline,split,x_* and image CSV pair_id,path,captured_at.
Checkpoint must be trained without using validation/test images or their labels; this script checks dates, not provenance.
"""
import argparse
from pathlib import Path
import pandas as pd, numpy as np, torch
from PIL import Image
from train_hdtvit import HDTViT

def main():
    p=argparse.ArgumentParser(); p.add_argument('--pairs',type=Path,required=True); p.add_argument('--images',type=Path,required=True); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--out',type=Path,required=True); a=p.parse_args(); pairs=pd.read_csv(a.pairs,dtype={'pair_id':str}); images=pd.read_csv(a.images,dtype={'pair_id':str}); assert pairs.pair_id.is_unique and set(images.pair_id)==set(pairs.pair_id)
    images['captured_at']=pd.to_datetime(images.captured_at,errors='raise'); pairs['origin']=pd.to_datetime(pairs.origin,errors='raise'); joined=images.merge(pairs[['pair_id','origin','split']],on='pair_id',validate='many_to_one'); assert (joined.captured_at<=joined.origin).all() and joined.groupby('path').split.nunique().max()==1
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load(a.checkpoint,map_location=dev,weights_only=True); model=HDTViT(len(ck['mapping']),ck['mode'],ck['size']).to(dev); model.load_state_dict(ck['model']); model.eval(); rows=[]
    with torch.no_grad():
        for key,g in joined.groupby('pair_id'):
            embeddings=[]
            for path in g.path:
                with Image.open(a.images.parent/path) as im: x=np.asarray(im.convert('RGB').resize((ck['size'],ck['size'])),dtype=np.float32)/255
                x=(x-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32); _,f=model(torch.from_numpy(x.transpose(2,0,1).copy())[None].to(dev),True); embeddings.append(f.cpu().numpy()[0])
            rows.append({'pair_id':key,**{f'v_{i}':float(v) for i,v in enumerate(np.mean(embeddings,axis=0))}})
    pairs.merge(pd.DataFrame(rows),on='pair_id',validate='one_to_one').to_csv(a.out,index=False)
if __name__=='__main__': main()
