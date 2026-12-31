"""Frozen checkpoint cross-domain evaluation and optional LIME on real held-out images."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np,pandas as pd,torch
from PIL import Image
from train_hdtvit import HDTViT, Images, evaluate, score, read_manifest
from torch.utils.data import DataLoader

def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',type=Path,required=True); p.add_argument('--source-manifest',type=Path,required=True); p.add_argument('--target',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--lime',action='store_true'); a=p.parse_args()
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); ck=torch.load(a.checkpoint,map_location=device,weights_only=True); mapping=ck['mapping']; model=HDTViT(len(mapping),ck['mode'],ck['size']).to(device); model.load_state_dict(ck['model']); model.eval()
    src,_=read_manifest(a.source_manifest); target=pd.read_csv(a.target,dtype=str,keep_default_na=False); assert {'path','label','group'}<=set(target); assert not target.path.duplicated().any()
    source_hash={hashlib.sha256((a.source_manifest.parent/p).read_bytes()).digest() for p in src.path}; duplicate=target.path.map(lambda p:hashlib.sha256((a.target.parent/p).read_bytes()).digest() in source_hash); n=len(target); target=target[~duplicate & target.label.isin(mapping)].copy(); assert len(target)>0
    ds=Images(target,a.target.parent,mapping,ck['size']); y,p,_,idx,_=evaluate(model,DataLoader(ds,batch_size=32),device); a.out.mkdir(parents=True,exist_ok=True); result=score(y,p,len(mapping)); result.update(total_target=n,evaluated=len(y),exact_duplicates=int(duplicate.sum()),class_support={label:int((y==i).sum()) for label,i in mapping.items()}); (a.out/'metrics.json').write_text(json.dumps(result,indent=2)); pd.DataFrame({'path':ds.df.iloc[idx].path,'true':y,'pred':p}).to_csv(a.out/'predictions.csv',index=False)
    if a.lime:
        from lime.lime_image import LimeImageExplainer
        import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
        im=np.asarray(Image.open(a.target.parent/target.iloc[0].path).convert('RGB').resize((ck['size'],ck['size'])))
        def predict(images):
            x=(np.asarray(images,dtype=np.float32)/255-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
            with torch.no_grad(): return model(torch.from_numpy(x.transpose(0,3,1,2).copy()).to(device)).softmax(-1).cpu().numpy()
        expl=LimeImageExplainer(random_state=11).explain_instance(im,predict,top_labels=1,num_samples=1000,random_seed=11); label=expl.top_labels[0]; img,mask=expl.get_image_and_mask(label,positive_only=True,num_features=5,hide_rest=False); plt.imshow(img); plt.contour(mask,levels=[.5],colors='yellow'); plt.axis('off'); plt.savefig(a.out/'lime.png',dpi=200); plt.close(); (a.out/'lime.json').write_text(json.dumps({'class':int(label),'local_fit_R2':float(expl.score),'weights':[[int(k),float(v)] for k,v in expl.local_exp[label]]},indent=2))
if __name__=='__main__': main()
