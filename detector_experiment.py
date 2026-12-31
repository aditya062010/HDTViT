"""Train Faster R-CNN on training annotations; evaluate held-out single-class localization AP50 and crop all splits.
Annotation CSV: path,label,group,split,xmin,ymin,xmax,ymax; one row per annotated box. Coordinates in original pixels.
"""
import argparse, random, tempfile
from pathlib import Path
import pandas as pd, numpy as np, torch
from PIL import Image
from torch.utils.data import Dataset,DataLoader
from train_hdtvit import read_manifest,seed_all
class Boxes(Dataset):
    def __init__(self,d,root): self.items=list(d.groupby('path')); self.root=root
    def __len__(self): return len(self.items)
    def __getitem__(self,i):
        path,g=self.items[i]; im=Image.open(self.root/path).convert('RGB'); x=torch.from_numpy(np.asarray(im,dtype=np.float32).transpose(2,0,1).copy()/255); boxes=torch.tensor(g[['xmin','ymin','xmax','ymax']].to_numpy(float),dtype=torch.float32)
        if not torch.isfinite(boxes).all() or not (boxes[:,2:]>boxes[:,:2]).all() or (boxes<0).any() or (boxes[:,2]>im.width).any() or (boxes[:,3]>im.height).any(): raise ValueError('Invalid bounding boxes: '+path)
        return x,{'boxes':boxes,'labels':torch.ones(len(boxes),dtype=torch.long)},path

def main():
    from torchvision.models.detection import fasterrcnn_mobilenet_v3_large_320_fpn
    from torchvision.ops import box_iou
    p=argparse.ArgumentParser(); p.add_argument('--annotations',type=Path,required=True); p.add_argument('--out',type=Path,required=True); p.add_argument('--epochs',type=int,default=10); a=p.parse_args(); seed_all(11); d=pd.read_csv(a.annotations); m=d[['path','label','group','split']].drop_duplicates(); a.out.mkdir(parents=True,exist_ok=True); check=None
    try:
        with tempfile.NamedTemporaryFile(dir=a.annotations.parent,suffix='.csv',delete=False) as f: check=Path(f.name)
        m.to_csv(check,index=False); read_manifest(check); assert len(m)==m.path.nunique()
    finally:
        if check is not None: check.unlink(missing_ok=True)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu'); net=fasterrcnn_mobilenet_v3_large_320_fpn(weights=None,weights_backbone=None,num_classes=2).to(dev); opt=torch.optim.AdamW(net.parameters(),lr=1e-4)
    train=Boxes(d[d.split=='train'],a.annotations.parent)
    for epoch in range(a.epochs):
        net.train()
        for images,targets,_ in DataLoader(train,batch_size=2,shuffle=True,collate_fn=lambda b:tuple(zip(*b))):
            opt.zero_grad(); loss=sum(net([x.to(dev) for x in images],[{k:v.to(dev) for k,v in t.items()} for t in targets]).values()); loss.backward(); opt.step()
        print(epoch+1,float(loss),flush=True)
    torch.save(net.state_dict(),a.out/'detector.pt'); net.eval(); detections=[]; n_gt=0; rows=[]; meta=m.set_index('path')
    with torch.no_grad():
        for i,(x,t,path) in enumerate(Boxes(d,a.annotations.parent)):
            result=net([x.to(dev)])[0]; boxes=result['boxes'].cpu(); scores=result['scores'].cpu(); gt=t['boxes']; matched=set(); is_test=meta.loc[path,'split']=='test'
            if is_test:
                n_gt+=len(gt)
                for j in scores.argsort(descending=True):
                    ious=box_iou(boxes[j:j+1],gt)[0]; order=ious.argsort(descending=True); match=next((int(k) for k in order if float(ious[k])>=.5 and int(k) not in matched),None); detections.append((float(scores[j]),int(match is not None)))
                    if match is not None: matched.add(match)
            im=Image.open(a.annotations.parent/path).convert('RGB'); dest=(a.out/f'crop_{i}.png').resolve()
            if len(scores) and scores.max()>=.5:
                b=boxes[scores.argmax()].tolist(); im=im.crop((max(0,int(b[0])),max(0,int(b[1])),min(im.width,int(np.ceil(b[2]))),min(im.height,int(np.ceil(b[3])))))
            im.save(dest); rows.append(dict(path=str(dest),**meta.loc[path].to_dict()))
    pairs=sorted(detections,key=lambda r:-r[0]); tp=np.cumsum([r[1] for r in pairs]); recall=tp/max(n_gt,1); precision=tp/np.arange(1,len(tp)+1); ap=np.mean([max(precision[recall>=r],default=0.) for r in np.linspace(0,1,101)]); pd.DataFrame(rows).to_csv(a.out/'cropped_manifest.csv',index=False); pd.DataFrame([{'AP50':ap,'gt_boxes':n_gt}]).to_csv(a.out/'localization.csv',index=False)
if __name__=='__main__': main()
