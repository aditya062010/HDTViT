"""Inspect the archived synthetic data and optionally acquire real agricultural data."""
import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path, PurePosixPath
import numpy as np

ROOT = Path(__file__).resolve().parent
SYNTHETIC_SHA = "5c62ff594f38801779c6f467501add1bcd0e87e0ef78fadc7040d99d468d2516"
SPLITS = {"train": 256, "val": 80, "test": 120, "shift": 120}
PV_REPO = "mohanty/PlantVillage"
PD_REPO = "https://github.com/pratikkayal/PlantDoc-Dataset.git"
DETECTION_REPO = "https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset.git"

def validate_synthetic(path):
    path = Path(path)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != SYNTHETIC_SHA:
        raise ValueError("Synthetic archive does not match the original manuscript SHA-256.")
    with np.load(path, allow_pickle=False) as z:
        for split, n in SPLITS.items():
            x, y = z[f"{split}_x"], z[f"{split}_y"]
            if x.shape != (n,3,64,64) or x.dtype != np.float32 or not np.isfinite(x).all() or np.min(x)<0 or np.max(x)>1:
                raise ValueError(f"Invalid image array: {split}")
            if y.shape != (n,) or y.dtype != np.int64 or set(y.tolist()) != set(range(4)):
                raise ValueError(f"Invalid label array: {split}")
    print(f"Validated exact synthetic archive ({sum(SPLITS.values())} images). SHA-256: {digest}")

def download_plantvillage(dest, revision=None):
    """Download publisher-hosted archive and group/split metadata; extract RGB only."""
    from huggingface_hub import HfApi, hf_hub_download
    dest.mkdir(parents=True,exist_ok=True)
    stamp = dest/'download_provenance.json'
    if stamp.exists():
        saved=json.loads(stamp.read_text())
        if revision is not None and revision != saved['revision']:
            raise ValueError("Use another directory for a different dataset revision.")
        revision = saved['revision']
    revision = HfApi().dataset_info(PV_REPO,revision=revision).sha
    files = ['data.zip','leaf_grouping/leaf-map.json','splits/color_train.txt','splits/color_test.txt']
    cache={}
    for name in files:
        print(f"Downloading {name} from {PV_REPO} @ {revision}",flush=True)
        cache[name]=Path(hf_hub_download(repo_id=PV_REPO,repo_type='dataset',filename=name,revision=revision))
    for name in files[1:]:
        p=dest/name
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(cache[name],p)
    count=0
    with zipfile.ZipFile(cache['data.zip']) as archive:
        for entry in archive.infolist():
            rel=PurePosixPath(entry.filename)
            if rel.parts[:2]!=('raw','color') or entry.is_dir():
                continue
            if '..' in rel.parts or '\\' in entry.filename:
                raise ValueError('Unsafe ZIP path')
            target=dest.joinpath(*rel.parts)
            target.parent.mkdir(parents=True,exist_ok=True)
            with archive.open(entry) as src, target.open('wb') as out:
                shutil.copyfileobj(src,out)
            count+=1
    if not count:
        raise ValueError("Expected raw/color image tree not found in archive; check publisher layout.")
    stamp.write_text(json.dumps({'source':f'https://huggingface.co/datasets/{PV_REPO}','revision':revision,'extracted_rgb_files':count,'files':files},indent=2),encoding='utf-8')
    print(f'Extracted {count} RGB files into {dest}')

def clone(repo, dest):
    if shutil.which('git') is None:
        raise RuntimeError('Install Git for Windows: https://git-scm.com/downloads')
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        subprocess.run(['git','clone','--depth','1',repo,str(dest)],check=True)
    rev=subprocess.check_output(['git','-C',str(dest),'rev-parse','HEAD'],text=True).strip()
    origin=subprocess.check_output(['git','-C',str(dest),'remote','get-url','origin'],text=True).strip()
    if origin != repo:
        raise ValueError('Existing directory has a different Git remote.')
    (dest/'download_provenance.json').write_text(json.dumps({'source':repo,'revision':rev},indent=2),encoding='utf-8')
    print(f'Ready: {dest} @ {rev}')

def plantvillage_catalog(dest,out,exclude_unresolved=False):
    """Respect publisher test split; split publisher training leaves into train/validation.
    Never invent IDs for unmatched or ambiguous leaves.
    """
    import pandas as pd
    from sklearn.model_selection import StratifiedGroupKFold
    import os
    out.parent.mkdir(parents=True,exist_ok=True)
    mapping=json.loads((dest/'leaf_grouping/leaf-map.json').read_text(encoding='utf-8'))
    rows=[]; unresolved=[]
    for split in ('train','test'):
        for line in (dest/f'splits/color_{split}.txt').read_text(encoding='utf-8').splitlines():
            rel=PurePosixPath(line.strip())
            if not line.strip(): continue
            if rel.parts[:2]!=('raw','color') or len(rel.parts)!=4 or '..' in rel.parts or '\\' in line:
                raise ValueError(f'Unexpected split path: {line}')
            label=rel.parts[2]; filename=rel.name
            image_id=filename.replace('_final_masked','').split('___')[-1].split('copy')[0]
            for ext in ('.jpg','.JPG','.png','.PNG'):
                image_id=image_id.replace(ext,'')
            suggestions=mapping.get(image_id.strip().lower(),[])
            if not isinstance(suggestions,list):
                raise ValueError('Unexpected leaf map format')
            candidates=suggestions if len(suggestions)==1 else [x for x in suggestions if label in x]
            q=dest.joinpath(*rel.parts)
            if not q.is_file(): raise FileNotFoundError(q)
            row={'path':os.path.relpath(q.resolve(),out.parent.resolve()),'label':label,'split':split}
            if len(set(candidates))==1 and candidates[0]:
                rows.append({**row,'group':str(candidates[0])})
            else:
                unresolved.append({**row,'reason':'unmatched or ambiguous publisher leaf ID'})
    audit=out.parent/'unresolved_leaf_ids.csv'
    pd.DataFrame(unresolved,columns=['path','label','split','reason']).to_csv(audit,index=False)
    print(f'{len(rows)} resolved, {len(unresolved)} unresolved; audit: {audit}')
    if unresolved and not exclude_unresolved:
        raise ValueError('Review unresolved_leaf_ids.csv. Supply verified metadata or explicitly use --exclude-unresolved to exclude these images and report the exclusion.')
    df=pd.DataFrame(rows)
    if df.empty or df.groupby('group').split.nunique().max()>1:
        raise ValueError('Leaf IDs absent or overlapping official train/test')
    tr=df[df.split=='train']
    folds=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=42)
    for _, v in folds.split(tr,tr.label,tr.group):
        val_indices=tr.index[v]
        if set(tr.loc[val_indices,'label'])==set(df.label) and set(tr.drop(val_indices).label)==set(df.label):
            break
    else:
        raise ValueError('No validation fold covers all classes.')
    df.loc[val_indices,'split']='val'
    if set(df[df.split=='test'].label)!=set(df.label):
        raise ValueError('Official test taxonomy incomplete after exclusions.')
    df[['path','label','group','split']].to_csv(out,index=False)
    print(pd.crosstab(df.label,df.split))
    print('Catalog written; run prepare_manifest.py for exact-duplicate and image audit.')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='command',required=True)
    sub=sp.add_parser('verify');sub.add_argument('--dataset',type=Path,default=ROOT/'data/synthetic_dataset.npz')
    sub=sp.add_parser('download');sub.add_argument('dataset',choices=['plantvillage','plantdoc','plantdoc-detection']);sub.add_argument('--dest',type=Path);sub.add_argument('--revision')
    sub=sp.add_parser('catalog-plantvillage');sub.add_argument('--dest',type=Path,default=ROOT/'data/PlantVillage');sub.add_argument('--out',type=Path,default=ROOT/'data/plantvillage_catalog.csv');sub.add_argument('--exclude-unresolved',action='store_true')
    a=p.parse_args()
    if a.command=='verify': validate_synthetic(a.dataset)
    elif a.command=='catalog-plantvillage':plantvillage_catalog(a.dest,a.out,a.exclude_unresolved)
    elif a.dataset=='plantvillage':download_plantvillage(a.dest or ROOT/'data/PlantVillage',a.revision)
    elif a.dataset=='plantdoc':clone(PD_REPO,a.dest or ROOT/'data/PlantDoc')
    else:clone(DETECTION_REPO,a.dest or ROOT/'data/PlantDocDetection')
if __name__=='__main__':main()
