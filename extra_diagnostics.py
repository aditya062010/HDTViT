"""Class-wise recall from saved held-out predictions; usable with diagnostic or real CSV."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import argparse

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('results'));a=p.parse_args();rows=[]
    for m in ['local','global','fixed','adaptive']:
        z=np.load(a.out/f'{m}_seed11.npz');c=confusion_matrix(z['true'],z['prob'].argmax(1),labels=range(4));rows.append(c.diagonal()/c.sum(1))
    d=pd.DataFrame(rows,index=['CNN','ViT','Fixed','HDTViT'],columns=['H-small','H-large','V-small','V-large']);d.to_csv(a.out/'class_recall_seed11.csv')
    ax=d.T.plot.bar(figsize=(5,3.2),color=['#526F91','#B66A43','#648B67','#755CA8']);ax.set(ylabel='Recall',ylim=(0,1.05));ax.tick_params(axis='x',rotation=25);ax.legend(ncol=2,fontsize=8);ax.figure.tight_layout();[(ax.figure.savefig(a.out/f'R13.{ext}',bbox_inches='tight',dpi=600)) for ext in ('pdf','png','svg')];plt.close(ax.figure)
if __name__=='__main__':main()
