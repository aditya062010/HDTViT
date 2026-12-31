"""Export the exact original PDF graphics to vector PDF/SVG and 600-dpi PNG."""
import argparse
from pathlib import Path
import shutil
import csv
import pymupdf
ROOT=Path(__file__).resolve().parent
TITLES=['Dataset illustration','Accuracy and macro-F1','Validation learning curves','Confusion matrices','Noise robustness','Synthetic domain shift','Reliability calibration','Micro-average ROC','PCA feature space','Parameter count and CPU latency','Adaptive fusion gate','Parameter/F1 trade-off','Class-wise recall']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=ROOT/'reference_results')
    p.add_argument('--out',type=Path,default=ROOT/'figures'/'original')
    p.add_argument('--dpi',type=int,default=600)
    a=p.parse_args()
    if a.dpi<=0: p.error('DPI must be positive')
    a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for i,title in enumerate(TITLES,1):
        stem=f'R{i:02}'; src=a.source/f'{stem}.pdf'
        dest=a.out/f'{stem}.pdf'
        if src.resolve()!=dest.resolve():shutil.copyfile(src,dest)
        with pymupdf.open(src) as doc:
            if len(doc)!=1:raise ValueError(f'{src}: expected one page')
            page=doc[0]; pix=page.get_pixmap(dpi=a.dpi,alpha=False)
            pix.save(a.out/f'{stem}.png')
            (a.out/f'{stem}.svg').write_text(page.get_svg_image(text_as_path=True),encoding='utf-8')
            rows.append([stem,title,pix.width,pix.height,a.dpi])
            print(f'{stem} — {title}: {pix.width} x {pix.height}')
    with (a.out/'figure_index.csv').open('w',newline='',encoding='utf-8') as f:
        csv.writer(f).writerows([['figure','description','png_width','png_height','dpi'],*rows])
    print(f'Exported {len(rows)} figures x 3 formats: {a.out.resolve()}')
if __name__=='__main__':main()
