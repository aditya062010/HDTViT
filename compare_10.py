"""R14-R23: compare measured PlantVillage predictions from train_hdtvit.py."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
    accuracy_score, roc_curve, auc, precision_recall_curve,
    average_precision_score)

MODELS = ["resnet50", "efficientnet_v2_s", "vit_b_16", "swin_t",
          "local", "global", "fixed", "adaptive"]
NAMES = ["ResNet-50", "EfficientNetV2-S", "ViT-B/16", "Swin-T",
         "Local CNN", "Global ViT", "Fixed fusion", "HDTViT"]
SEEDS = [11, 22, 33]
COLORS = ["#4169A1", "#58A5BF", "#8A70B4", "#6C9C83",
          "#929292", "#C49B4E", "#AC795D", "#C03739"]

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bootstrap", type=int, default=4000)
    a = p.parse_args()
    if a.bootstrap < 1000:
        p.error("Use at least 1000 paired bootstrap draws.")
    a.out.mkdir(parents=True, exist_ok=True)
    run = pd.read_csv(a.runs / "all_runs.csv")
    mapping = json.loads((a.runs / "class_mapping.json").read_text())
    classes = [x for x, _ in sorted(mapping.items(), key=lambda x: x[1])]
    K = len(classes)
    if K < 2 or sorted(mapping.values()) != list(range(K)):
        raise ValueError("Invalid class mapping.")
    exp = {(m, s) for m in MODELS for s in SEEDS}
    if len(run) != len(exp) or set(zip(run["mode"],run.seed)) != exp:
        raise ValueError("Expected all eight models x three seeds exactly once.")
    ids = np.arange(K); x = np.arange(len(MODELS))
    pd.DataFrame({"class_id": ids, "class_name": classes}).to_csv(
        a.out / "class_mapping.csv", index=False)
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"})
    def save(fig, stem):
        fig.tight_layout()
        for ext in ("pdf", "png", "svg"):
            fig.savefig(a.out / f"{stem}.{ext}", dpi=600, bbox_inches="tight")
        plt.close(fig)
    def csv(df, name):
        df.to_csv(a.out / f"{name}.csv", index=False)
    def f1_cm(cm):
        den = cm.sum(0) + cm.sum(1)
        return np.divide(2*cm.diagonal(), den, out=np.zeros(K), where=den>0)
    def reliability(q, y):
        conf = q.max(1); correct = q.argmax(1) == y
        b = np.minimum((conf*10).astype(int), 9)
        bins = [(j, conf[b==j].mean(), correct[b==j].mean(), int((b==j).sum()))
                for j in range(10) if (b==j).any()]
        ece = sum(n*abs(c-acc) for _,c,acc,n in bins)/len(y)
        return bins, ece

    # Check every held-out sample, leaf group, class and seed matches.
    base = None; predictions = {}; probs11 = {}; cms = []; records = []
    histories = []; classrows = []; crop_rows = []; cal_rows = []
    for mi,m in enumerate(MODELS):
        for s in SEEDS:
            folder = a.runs / f"{m}_{s}"
            d = pd.read_csv(folder / "predictions.csv", dtype={"path":str,"group":str,"label":str})
            key = d[["path","group","label","true_id"]].reset_index(drop=True)
            if key.isna().any().any() or key.path.duplicated().any():
                raise ValueError("Invalid held-out sample identifiers.")
            if base is None: base = key.copy()
            elif not key.equals(base): raise ValueError(f"Test sets differ: {m}, {s}")
            y = d.true_id.to_numpy(dtype=int); pred = d.pred_id.to_numpy(dtype=int)
            q = d[[f"prob_{j}" for j in ids]].to_numpy(dtype=float)
            if (set(y)!=set(ids) or not set(pred)<=set(ids)
                or not np.array_equal(d.label.map(mapping).to_numpy(),y)
                or not np.isfinite(q).all() or (q<0).any() or (q>1).any()
                or not np.allclose(q.sum(1),1,atol=1e-4)
                or not np.array_equal(q.argmax(1),pred)):
                raise ValueError(f"Invalid predictions: {m}, {s}")
            predictions[m,s] = pred
            if s == SEEDS[0]: probs11[m] = q
            cm = confusion_matrix(y,pred,labels=ids)
            per_f1 = f1_cm(cm)
            cms.append((m,s,cm))
            precision,recall,f1,_ = precision_recall_fscore_support(
                y,pred,labels=ids,average="macro",zero_division=0)
            bins,ece = reliability(q,y)
            onehot = np.eye(K)[y].ravel()
            fpr,tpr,_ = roc_curve(onehot,q.ravel())
            row = run[(run["mode"]==m)&(run.seed==s)].iloc[0]
            records.append(dict(model=m,seed=s,accuracy=accuracy_score(y,pred),
                macro_precision=precision,macro_recall=recall,macro_f1=f1,
                micro_auc=auc(fpr,tpr),micro_ap=average_precision_score(onehot,q.ravel()),
                ece=ece,params=int(row.params),latency_ms=float(row.latency_ms)))
            for j,f in enumerate(per_f1):
                classrows.append(dict(model=m,seed=s,class_id=j,class_name=classes[j],f1=f))
            # PlantVillage class names follow crop___disease.
            crops = d.label.str.split("___",n=1).str[0].to_numpy()
            for crop in np.unique(crops):
                z = crops==crop
                crop_rows.append(dict(model=m,seed=s,crop=crop,n=int(z.sum()),
                                      accuracy=float((pred[z]==y[z]).mean())))
            for b,c,acc,n in bins:
                cal_rows.append(dict(model=m,seed=s,bin=b,confidence=c,accuracy=acc,n=n))
            h = pd.read_csv(folder/"history.csv")
            h["model"]=m; h["seed"]=s; histories.append(h)
    y=base.true_id.to_numpy(dtype=int)
    D=pd.DataFrame(records); csv(D,"all_metrics")
    metrics=["accuracy","macro_precision","macro_recall","macro_f1"]
    S=D.groupby("model")[metrics+["micro_auc","micro_ap","ece","params","latency_ms"]].agg(["mean","std"]).reindex(MODELS)
    S.to_csv(a.out/"model_summary.csv")

    # R14: macro metrics / mean +/- sample standard deviation over three seeds.
    fig,ax=plt.subplots(figsize=(11,4.6))
    for j,k in enumerate(metrics):
        ax.bar(x+(j-1.5)*.19,S[k]["mean"],.19,yerr=S[k]["std"],capsize=2,
               label=k.replace("_"," ").title())
    ax.set_xticks(x,NAMES,rotation=25,ha="right"); ax.set_ylim(0,1.08)
    ax.set_ylabel("Score"); ax.legend(ncol=4); save(fig,"R14_metrics")

    # R15: per-class mean F1.
    C=pd.DataFrame(classrows); csv(C,"R15_class_f1")
    mat=C.groupby(["class_id","model"]).f1.mean().unstack().reindex(index=ids,columns=MODELS)
    fig,ax=plt.subplots(figsize=(8,max(7,K*.24)))
    im=ax.imshow(mat,vmin=0,vmax=1,cmap="viridis",aspect="auto")
    ax.set_xticks(x,NAMES,rotation=35,ha="right"); ax.set_yticks(ids,classes,fontsize=7)
    fig.colorbar(im,ax=ax,label="Mean F1"); save(fig,"R15_class_f1")

    # R16: averaged row-normalized confusion matrices for all three seeds.
    fig,axs=plt.subplots(2,4,figsize=(14,7.6))
    for m,n,ax in zip(MODELS,NAMES,axs.ravel()):
        cm=np.mean([c/c.sum(1,keepdims=True) for mm,ss,c in cms if mm==m],axis=0)
        pd.DataFrame(cm,index=classes,columns=classes).to_csv(a.out/f"R16_confusion_{m}.csv")
        ax.imshow(cm,vmin=0,vmax=1,cmap="Blues"); ax.set_title(n)
        ax.set(xlabel="Predicted class ID",ylabel="True class ID")
    save(fig,"R16_confusion")

    # R17 and R18: fixed, predeclared seed 11, micro-averaged OvR curves.
    onehot=np.eye(K)[y].ravel()
    fig1,ax1=plt.subplots(figsize=(7,5)); fig2,ax2=plt.subplots(figsize=(7,5))
    rocrows=[]; prrows=[]
    for m,n,c in zip(MODELS,NAMES,COLORS):
        q=probs11[m].ravel(); fpr,tpr,_=roc_curve(onehot,q)
        precision,recall,_=precision_recall_curve(onehot,q)
        ap=average_precision_score(onehot,q)
        ax1.plot(fpr,tpr,color=c,label=f"{n}: {auc(fpr,tpr):.4f}")
        ax2.plot(recall,precision,color=c,label=f"{n}: {ap:.4f}")
        rocrows.append(pd.DataFrame({"model":m,"fpr":fpr,"tpr":tpr}))
        prrows.append(pd.DataFrame({"model":m,"recall":recall,"precision":precision}))
    ax1.plot([0,1],[0,1],"--",color="gray")
    ax1.set(xlabel="False-positive rate",ylabel="True-positive rate",title="Micro ROC (seed 11)")
    ax2.set(xlabel="Recall",ylabel="Precision",title="Micro precision-recall (seed 11)")
    ax1.legend(fontsize=7); ax2.legend(fontsize=7)
    csv(pd.concat(rocrows,ignore_index=True),"R17_roc")
    csv(pd.concat(prrows,ignore_index=True),"R18_precision_recall")
    save(fig1,"R17_roc"); save(fig2,"R18_precision_recall")

    # R19: reliability curves for seed 11; mean ECE in model_summary.csv.
    cal=pd.DataFrame(cal_rows); csv(cal,"R19_calibration")
    fig,ax=plt.subplots(figsize=(7,5)); ax.plot([0,1],[0,1],"--",color="gray")
    for m,n,c in zip(MODELS,NAMES,COLORS):
        z=cal[(cal.model==m)&(cal.seed==11)]
        e=D[(D.model==m)&(D.seed==11)].ece.iloc[0]
        ax.plot(z.confidence,z.accuracy,"o-",color=c,label=f"{n}: {e:.3f}")
    ax.set(xlabel="Confidence",ylabel="Observed accuracy",xlim=(0,1),ylim=(0,1))
    ax.legend(fontsize=7); save(fig,"R19_calibration")

    # R20: mean learning curves, with sample-SD shading on validation F1.
    H=pd.concat(histories,ignore_index=True); csv(H,"R20_learning")
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    for m,n,c in zip(MODELS,NAMES,COLORS):
        g=H[H.model==m].groupby("epoch")
        loss=g.train_loss.mean(); mean=g.val_macro_f1.mean(); sd=g.val_macro_f1.std()
        axs[0].plot(loss.index,loss,color=c,label=n)
        axs[1].plot(mean.index,mean,color=c,label=n)
        axs[1].fill_between(mean.index,mean-sd,mean+sd,color=c,alpha=.1)
    axs[0].set(xlabel="Epoch",ylabel="Training loss")
    axs[1].set(xlabel="Epoch",ylabel="Validation macro-F1")
    axs[1].legend(fontsize=7); save(fig,"R20_learning")

    # R21: parameter count and measured single-image latency.
    fig,axs=plt.subplots(1,2,figsize=(12,4.5))
    axs[0].bar(x,S["params"]["mean"]/1e6,color=COLORS)
    axs[1].bar(x,S["latency_ms"]["mean"],yerr=S["latency_ms"]["std"],color=COLORS,capsize=3)
    axs[0].set_ylabel("Parameters (millions)"); axs[1].set_ylabel("Latency (ms/image)")
    for ax in axs: ax.set_xticks(x,NAMES,rotation=35,ha="right")
    save(fig,"R21_complexity")

    # R22: crop-wise accuracy, averaged across seeds.
    crops=pd.DataFrame(crop_rows); csv(crops,"R22_crop_accuracy")
    mat=crops.groupby(["crop","model"]).accuracy.mean().unstack().reindex(columns=MODELS)
    fig,ax=plt.subplots(figsize=(9,max(5,len(mat)*.4)))
    im=ax.imshow(mat,vmin=0,vmax=1,cmap="viridis",aspect="auto")
    ax.set_xticks(x,NAMES,rotation=35,ha="right"); ax.set_yticks(range(len(mat)),mat.index)
    fig.colorbar(im,ax=ax,label="Mean accuracy"); save(fig,"R22_crop_accuracy")

    # R23: paired physical-leaf group bootstrap across common test samples.
    # Bonferroni-adjusted percentile intervals: approximate family-wise 95%,
    # conditional on these three trained seeds (not a population of training runs).
    groups,gi=np.unique(base.group.to_numpy(dtype=str),return_inverse=True)
    G=len(groups)
    if G<2: raise ValueError("Need independent test leaf groups.")
    rng=np.random.default_rng(2026)
    codes={(m,s):y*K+predictions[m,s] for m in MODELS for s in SEEDS}
    diffs=np.empty((a.bootstrap,len(MODELS)-1))
    for b in range(a.bootstrap):
        count=np.bincount(rng.integers(G,size=G),minlength=G); w=count[gi]
        score=[]
        for m in MODELS:
            z=[f1_cm(np.bincount(codes[m,s],weights=w,minlength=K*K).reshape(K,K)).mean()
               for s in SEEDS]
            score.append(np.mean(z))
        diffs[b]=score[-1]-np.array(score[:-1])
    alpha=.05/(len(MODELS)-1)
    mu=S["macro_f1"]["mean"].to_numpy()
    delta=mu[-1]-mu[:-1]
    lo,hi=np.quantile(diffs,[alpha/2,1-alpha/2],axis=0)
    result=pd.DataFrame(dict(baseline=MODELS[:-1],delta_macro_f1=delta,
        lower_adjusted_ci=lo,upper_adjusted_ci=hi,
        superiority_supported=(delta>0)&(lo>0)))
    csv(result,"R23_paired_bootstrap")
    fig,ax=plt.subplots(figsize=(8,5)); z=np.arange(len(delta))
    ax.hlines(z,100*lo,100*hi,color="#555555",lw=2)
    ax.scatter(100*delta,z,color=COLORS[-1],zorder=3)
    ax.axvline(0,color="black",linestyle="--")
    ax.set_yticks(z,NAMES[:-1]); ax.set_xlabel("HDTViT minus baseline macro-F1 (percentage points)")
    ax.set_title("Paired leaf-group bootstrap; family-wise 95% intervals")
    save(fig,"R23_superiority")
    print(S["macro_f1"].round(5))
    print(result.to_string(index=False))
    print(f"Ten comparison figures, in PDF/PNG/SVG, saved to {a.out}")

if __name__=="__main__":
    main()
