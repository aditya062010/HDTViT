"""VS Code launcher for the complete R01–R23 project (run from any directory)."""
import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODELS = ["resnet50", "efficientnet_v2_s", "vit_b_16", "swin_t",
          "local", "global", "fixed", "adaptive"]
SEEDS = ["11", "22", "33"]
ORIGINAL = ROOT / "figures/original"
DEFAULT_RUNS = ROOT / "runs/plantvillage_comparison"
DEFAULT_REPORT = ROOT / "figures/plantvillage_comparison"
MANIFEST = ROOT / "data/plantvillage_manifest.csv"
ACTUAL_STEMS = ["R14_metrics", "R15_class_f1", "R16_confusion", "R17_roc",
                "R18_precision_recall", "R19_calibration", "R20_learning",
                "R21_complexity", "R22_crop_accuracy", "R23_superiority"]
SYNTHETIC_TITLES = ["Synthetic example images", "Accuracy and macro-F1",
    "Validation learning curves", "Confusion matrices", "Noise robustness",
    "Synthetic domain shift", "Reliability calibration", "Micro-average ROC",
    "PCA feature space", "Parameters and CPU latency", "Adaptive fusion gate",
    "Parameter/F1 trade-off", "Class-wise recall"]
ACTUAL_TITLES = ["Accuracy, precision, recall and macro-F1", "Per-disease F1",
    "Normalized confusion matrices", "Micro-ROC/AUC", "Micro precision-recall/AP",
    "Calibration/ECE", "Training and validation convergence", "Parameters and latency",
    "Crop-wise accuracy", "Paired group-bootstrap superiority"]
EXTS = ("pdf", "png", "svg")

def run(script, *args):
    subprocess.run([sys.executable, "-u", str(ROOT/script), *map(str,args)],
                   cwd=ROOT, check=True)

def filehash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def actual_complete(report):
    return (report/"comparison_provenance.json").is_file() and all(
        (report/f"{stem}.{ext}").is_file() for stem in ACTUAL_STEMS for ext in EXTS)

def prepare(exclude_unresolved=False):
    dest = ROOT/"data/PlantVillage"
    if not (dest/"download_provenance.json").is_file() or not (dest/"raw/color").is_dir():
        run("dataset_tools.py", "download", "plantvillage")
    args = ["catalog-plantvillage"]
    if exclude_unresolved:
        args.append("--exclude-unresolved")
    run("dataset_tools.py", *args)
    run("prepare_manifest.py", "--catalog", ROOT/"data/plantvillage_catalog.csv",
        "--out", MANIFEST)

def train(a):
    if not MANIFEST.is_file():
        raise FileNotFoundError("Run prepare-actual first to build the audited PlantVillage manifest.")
    if a.epochs < 1 or a.batch < 1 or a.size < 32 or a.size % 16:
        raise ValueError("Positive epochs/batch and image size >=32 divisible by 16 required.")
    args = ["--manifest", MANIFEST, "--out", a.runs, "--epochs", a.epochs,
        "--batch", a.batch, "--size", a.size, "--seeds", *SEEDS, "--modes", *MODELS,
        "--skip-plots", "--resume"]
    if a.device != "auto":
        args += ["--device", a.device]
    run("train_hdtvit.py", *args)

def report(a):
    config_path = a.runs/"config.json"
    if not config_path.is_file() or not MANIFEST.is_file():
        raise FileNotFoundError("Train the audited PlantVillage experiment first.")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    configured_manifest = Path(config["manifest"])
    if not configured_manifest.is_absolute():
        configured_manifest = ROOT/configured_manifest
    if configured_manifest.resolve() != MANIFEST.resolve():
        raise ValueError("This launcher reports only the project's audited PlantVillage manifest.")
    digest = filehash(MANIFEST)
    if config.get("manifest_sha256") != digest:
        raise ValueError("Manifest changed or run provenance missing; do not mix experiments.")
    # The marker is written only AFTER the full report is successful.
    a.report.mkdir(parents=True, exist_ok=True)
    marker = a.report/"comparison_provenance.json"
    marker.unlink(missing_ok=True)
    run("compare_10.py", "--runs", a.runs, "--out", a.report, "--bootstrap", a.bootstrap)
    official = ROOT/"data/PlantVillage/download_provenance.json"
    metadata = {
        "dataset": "PlantVillage RGB", "manifest_sha256": digest,
        "dataset_download": json.loads(official.read_text(encoding="utf-8")) if official.is_file() else None,
        "training_config": config, "run_count": 24, "bootstrap_draws": a.bootstrap,
        "source_metrics_sha256": filehash(a.runs/"all_runs.csv"),
        "completed_at_local": datetime.now().isoformat(),
        "figures": ACTUAL_STEMS
    }
    marker.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    collect(a.report)

def collect(report, dest=ROOT/"figures/all_23"):
    if not actual_complete(report):
        raise RuntimeError("R14–R23 have not all been generated from the benchmark. Run report-actual first.")
    if not all((ORIGINAL/f"R{i:02d}.{ext}").is_file() for i in range(1,14) for ext in EXTS):
        raise RuntimeError("Original figures absent. Run export first.")
    staging = dest.with_name(dest.name + "_staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    rows = []
    for i in range(1,24):
        number = f"R{i:02d}"
        stem = number if i <= 13 else ACTUAL_STEMS[i-14]
        src = ORIGINAL if i <= 13 else report
        title = SYNTHETIC_TITLES[i-1] if i <= 13 else ACTUAL_TITLES[i-14]
        for ext in EXTS:
            shutil.copyfile(src/f"{stem}.{ext}", staging/f"{number}.{ext}")
        rows.append({"figure": number, "analysis": title,
                     "source": "Archived synthetic experiment" if i <= 13 else "PlantVillage RGB benchmark",
                     "pdf": number+".pdf", "png": number+".png", "svg": number+".svg"})
    with (staging/"figure_index.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    evidence = staging/"evidence"
    evidence.mkdir()
    for name in ("comparison_provenance.json", "model_summary.csv", "all_metrics.csv",
                 "R23_paired_bootstrap.csv", "class_mapping.csv"):
        shutil.copyfile(report/name, evidence/name)
    shutil.copyfile(ROOT/"reference_results/provenance.json", evidence/"synthetic_provenance.json")
    if dest.exists():
        # Previous report is derivative, but preserve it in case manuscript used it.
        backup = dest.with_name(dest.name+"_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
        dest.rename(backup)
    staging.rename(dest)
    print(f"All 23 figures (69 image files) and evidence collected in {dest}")

def status(report):
    n = sum(all((ORIGINAL/f"R{i:02d}.{e}").is_file() for e in EXTS) for i in range(1,14))
    actual = 10 if actual_complete(report) else 0
    print(f"Original synthetic figures: {n}/13 available")
    print(f"Actual PlantVillage benchmark: {actual}/10 complete (verified report marker required)")
    print(f"Total: {n+actual}/23 complete. No benchmark values are bundled in advance.")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("verify")
    e=sub.add_parser("export"); e.add_argument("--dpi",type=int,default=600)
    sub.add_parser("replot")
    r=sub.add_parser("reproduce"); r.add_argument("--epochs",type=int,default=5)
    d=sub.add_parser("download"); d.add_argument("dataset",choices=["plantvillage","plantdoc","plantdoc-detection"])
    pr=sub.add_parser("prepare-actual"); pr.add_argument("--exclude-unresolved",action="store_true")
    for command in ("train-actual","report-actual","all-23"):
        sp=sub.add_parser(command)
        sp.add_argument("--runs",type=lambda s: Path(s).resolve(),default=DEFAULT_RUNS)
        if command != "report-actual":
            sp.add_argument("--epochs",type=int,default=30)
            sp.add_argument("--batch",type=int,default=32)
            sp.add_argument("--size",type=int,default=128)
            sp.add_argument("--device",default="auto",choices=["auto","cpu","cuda"])
        if command != "train-actual":
            sp.add_argument("--report",type=lambda s: Path(s).resolve(),default=DEFAULT_REPORT)
            sp.add_argument("--bootstrap",type=int,default=4000)
        if command == "all-23":
            sp.add_argument("--exclude-unresolved",action="store_true")
    for command in ("status","collect"):
        sp=sub.add_parser(command); sp.add_argument("--report",type=lambda s:Path(s).resolve(),default=DEFAULT_REPORT)
    a=p.parse_args()
    if a.command=="verify": run("dataset_tools.py","verify")
    elif a.command=="export": run("export_figures.py","--dpi",a.dpi)
    elif a.command=="replot": run("replot_figures.py")
    elif a.command=="reproduce":
        if a.epochs<1:p.error("Epoch count must be positive")
        out=ROOT/"runs/synthetic"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        run("diagnostic_experiments.py","--dataset",ROOT/"data/synthetic_dataset.npz","--out",out,"--epochs",a.epochs)
        run("extra_diagnostics.py","--out",out)
        print("New run (not the archived manuscript values):",out)
    elif a.command=="download": run("dataset_tools.py","download",a.dataset)
    elif a.command=="prepare-actual": prepare(a.exclude_unresolved)
    elif a.command=="train-actual": train(a)
    elif a.command=="report-actual": report(a)
    elif a.command=="status": status(a.report)
    elif a.command=="collect": collect(a.report)
    elif a.command=="all-23":
        run("dataset_tools.py","verify")
        if not all((ORIGINAL/f"R{i:02d}.{ext}").is_file() for i in range(1,14) for ext in EXTS):
            run("export_figures.py")
        if not MANIFEST.is_file():
            prepare(a.exclude_unresolved)
        train(a)
        report(a)
        status(a.report)

if __name__=="__main__": main()
