"""Validate saved image AUROC and print category-balanced macro averages."""
from pathlib import Path
import json
from zipfile import ZipFile
import pandas as pd
from sklearn.metrics import roc_auc_score

def main():
    """Read results relative to this script; require the full experimental grid."""
    root=Path(__file__).resolve().parent/'results'
    rows = []
    with ZipFile(root / "evaluations.zip") as archive:
        paths = sorted(p for p in archive.namelist() if p.endswith("/metrics.json"))
        if len(paths) != 450:
            raise ValueError(f"Expected 450 runs, found {len(paths)}")
        for path in paths:
            m = json.loads(archive.read(path))
            with archive.open(path.replace("metrics.json", "image_scores.csv")) as stream:
                scores = pd.read_csv(stream)
            if abs(roc_auc_score(scores.label, scores.score) - m["image_auroc"]) >= 1e-10:
                raise ValueError(f"Image AUROC mismatch: {path}")
            rows.append({k: m[k] for k in ["category", "model", "k", "seed", "image_auroc", "pixel_auroc"]})
    runs=pd.DataFrame(rows)
    assert not runs.duplicated(['category','model','k','seed']).any()
    # Average seeds before averaging categories so each category has equal weight.
    per_category=runs.groupby(['category','model','k'])[['image_auroc','pixel_auroc']].mean()
    macro=per_category.groupby(['model','k']).mean()
    print('450 unique runs; all saved image AUROCs verified.')
    print((100*macro).round(3).to_string())
    macro.to_csv(root/'macro_summary.csv')

if __name__=='__main__':
    main()
