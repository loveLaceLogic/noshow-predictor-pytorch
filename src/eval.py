from __future__ import annotations

import json
from pathlib import Path
import torch
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score

from .dataset import load_and_prepare
from .model import NoShowMLP

CUTOFFS = [0.2, 0.3, 0.5]


def main() -> None:
    out_dir = Path("outputs")
    ckpt = torch.load(out_dir / "model.pt", map_location="cpu")
    data = load_and_prepare("data/appointments.csv")

    model = NoShowMLP(ckpt["n_features"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        probs = torch.sigmoid(model(torch.tensor(data.X_test))).numpy()

    y_true = data.y_test
    metrics = {"roc_auc": round(float(roc_auc_score(y_true, probs)), 3), "cutoffs": {}}
    print("Test ROC AUC:", metrics["roc_auc"])
    print("Cutoff | Precision | Recall | F1 | Flagged")

    for cutoff in CUTOFFS:
        preds = probs >= cutoff
        row = {
            "precision": round(float(precision_score(y_true, preds, zero_division=0)), 3),
            "recall": round(float(recall_score(y_true, preds, zero_division=0)), 3),
            "f1": round(float(f1_score(y_true, preds, zero_division=0)), 3),
            "flagged": round(float(preds.mean()), 3),
        }
        metrics["cutoffs"][str(cutoff)] = row
        print(cutoff, "|", " | ".join(str(v) for v in row.values()))

    with open(out_dir / "eval_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)


if __name__ == "__main__":
    main()