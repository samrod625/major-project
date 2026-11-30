"""Paired bootstrap on the 105 clean ADReSSo 2021 subjects: is the fusion Transformer better than each branch / late fusion?
Also the 2021 confusion matrix, and a diagnostic of how much threshold calibration explains.

    HOW TO RUN (project root, .venv active; run evaluate_all.py first):
      python cross_dataset_2021/significance.py     # -> results/cross_2021/significance.json
"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "text"))
from clinicalbert import metrics

C = json.load(open(ROOT / "results/cross_2021/final.json")); m = np.array(C["clean"])
y = np.array(C["y"])[m]; P = {k: np.array(C[k])[m] for k in ("text", "audio", "late", "fusion")}
rng = np.random.default_rng(0); N = 2000; res = {"n": int(m.sum())}
q = (P["fusion"] >= .5).astype(int); res["fusion_confusion_TN_FP_FN_TP"] = [int(((y == 0) & (q == 0)).sum()), int(((y == 0) & (q == 1)).sum()), int(((y == 1) & (q == 0)).sum()), int(((y == 1) & (q == 1)).sum())]
idx = [rng.integers(0, len(y), len(y)) for _ in range(N)]; idx = [i for i in idx if len(set(y[i])) > 1]
for other in ("text", "audio", "late"):
    da = [metrics(y[i], P["fusion"][i])["acc"] - metrics(y[i], P[other][i])["acc"] for i in idx]; du = [metrics(y[i], P["fusion"][i])["auc"] - metrics(y[i], P[other][i])["auc"] for i in idx]
    res[f"fusion_minus_{other}"] = dict(acc_diff=float(metrics(y, P["fusion"])["acc"] - metrics(y, P[other])["acc"]), acc_ci95=[float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
                                         auc_diff=float(metrics(y, P["fusion"])["auc"] - metrics(y, P[other])["auc"]), auc_ci95=[float(np.percentile(du, 2.5)), float(np.percentile(du, 97.5))])
best = {}
for k, p in P.items():
    ths = np.unique(p); best[k] = max(float(((p >= t) == y).mean()) for t in ths)
res["best_possible_accuracy_over_thresholds_(diagnostic_only)"] = best
for k, v in res.items(): print(k, v)
json.dump(res, open(ROOT / "results/cross_2021/significance.json", "w"))
