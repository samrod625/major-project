"""Cross-dataset check WITH the clinical branch: 2020-trained text, audio, clinical (age, gender, MMSE) and fusion Transformer applied to
ADReSSo 2021 (age / gender / MMSE from datasets/ADReSSo21/dx-mmse.csv). No re-training on 2021; scored on the 105 non-overlapping subjects.

    HOW TO RUN (project root, .venv active; run evaluate_all.py first):
      python cross_dataset_2021/evaluate_with_mmse.py     # -> results/cross_2021/with_mmse.json
"""
import sys, json, csv
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "text")); sys.path.insert(0, str(ROOT / "fusion"))
from data import load_all
from clinicalbert import metrics
import fusion_transformer as stack
from fusion_transformer import logit, fit_predict

C = json.load(open(ROOT / "results/cross_2021/final.json")); ids = C["ids"]; y = np.array(C["y"]); clean = np.array(C["clean"])
pt, pa = np.array(C["text"]), np.array(C["audio"])
dx = {r["adressfname"]: r for r in csv.DictReader(open(ROOT / "datasets/ADReSSo21/dx-mmse.csv", encoding="utf-8"))}
rows21 = [dict(age=dx[i]["age"], gender=dx[i]["gender"], mmse=dx[i]["mmse"]) for i in ids]
assert all((dx[i]["dx"] != "Control") == bool(l) for i, l in zip(ids, y))
tr = [r for r in load_all() if r["split"] == "train"]; ytr = np.array([r["label"] for r in tr])
Xtr, Mtr = stack.CLI.features(tr); X21, M21 = stack.CLI.features(rows21)
pc = stack.CLI.predict_ens(Xtr, Mtr, ytr, X21, M21, [0, 1, 2])
P = json.load(open(ROOT / "results/fusion/branch_preds.json")); y20 = np.array(P["y"])
Z20 = np.stack([logit(P["oof"]["text"]), logit(P["oof"]["audio"]), logit(P["oof"]["clinical"])], 1); Z21 = np.stack([logit(pt), logit(pa), logit(pc)], 1)
pf = np.mean([fit_predict(Z20, y20, Z21, s) for s in (1, 2, 3, 4, 5)], 0); pl = (pt + pa + pc) / 3
rng = np.random.default_rng(0)


def ci(yy, pp):
    a = []
    for _ in range(1000):
        k = rng.integers(0, len(yy), len(yy))
        if len(set(yy[k])) > 1: a.append(metrics(yy[k], pp[k])["acc"])
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


res = {}
for name, p in (("Clinical (age, gender, MMSE)", pc), ("Late fusion text + audio + MMSE", pl), ("Fusion Transformer text + audio + MMSE", pf)):
    m = metrics(y[clean], p[clean]); m["acc_ci95"] = ci(y[clean], p[clean]); q = (p[clean] >= .5).astype(int); yy = y[clean]
    m["confusion_TN_FP_FN_TP"] = [int(((yy == 0) & (q == 0)).sum()), int(((yy == 0) & (q == 1)).sum()), int(((yy == 1) & (q == 0)).sum()), int(((yy == 1) & (q == 1)).sum())]
    res[name] = m; print(f"{name:40s} n={clean.sum()} acc {m['acc']:.3f} [{m['acc_ci95'][0]:.2f}-{m['acc_ci95'][1]:.2f}] prec {m['prec']:.3f} rec {m['rec']:.3f} spec {m['spec']:.3f} f1 {m['f1']:.3f} auc {m['auc']:.3f} cm {m['confusion_TN_FP_FN_TP']}")
json.dump(dict(metrics=res, clinical=pc.tolist(), late=pl.tolist(), fusion=pf.tolist(), ids=ids), open(ROOT / "results/cross_2021/with_mmse.json", "w"))
