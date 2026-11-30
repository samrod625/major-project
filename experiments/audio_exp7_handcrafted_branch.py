"""Hand-crafted (pause/prosody/MFCC) branch: pick the classifier by 5x3 CV on the 108 train subjects, then OOF + test predictions.
    python experiments/audio_exp7_handcrafted_branch.py
"""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, cross_val_predict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "text"))
from data import load_all
from clinicalbert import metrics

rows = load_all(); H = np.load(ROOT / "features/handcrafted_2020.npy"); hid = json.load(open(ROOT / "features/handcrafted_ids.json"))["ids"]
ix = {s: i for i, s in enumerate(hid)}
tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
Xtr = H[[ix[r["id"]] for r in tr]]; Xte = H[[ix[r["id"]] for r in te]]; y = np.array([r["label"] for r in tr]); yt = np.array([r["label"] for r in te])
Xtr = np.nan_to_num(Xtr); Xte = np.nan_to_num(Xte)
models = {
    "LogReg C=0.05": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000)),
    "LogReg C=0.3": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=2000)),
    "SVM rbf C=1": lambda: make_pipeline(StandardScaler(), SVC(C=1, probability=True, random_state=0)),
    "SVM rbf C=3": lambda: make_pipeline(StandardScaler(), SVC(C=3, probability=True, random_state=0)),
}
cvs = {}
for n, mk in models.items():
    a = []
    for tri, vai in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(Xtr, y):
        m = mk().fit(Xtr[tri], y[tri]); a.append(metrics(y[vai], m.predict_proba(Xtr[vai])[:, 1]))
    cvs[n] = {k: float(np.mean([x[k] for x in a])) for k in a[0]}; print(f"{n:16s} CV acc {cvs[n]['acc']:.3f} auc {cvs[n]['auc']:.3f}", flush=True)
best = max(cvs, key=lambda k: cvs[k]["auc"]); print("chosen by CV AUC:", best)
oof = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xtr, y): oof[b] = models[best]().fit(Xtr[a], y[a]).predict_proba(Xtr[b])[:, 1]
pt = models[best]().fit(Xtr, y).predict_proba(Xte)[:, 1]
print("OOF", {k: round(v, 3) for k, v in metrics(y, oof).items()}); print("TEST", {k: round(v, 3) for k, v in metrics(yt, pt).items()})
json.dump(dict(cv=cvs, chosen=best, oof=oof.tolist(), test=pt.tolist(), test_ids=[r["id"] for r in te]), open(ROOT / "results/experiments/hand_branch.json", "w"))
