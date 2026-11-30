"""Does the hand-crafted branch help the fusion Transformer? Same protocol as stack.fuse (5x3 CV on OOF logits; test once)."""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "text")); sys.path.insert(0, str(ROOT / "fusion"))
from clinicalbert import metrics
from fusion_transformer import logit, fit_predict

P = json.load(open(ROOT / "results/fusion/branch_preds.json")); Hb = json.load(open(ROOT / "results/experiments/hand_branch.json"))
assert Hb["test_ids"] == P["test_ids"]
P["oof"]["hand"] = Hb["oof"]; P["test"]["hand"] = Hb["test"]
y, yt = np.array(P["y"]), np.array(P["yt"]); res = {}
for name, mods in {"Text + Audio": ["text", "audio"], "Text + Audio + Hand": ["text", "audio", "hand"],
                   "Text + Audio + Clinical": ["text", "audio", "clinical"], "Text + Audio + Hand + Clinical": ["text", "audio", "hand", "clinical"]}.items():
    Z = np.stack([logit(P["oof"][m]) for m in mods], 1); Zt = np.stack([logit(P["test"][m]) for m in mods], 1); cv = []
    for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(Z, y): cv.append(metrics(y[b], fit_predict(Z[a], y[a], Z[b], 1)))
    pt = np.mean([fit_predict(Z, y, Zt, s) for s in (1, 2, 3, 4, 5)], 0); m = metrics(yt, pt); c = {k: float(np.mean([x[k] for x in cv])) for k in cv[0]}
    res[name] = dict(cv=c, test=m); print(f"{name:32s} CV acc {c['acc']:.3f} auc {c['auc']:.3f} | test acc {m['acc']:.3f} auc {m['auc']:.3f}", flush=True)
json.dump(res, open(ROOT / "results/experiments/fusion_hand.json", "w"))
