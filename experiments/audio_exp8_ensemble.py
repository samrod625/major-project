"""EXPERIMENT (not part of the final pipeline) - PPT Exp 8: soft-voting ensemble of the audio models.
    HOW TO RUN (after audio_exp3 "preds" and audio_exp7_handcrafted_branch.py): python experiments/audio_exp8_ensemble.py
PPT Exp 8 - soft-voting ensemble of the audio models (frozen attention L5, fine-tuned 960h top-4, hand-crafted).
Weights are searched on out-of-fold predictions of the 108 train subjects only; test (48) scored once.
"""
import sys, json, itertools
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "text"))
from clinicalbert import metrics

P = json.load(open(ROOT / "results/fusion/branch_preds.json")); Ft = json.load(open(ROOT / "results/experiments/audio_ft960_preds.json")); Hb = json.load(open(ROOT / "results/experiments/hand_branch.json"))
assert Ft["test_ids"] == P["test_ids"] == Hb["test_ids"]
y, yt = np.array(P["y"]), np.array(P["yt"])
O = {"attn_L5": np.array(P["oof"]["audio"]), "ft960": np.array(Ft["oof"]), "hand": np.array(Hb["oof"])}
T = {"attn_L5": np.array(P["test"]["audio"]), "ft960": np.array(Ft["test"]), "hand": np.array(Hb["test"])}
names = list(O); res = {}
def show(tag, po, pt, extra=""):
    a, b = metrics(y, po), metrics(yt, pt); res[tag] = dict(oof=a, test=b)
    print(f"{tag:34s} OOF acc {a['acc']:.3f} auc {a['auc']:.3f} | TEST acc {b['acc']:.3f} auc {b['auc']:.3f} f1 {b['f1']:.3f} {extra}")
for n in names: show(n, O[n], T[n])
for c in ([0, 1], [0, 2], [1, 2], [0, 1, 2]):
    show("equal mean: " + "+".join(names[i] for i in c), np.mean([O[names[i]] for i in c], 0), np.mean([T[names[i]] for i in c], 0))
best, bs = None, -1                                      # grid-searched weights (step 0.1) by OOF AUC - optimistic, 108 subjects
for w in itertools.product(np.arange(0, 1.01, 0.1), repeat=2):
    if sum(w) > 1.0001: continue
    ww = np.array([*w, 1 - sum(w)]); s = metrics(y, sum(ww[i] * O[n] for i, n in enumerate(names)))["auc"]
    if s > bs: best, bs = ww, s
show("grid weights " + str(np.round(best, 1).tolist()), sum(best[i] * O[n] for i, n in enumerate(names)), sum(best[i] * T[n] for i, n in enumerate(names)), "(weights tuned on OOF)")
json.dump(res, open(ROOT / "results/experiments/audio_ensemble.json", "w"))
