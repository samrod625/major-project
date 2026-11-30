"""TF-IDF + SVM vs fine-tuned ClinicalBERT as the TEXT branch: alone, inside the fusion Transformer, and on ADReSSo 2021 (Whisper text).
Same protocol for both: out-of-fold predictions with StratifiedKFold(5, seed 42) on the 108 train subjects, fusion 5x3 CV, test (48) scored once.

    HOW TO RUN (project root, .venv active, about 5 minutes):
      python experiments/text_tfidf_vs_clinicalbert.py     # -> results/experiments/tfidf_vs_clinicalbert.json
"""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "text")); sys.path.insert(0, str(ROOT / "fusion"))
from data import load_all
from clinicalbert import metrics
from fusion_transformer import logit, fit_predict

rows = load_all(); tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
Xtr = [r["text"] for r in tr]; Xte = [r["text"] for r in te]; y = np.array([r["label"] for r in tr]); yt = np.array([r["label"] for r in te])
mk = lambda: make_pipeline(TfidfVectorizer(ngram_range=(1, 2), max_features=5000, stop_words="english"), SVC(kernel="linear", probability=True, random_state=0))

oof = np.zeros(len(y))
for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(Xtr, y):
    oof[b] = mk().fit([Xtr[i] for i in a], y[a]).predict_proba([Xtr[i] for i in b])[:, 1]
full = mk().fit(Xtr, y); pt = full.predict_proba(Xte)[:, 1]

P = json.load(open(ROOT / "results/fusion/branch_preds.json")); assert P["test_ids"] == [r["id"] for r in te]
C = json.load(open(ROOT / "results/cross_2021/final.json")); T21 = json.load(open(ROOT / "results/cross_2021/text_on_whisper.json"))
ids21 = T21["ids"]; y21 = np.array(T21["y"]); clean = np.array(C["clean"]); wh = json.load(open(ROOT / "results/asr/whisper_2021.json"))
p21_tf = full.predict_proba([wh[i] for i in ids21])[:, 1]; p21_cb = np.array(T21["p"]); p21_au = np.array(C["audio"])
OOF = {"ClinicalBERT": np.array(P["oof"]["text"]), "TF-IDF + SVM": oof}; TEST = {"ClinicalBERT": np.array(P["test"]["text"]), "TF-IDF + SVM": pt}
W21 = {"ClinicalBERT": p21_cb, "TF-IDF + SVM": p21_tf}
res = {"branch": {}, "fusion": {}}

for n in OOF:
    res["branch"][n] = dict(oof=metrics(y, OOF[n]), test=metrics(yt, TEST[n]), whisper2021_clean105=metrics(y21[clean], W21[n][clean]), whisper2021_all166=metrics(y21, W21[n]))
    b = res["branch"][n]; print(f"{n:14s} alone | OOF acc {b['oof']['acc']:.3f} auc {b['oof']['auc']:.3f} | test acc {b['test']['acc']:.3f} auc {b['test']['auc']:.3f} | 2021 clean acc {b['whisper2021_clean105']['acc']:.3f} auc {b['whisper2021_clean105']['auc']:.3f}", flush=True)

variants = {"ClinicalBERT": ["ClinicalBERT"], "TF-IDF + SVM": ["TF-IDF + SVM"], "Both": ["ClinicalBERT", "TF-IDF + SVM"]}
for extra_name, extra in (("Text + Audio", []), ("Text + Audio + MMSE", ["clinical"])):
    for vn, tx in variants.items():
        Z = np.stack([logit(OOF[t]) for t in tx] + [logit(P["oof"]["audio"])] + [logit(P["oof"][e]) for e in extra], 1)
        Zt = np.stack([logit(TEST[t]) for t in tx] + [logit(P["test"]["audio"])] + [logit(P["test"][e]) for e in extra], 1)
        cv = [metrics(y[b], fit_predict(Z[a], y[a], Z[b], 1)) for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(Z, y)]
        cvm = {k: float(np.mean([c[k] for c in cv])) for k in cv[0]}; cvs = float(np.std([c["acc"] for c in cv]))
        ptf = np.mean([fit_predict(Z, y, Zt, s) for s in (1, 2, 3, 4, 5)], 0); tm = metrics(yt, ptf); r = dict(cv=cvm, cv_acc_std=cvs, test=tm)
        if not extra:
            Z21 = np.stack([logit(W21[t]) for t in tx] + [logit(p21_au)], 1)
            p21 = np.mean([fit_predict(Z, y, Z21, s) for s in (1, 2, 3, 4, 5)], 0); r["whisper2021_clean105"] = metrics(y21[clean], p21[clean]); r["whisper2021_all166"] = metrics(y21, p21)
        res["fusion"][f"{extra_name} | {vn}"] = r
        s21 = f" | 2021 clean acc {r['whisper2021_clean105']['acc']:.3f} auc {r['whisper2021_clean105']['auc']:.3f}" if not extra else ""
        print(f"{extra_name:20s} {vn:13s} | CV acc {cvm['acc']:.3f}+-{cvs:.3f} auc {cvm['auc']:.3f} | test acc {tm['acc']:.3f} auc {tm['auc']:.3f}{s21}", flush=True)
json.dump(res, open(ROOT / "results/experiments/tfidf_vs_clinicalbert.json", "w"))
