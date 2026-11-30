"""Cross-dataset evaluation: models trained on ADReSS 2020 only, applied to ADReSSo 2021 (speech and text only; the MMSE variant is in evaluate_with_mmse.py).

    HOW TO RUN (project root, .venv active):
      python cross_dataset_2021/evaluate_all.py     # CROSS-DATASET ACCURACY on ADReSSo 2021: text, audio, late fusion, fusion Transformer
Text   : ClinicalBERT (2020 manual transcripts) on Whisper text of 2021   (results/cross_2021/text_on_whisper.json)
Audio  : final wav2vec2-L5 attention model on 2021 participant audio     (features/audio_2021)
Fusion : Transformer fitted on 2020 out-of-fold text+audio logits, applied to 2021; late fusion = mean prob
Scored on the 105 clean subjects (61 of 166 are the same recordings as 2020 subjects) and, for reference, all 166.
"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "text")); sys.path.insert(0, str(ROOT / "fusion"))
from clinicalbert import metrics
import fusion_transformer as stack
from fusion_transformer import logit, fit_predict, AUD

T = json.load(open(ROOT / "results/cross_2021/text_on_whisper.json")); ids = T["ids"]; y = np.array(T["y"]); pt = np.array(T["p"])
F = [np.load(ROOT / "features/audio_2021" / f"{i}.npy") for i in ids]
pa = AUD.predict(F)
P = json.load(open(ROOT / "results/fusion/branch_preds.json")); y20 = np.array(P["y"])
Z20 = np.stack([logit(P["oof"]["text"]), logit(P["oof"]["audio"])], 1); Z21 = np.stack([logit(pt), logit(pa)], 1)
pf = np.mean([fit_predict(Z20, y20, Z21, s) for s in (1, 2, 3, 4, 5)], 0)
pl = (pt + pa) / 2
overlap = set(json.load(open(ROOT / "results/cross_2021/overlap_2020_2021.json"))["match"])
clean = np.array([i not in overlap for i in ids])
rng = np.random.default_rng(0)

def ci(yy, pp):
    a = []
    for _ in range(1000):
        k = rng.integers(0, len(yy), len(yy))
        if len(set(yy[k])) > 1: a.append(metrics(yy[k], pp[k])["acc"])
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

res = {}
for subset, mask in (("clean_105", clean), ("all_166", np.ones(len(ids), bool))):
    for name, p in (("Text (ClinicalBERT, Whisper text)", pt), ("Audio (wav2vec2 attention)", pa),
                    ("Late fusion (mean prob)", pl), ("Fusion Transformer", pf)):
        m = metrics(y[mask], p[mask]); m["acc_ci95"] = ci(y[mask], p[mask]); res[f"{subset} | {name}"] = m
        print(f"{subset:9s} {name:36s} n={mask.sum()} acc {m['acc']:.3f} [{m['acc_ci95'][0]:.2f}-{m['acc_ci95'][1]:.2f}] prec {m['prec']:.3f} rec {m['rec']:.3f} spec {m['spec']:.3f} f1 {m['f1']:.3f} auc {m['auc']:.3f}")
json.dump(dict(ids=ids, y=y.tolist(), clean=clean.tolist(), text=pt.tolist(), audio=pa.tolist(), late=pl.tolist(), fusion=pf.tolist(), metrics=res),
          open(ROOT / "results/cross_2021/final.json", "w"))
