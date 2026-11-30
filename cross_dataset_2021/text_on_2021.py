"""Text cross-dataset: ClinicalBERT (trained on 2020 manual) on Whisper text of 2021 (166 labelled subjects).

    HOW TO RUN:  python cross_dataset_2021/text_on_2021.py     # -> results/cross_2021/text_on_whisper.json (run before evaluate_all.py)
"""
import sys, json, re
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "text"))
from data import ROOT
from clinicalbert import predict, metrics
a = json.load(open(ROOT/"results/asr/whisper_2021.json"))
ids = sorted(a); y = np.array([1 if (ROOT/"datasets/ADReSSo21/ADReSSo21/diagnosis/train/audio/ad"/f"{i}.wav").exists() else 0 for i in ids])
print("n", len(ids), "AD", y.sum(), "words mean", np.mean([len(a[i].split()) for i in ids]))
p = predict([a[i] for i in ids]); m = metrics(y, p); print("2021 @0.5:", {k: round(v,3) for k,v in m.items()})
thr = np.median(p); print("2021 @median thr:", {k: round(v,3) for k,v in metrics(y,p,thr).items()}, "thr", round(float(thr),3))
json.dump(dict(ids=ids, y=y.tolist(), p=p.tolist(), metrics=m), open(ROOT/"results/cross_2021/text_on_whisper.json","w"))
