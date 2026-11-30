"""Compare Whisper vs manual transcripts (2020): WER + effect on the saved ClinicalBERT.

    HOW TO RUN:  python text/compare_asr.py     # prints WER and ClinicalBERT accuracy on manual vs Whisper text -> results/asr/compare_2020.json
"""
import re, sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
from data import load_all, ROOT
from clinicalbert import predict, metrics

FILL = {"uh", "um", "mm", "hm", "er", "ah", "oh", "hmm", "mhm"}


def norm(t, drop_fill):
    t = re.sub(r"[^a-z' ]", " ", t.lower().replace("-", " "))
    w = t.split()
    return [x for x in w if x not in FILL] if drop_fill else w


def wer(ref, hyp):
    d = np.arange(len(hyp) + 1)
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r != h)); prev, d[j] = d[j], cur
    return d[-1] / max(1, len(ref))


rows = load_all(); asr = json.load(open(ROOT / "results" / "asr" / "whisper_2020.json"))
w = np.array([wer(norm(r["text"], True), norm(asr[r["id"]], True)) for r in rows])
print(f"WER (fillers removed): mean {w.mean():.3f} median {np.median(w):.3f} max {w.max():.3f}")
print("by label  CN %.3f  AD %.3f" % (w[[r["label"] == 0 for r in rows]].mean(), w[[r["label"] == 1 for r in rows]].mean()))
te = [r for r in rows if r["split"] == "test"]; y = np.array([r["label"] for r in te])
pm = predict([r["text"] for r in te]); pa = predict([asr[r["id"]] for r in te])
mm, ma = metrics(y, pm), metrics(y, pa)
print("manual :", {k: round(v, 3) for k, v in mm.items()})
print("whisper:", {k: round(v, 3) for k, v in ma.items()})
print("prediction agreement:", np.mean((pm >= .5) == (pa >= .5)), " prob corr:", np.corrcoef(pm, pa)[0, 1])
json.dump(dict(wer=w.tolist(), manual=mm, whisper=ma, pm=pm.tolist(), pa=pa.tolist()),
          open(ROOT / "results" / "asr" / "compare_2020.json", "w"))
