"""Check whether ADReSSo 2021 subjects also appear in ADReSS 2020 (same Whisper pipeline on both).

    HOW TO RUN:  python cross_dataset_2021/overlap_check.py     # -> results/cross_2021/overlap_2020_2021.json (61 shared subjects)
"""
import re, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
a = json.load(open(ROOT/"results/asr/whisper_2020.json")); b = json.load(open(ROOT/"results/asr/whisper_2021.json"))
def grams(t, n=4):
    w = re.sub(r"[^a-z' ]", " ", t.lower()).split()
    return {" ".join(w[i:i+n]) for i in range(len(w)-n+1)}
A = {k: grams(v) for k, v in a.items()}; B = {k: grams(v) for k, v in b.items() if v.strip()}
def sim(x, y): return len(x & y) / max(1, min(len(x), len(y)))      # overlap coefficient
M = np.array([[sim(A[i], B[j]) for j in B] for i in A]); ia, jb = list(A), list(B)
best = M.max(0)
print("2021 subjects vs best 2020 match (4-gram overlap coeff): max %.2f, 99th pct %.2f, median %.2f" % (best.max(), np.percentile(best, 99), np.median(best)))
# null: within-2020 pairs (different people)
W = np.array([[sim(A[i], A[j]) for j in A] for i in A]); np.fill_diagonal(W, 0)
print("within-2020 different-subject best match: max %.2f, median %.2f" % (W.max(), np.median(W.max(1))))
for j in np.argsort(-best)[:8]:
    print(jb[j], "<->", ia[M[:, j].argmax()], "%.2f" % best[j])
print("2021 subjects with match > 0.30:", int((best > 0.30).sum()), " > 0.20:", int((best > 0.20).sum()))

# ---- impact on the cross-dataset result
sys.path.insert(0, str(Path(__file__).parent))
from data import load_all
from clinicalbert import metrics
meta = {r["id"]: r for r in load_all()}
c = json.load(open(ROOT/"results/cross_2021/text_on_whisper.json")); ids = c["ids"]; y = np.array(c["y"]); p = np.array(c["p"])
pos = {j: n for n, j in enumerate(jb)}
match = {}
for j in jb:
    if best[pos[j]] > 0.30: match[j] = ia[M[:, pos[j]].argmax()]
print("\nmatched 2021 subjects:", len(match), " 2020 split:", {s: sum(meta[m]["split"] == s for m in match.values()) for s in ("train", "test")})
agree = [meta[m]["label"] == y[ids.index(j)] for j, m in match.items()]
print("label agreement for matched pairs: %d / %d" % (sum(agree), len(agree)))
print("distinct 2020 subjects matched:", len(set(match.values())))
inm = np.array([i in match and meta[match[i]]["split"] == "train" for i in ids])
seen = np.array([i in match for i in ids])
for name, mask in (("ALL 166", np.ones(len(ids), bool)), ("matched to 2020 TRAIN (leaked)", inm),
                   ("matched to 2020 TEST", seen & ~inm), ("NOT in 2020 (clean)", ~seen)):
    if mask.sum() > 4 and 0 < y[mask].sum() < mask.sum():
        m = metrics(y[mask], p[mask]); print(f"{name:34s} n={mask.sum():3d} AD={y[mask].sum():2d} acc {m['acc']:.3f} auc {m['auc']:.3f} f1 {m['f1']:.3f}")
json.dump(dict(match=match, best={j: float(best[pos[j]]) for j in jb}), open(ROOT/"results/cross_2021/overlap_2020_2021.json", "w"))
