"""Audio branch = Phase-1 'Experiment 9' exactly as described in the PPT report:
wav2vec2-base (pure SSL, frozen) -> LAYER 5 -> one 768-d vector per official chunk (all 4,077 chunks)
-> learned ATTENTION POOLING over a patient's chunks -> MLP classifier.
Split: 85 train / 23 validation (early stopping) / 48 held-out test (official), test touched once per model.

    python experiments/audio_exp9_chunk_attention.py cv      # 5-fold x 3-repeat CV over the 108 train subjects (inner 20% validation for early stopping)
    python experiments/audio_exp9_chunk_attention.py paper   # paper protocol: 10 random 85/23 splits of the 108 train subjects, test on the 48
"""
import sys, json, os
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "text"))
from data import load_all, ROOT
from clinicalbert import metrics

CH = ROOT / "features" / "chunks_2020"
LAYER = int(os.environ.get("LAYER", 5)); LAYER_IDX = LAYER - 3      # chunk file holds layers 3..9
SUBSET = float(os.environ.get("SUBSET", 1.0))          # fraction of a patient's chunks seen per training step
HID, DROP, WD, BS, MAXEP, PAT = 256, 0.3, 1e-2, 16, 150, 20
LR = float(os.environ.get("LR", 1e-3))


class AttnMLP(nn.Module):
    def __init__(self, d=768):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(d, 128), nn.Tanh(), nn.Linear(128, 1))          # learned weight per chunk
        self.mlp = nn.Sequential(nn.Linear(d, HID), nn.ReLU(), nn.Dropout(DROP), nn.Linear(HID, 1))

    def forward(self, x, m):                          # x (B,N,768) chunk vectors, m (B,N) valid
        a = self.att(x).squeeze(-1).masked_fill(~m, -1e4).softmax(-1)
        return self.mlp((a[..., None] * x).sum(1)).squeeze(-1)


MINDUR = float(os.environ.get("MINDUR", 0))             # drop chunks shorter than this many seconds (report says 3-10 s chunks)


def load(rows):
    out = []
    for r in rows:
        a = np.load(CH / f"{r['id']}.npy").astype(np.float32)[:, LAYER_IDX]; d = np.load(CH / f"{r['id']}_dur.npy")
        keep = d >= MINDUR
        if keep.sum() < 3: keep = d >= np.sort(d)[-3]
        out.append(a[keep])
    return out


def pad(xs):
    N = max(len(x) for x in xs); x = torch.zeros(len(xs), N, 768); m = torch.zeros(len(xs), N, dtype=torch.bool)
    for k, v in enumerate(xs): x[k, :len(v)] = torch.tensor(v); m[k, :len(v)] = True
    return x.cuda(), m.cuda()


@torch.no_grad()
def probs(net, X):
    net.eval(); out = []
    for i in range(0, len(X), 32): out.append(torch.sigmoid(net(*pad(X[i:i + 32]))).cpu().numpy())
    return np.concatenate(out)


def fit(Xtr, ytr, Xva, yva, seed):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    allx = np.concatenate(Xtr); mu, sd = allx.mean(0), allx.std(0) + 1e-5          # train-only scaler
    nz = lambda X: [(x - mu) / sd for x in X]
    Xtr, Xva = nz(Xtr), nz(Xva); net = AttnMLP().cuda(); opt = torch.optim.Adam(net.parameters(), LR, weight_decay=WD)
    yt = torch.tensor(ytr, dtype=torch.float32).cuda(); best, bad, state = 1e9, 0, None
    for ep in range(MAXEP):
        net.train(); order = rng.permutation(len(Xtr))
        for i in range(0, len(order), BS):
            j = order[i:i + BS]; loss = nn.functional.binary_cross_entropy_with_logits(net(*pad([sub(Xtr[k], rng) for k in j])), yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
        p = np.clip(probs(net, Xva), 1e-6, 1 - 1e-6); vl = float(-np.mean(yva * np.log(p) + (1 - yva) * np.log(1 - p)))
        if vl < best - 1e-4: best, bad, state = vl, 0, {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= PAT: break
    net.load_state_dict(state); return net, (mu, sd)


def sub(x, rng):
    if SUBSET >= 1.0 or len(x) <= 6: return x
    keep = rng.rand(len(x)) < SUBSET
    if keep.sum() < 4: keep[rng.choice(len(x), 4, replace=False)] = True
    return x[keep]


def predict(net, sc, X): return probs(net, [(x - sc[0]) / sc[1] for x in X])


def boot_ci(y, p, n=1000, seed=0):
    r = np.random.RandomState(seed); out = {"acc": [], "f1": [], "auc": []}
    for _ in range(n):
        i = r.randint(0, len(y), len(y))
        if y[i].min() == y[i].max(): continue
        m = metrics(y[i], p[i]); [out[k].append(m[k]) for k in out]
    return {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in out.items()}


if __name__ == "__main__":
    rows = load_all(); tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
    X, y = load(tr), np.array([r["label"] for r in tr]); Xt, yt = load(te), np.array([r["label"] for r in te])
    print("chunks/subject: mean %.1f (train %d chunks total)" % (np.mean([len(x) for x in X]), sum(len(x) for x in X)))
    if sys.argv[1] == "cv":
        res = []
        for k, (a, b) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(X, y)):
            ia, iv = next(StratifiedShuffleSplit(1, test_size=0.2, random_state=k).split(a, y[a]))
            net, sc = fit([X[i] for i in a[ia]], y[a[ia]], [X[i] for i in a[iv]], y[a[iv]], k)
            m = metrics(y[b], predict(net, sc, [X[i] for i in b])); res.append(m)
            print(f"fold {k + 1:2d}: acc {m['acc']:.3f} f1 {m['f1']:.3f} auc {m['auc']:.3f}", flush=True)
        cv = {k: [float(np.mean([r[k] for r in res])), float(np.std([r[k] for r in res]))] for k in res[0]}
        print("CV (5x3) mean+-sd:", {k: f"{v[0]:.3f}+-{v[1]:.3f}" for k, v in cv.items()})
        json.dump(dict(folds=res, summary=cv), open(ROOT / "results" / "experiments" / f"audio_exp9_cv_L{LAYER}_S{SUBSET}_lr{LR}_min{MINDUR}.json", "w"))
    else:
        runs, ps = [], []
        for s, (ia, iv) in enumerate(StratifiedShuffleSplit(10, test_size=23, random_state=7).split(X, y)):
            net, sc = fit([X[i] for i in ia], y[ia], [X[i] for i in iv], y[iv], s)
            p = predict(net, sc, Xt); ps.append(p); m = metrics(yt, p); runs.append(m)
            print(f"split {s + 1:2d} (85/23): test acc {m['acc']:.3f} prec {m['prec']:.3f} rec {m['rec']:.3f} f1 {m['f1']:.3f} auc {m['auc']:.3f}", flush=True)
        ens = np.mean(ps, 0); me = metrics(yt, ens)
        print("mean over 10 splits:", {k: f"{np.mean([r[k] for r in runs]):.3f}+-{np.std([r[k] for r in runs]):.3f}" for k in runs[0]})
        print("10-model ensemble on test:", {k: round(v, 3) for k, v in me.items()}, "95% CI", boot_ci(yt, ens))
        json.dump(dict(runs=runs, ensemble=me, test_prob=ens.tolist(), per_split_prob=[p.tolist() for p in ps]), open(ROOT / "results" / "experiments" / "audio_exp9_results.json", "w"))
