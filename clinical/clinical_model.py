"""Clinical branch: per-feature-token Transformer over (age, gender, MMSE) with missing-feature masking.

    HOW TO RUN (project root, .venv active; takes about a minute):
      python clinical/clinical_model.py    # CLINICAL-MODEL ACCURACY: CV (5x3) on 2020 train + final 5-seed fit, test on 2020 test
Two variants: 'demo' = age+gender only, 'full' = age+gender+MMSE.
Gender coded female=1 / male=0 (test file uses 1/0 with 1=female, train uses words).
"""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "text"))
from data import load_all, ROOT
from clinicalbert import metrics

D = 64
VARIANTS = {"demo": [0, 1], "full": [0, 1, 2]}


def features(rows):
    """-> X (n,3) [age, gender, mmse] and M (n,3) observed mask (1 = present)."""
    X = np.zeros((len(rows), 3), np.float32); M = np.zeros_like(X)
    for i, r in enumerate(rows):
        try: X[i, 0], M[i, 0] = float(r["age"]), 1
        except ValueError: pass
        g = r["gender"].strip().lower()
        if g in ("female", "1"): X[i, 1], M[i, 1] = 1, 1
        elif g in ("male", "0"): X[i, 1], M[i, 1] = 0, 1
        try: X[i, 2], M[i, 2] = float(r["mmse"]), 1
        except ValueError: pass
    return X, M


class Net(nn.Module):
    def __init__(self, nfeat=3):
        super().__init__()
        self.w, self.b = nn.Parameter(torch.randn(nfeat, D) * .1), nn.Parameter(torch.zeros(nfeat, D))
        self.typ = nn.Parameter(torch.randn(nfeat, D) * .1); self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 128, 0.1, batch_first=True, norm_first=True), 1)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

    def tokens(self, x):                       # (n,f) -> (n,f,D)
        return x[..., None] * self.w + self.b + self.typ

    def forward(self, x, m):
        t = torch.cat([self.cls.expand(len(x), -1, -1), self.tokens(x)], 1)
        pad = torch.cat([torch.zeros(len(x), 1, dtype=torch.bool), m == 0], 1)
        return self.head(self.enc(t, src_key_padding_mask=pad)[:, 0]).squeeze(-1)


def prep(X, M, cols, stats):
    mu, sd = stats; Z = (X - mu) / sd
    return torch.tensor(Z[:, cols] * M[:, cols]), torch.tensor(M[:, cols])


def fit_predict(Xtr, Mtr, ytr, Xte, Mte, cols, seed, epochs=300):
    torch.manual_seed(seed)
    obs = Mtr > 0; mu = np.array([Xtr[obs[:, j], j].mean() for j in range(3)], np.float32)
    sd = np.array([Xtr[obs[:, j], j].std() + 1e-6 for j in range(3)], np.float32)
    xa, ma = prep(Xtr, Mtr, cols, (mu, sd)); xb, mb = prep(Xte, Mte, cols, (mu, sd))
    y = torch.tensor(ytr, dtype=torch.float32)
    net = Net(len(cols)); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    for _ in range(epochs):
        net.train()
        keep = (torch.rand_like(ma.float()) > 0.2).float() * ma.float()          # feature dropout
        keep[keep.sum(1) == 0] = ma.float()[keep.sum(1) == 0]
        loss = nn.functional.binary_cross_entropy_with_logits(net(xa * keep, keep), y)
        opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(xb, mb)).numpy()


def predict_ens(Xtr, Mtr, ytr, Xte, Mte, cols, seeds=(1, 2, 3, 4, 5)):
    return np.mean([fit_predict(Xtr, Mtr, ytr, Xte, Mte, cols, s) for s in seeds], 0)


if __name__ == "__main__":
    rows = load_all(); tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
    Xtr, Mtr = features(tr); Xte, Mte = features(te)
    ytr = np.array([r["label"] for r in tr]); yte = np.array([r["label"] for r in te]); out = {}
    for name, cols in VARIANTS.items():
        cv = []
        for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(Xtr, ytr):
            cv.append(metrics(ytr[b], fit_predict(Xtr[a], Mtr[a], ytr[a], Xtr[b], Mtr[b], cols, 1)))
        p = predict_ens(Xtr, Mtr, ytr, Xte, Mte, cols); m = metrics(yte, p)
        cvm = {k: float(np.mean([c[k] for c in cv])) for k in cv[0]}
        print(f"{name:5s} CV acc {cvm['acc']:.3f} auc {cvm['auc']:.3f} | test", {k: round(v, 3) for k, v in m.items()})
        out[name] = dict(cv=cvm, test=m, test_prob=p.tolist())
    json.dump(out, open(ROOT / "results" / "clinical" / "final.json", "w"))
