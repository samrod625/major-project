"""FINAL audio model: wav2vec2-base (pure SSL, frozen) layer-5 frame features of the participant's WHOLE recording
-> learned attention pooling -> classifier.  ADReSS 2020 only.

    HOW TO RUN (project root, .venv active):
      python audio/audio_model.py eval     # AUDIO-MODEL ACCURACY: loads the 5 saved checkpoints, scores the 48 test subjects (fast)
      python audio/audio_model.py          # (optional, slow) 5x3 CV on the 108 train subjects + re-train 5 seeds, test once, overwrite checkpoints
    from audio_model import predict        # predict(list_of_(T,768)_frame_arrays) -> AD probability (mean of the 5 seeds)
Features come from audio/extract.py (10 Hz frames, layer 5). Hyper-parameters fixed (never tuned on test):
40 epochs, AdamW lr 1e-3 wd 1e-2, batch 16, hidden 128, dropout 0.3, random <=150 s crops while training, train-only standardisation.
"""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import RepeatedStratifiedKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "text"))
from data import load_all, ROOT
from clinicalbert import metrics

FEAT = ROOT / "features" / "audio_2020"
MODEL_DIR = ROOT / "models" / "audio_attention"
SEEDS = [1, 2, 3, 4, 5]
EPOCHS, LR, BS, H = 40, 1e-3, 16, 128


class AttnPool(nn.Module):
    def __init__(self, d=768, h=H, p=0.3):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(d), nn.Dropout(p), nn.Linear(d, h), nn.GELU())
        self.att = nn.Linear(h, 1); self.out = nn.Sequential(nn.Dropout(p), nn.Linear(h, 1))

    def embed(self, x, m):                       # (B,T,768),(B,T) -> (B,h)
        z = self.proj(x); a = self.att(z).squeeze(-1).masked_fill(~m, -1e4).softmax(-1)
        return (a[..., None] * z).sum(1)

    def forward(self, x, m): return self.out(self.embed(x, m)).squeeze(-1)


def load(ids): return [torch.tensor(np.load(FEAT / f"{i}.npy").astype(np.float32)) for i in ids]


def batch(fs, idx, crop=None, rng=None):
    xs = []
    for i in idx:
        f = fs[i]
        if crop and len(f) > crop: s = rng.randint(0, len(f) - crop + 1); f = f[s:s + crop]
        xs.append(f)
    T = max(len(f) for f in xs); x = torch.zeros(len(xs), T, 768); m = torch.zeros(len(xs), T, dtype=torch.bool)
    for k, f in enumerate(xs): x[k, :len(f)] = f; m[k, :len(f)] = True
    return x.cuda(), m.cuda()


def fit(fs, y, seed):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    net = AttnPool().cuda(); opt = torch.optim.AdamW(net.parameters(), LR, weight_decay=1e-2); yt = torch.tensor(y, dtype=torch.float32).cuda()
    for _ in range(EPOCHS):
        net.train(); order = rng.permutation(len(fs))
        for i in range(0, len(order), BS):
            j = order[i:i + BS]; loss = nn.functional.binary_cross_entropy_with_logits(net(*batch(fs, j, 1500, rng)), yt[j])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def probs(net, fs):
    return np.concatenate([torch.sigmoid(net(*batch(fs, range(i, min(i + 16, len(fs)))))).cpu().numpy() for i in range(0, len(fs), 16)])


def scaler(fs): a = torch.cat(fs); return a.mean(0), a.std(0) + 1e-5


def predict(frames):
    """frames: list of (T,768) arrays (raw layer-5 features). Mean AD probability over the saved seeds."""
    z = np.load(MODEL_DIR / "scaler.npz"); mu, sd = torch.tensor(z["mu"]), torch.tensor(z["sd"])
    fs = [(torch.as_tensor(np.asarray(f, np.float32)) - mu) / sd for f in frames]; ps = []
    for s in SEEDS:
        net = AttnPool().cuda(); net.load_state_dict(torch.load(MODEL_DIR / f"seed{s}.pt")); ps.append(probs(net.eval(), fs))
    return np.mean(ps, 0)


if __name__ == "__main__" and sys.argv[1:] == ["eval"]:
    te = [r for r in load_all() if r["split"] == "test"]; yte = np.array([r["label"] for r in te])
    for k, v in metrics(yte, predict(load([r["id"] for r in te]))).items(): print(f"{k:5s} {v:.3f}")
elif __name__ == "__main__":
    rows = load_all(); tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
    Ftr, Fte = load([r["id"] for r in tr]), load([r["id"] for r in te])
    ytr = np.array([r["label"] for r in tr]); yte = np.array([r["label"] for r in te]); cv = []
    for k, (a, b) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(Ftr, ytr)):
        mu, sd = scaler([Ftr[i] for i in a]); net = fit([(Ftr[i] - mu) / sd for i in a], ytr[a], 1)      # scaler fitted on the training fold only
        m = metrics(ytr[b], probs(net, [(Ftr[i] - mu) / sd for i in b])); cv.append(m)
        print(f"fold {k + 1:2d}: acc {m['acc']:.3f} f1 {m['f1']:.3f} auc {m['auc']:.3f}", flush=True)
    cvm = {k: [float(np.mean([c[k] for c in cv])), float(np.std([c[k] for c in cv]))] for k in cv[0]}
    print("CV (5x3):", {k: f"{v[0]:.3f}+-{v[1]:.3f}" for k, v in cvm.items()})
    mu, sd = scaler(Ftr); MODEL_DIR.mkdir(parents=True, exist_ok=True); np.savez(MODEL_DIR / "scaler.npz", mu=mu.numpy(), sd=sd.numpy())
    Z = [(f - mu) / sd for f in Ftr], [(f - mu) / sd for f in Fte]; ps = []
    for s in SEEDS:
        net = fit(Z[0], ytr, s); torch.save(net.state_dict(), MODEL_DIR / f"seed{s}.pt"); ps.append(probs(net, Z[1]))
        mm = metrics(yte, ps[-1]); print(f"seed {s}: test acc {mm['acc']:.3f} auc {mm['auc']:.3f}", flush=True)
    ens = np.mean(ps, 0); m = metrics(yte, ens); print("FINAL audio (5-seed ensemble) test:", {k: round(v, 3) for k, v in m.items()})
    json.dump(dict(cv=cvm, cv_folds=cv, test=m, test_ids=[r["id"] for r in te], test_prob=ens.tolist(), per_seed=[p.tolist() for p in ps]),
              open(ROOT / "results" / "audio" / "final.json", "w"))
