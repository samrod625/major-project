"""Re-implementation (our code, written from reading the friend's repo; none of their code is executed) of their Exp 9 protocol, run on THEIR frozen
split (experiments/friend_split_manifest.json: 85 train / 23 validation / 48 official test) with our per-chunk layer-5 features.
Their recipe: raw chunk vectors (no standardisation), attention Tanh(768-128-1), classifier 768-128-2 with ReLU + dropout 0.3, cross-entropy,
Adam lr 1e-3 weight decay 1e-4, ONE participant per step, 50 epochs, keep the first epoch with the best validation F1 (threshold 0.5), then score test.

    HOW TO RUN (project root, .venv active; needs features/chunks_2020 from experiments/audio_exp9_extract_chunks.py):
      python experiments/audio_exp9_friend_protocol.py        # their split, 11 seeds, 3 variants -> results/experiments/audio_exp9_friend_protocol.json
      python experiments/audio_exp9_friend_protocol.py cv     # 5x3 CV of their recipe on the 108 train subjects
"""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "text"))
from data import load_all
from clinicalbert import metrics
from sklearn.metrics import f1_score

CH = ROOT / "features" / "chunks_2020"; LAYER_IDX = 5 - 3
S = json.load(open(ROOT / "experiments" / "friend_split_manifest.json"))["participant_splits"]
rows = {r["id"]: r for r in load_all()}
feat = {i: np.load(CH / f"{i}.npy").astype(np.float32)[:, LAYER_IDX] for i in S}
split = {k: [i for i, s in S.items() if s == k] for k in ("train", "validation", "test")}


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))
        self.cls = nn.Sequential(nn.Linear(768, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 2))

    def forward(self, x): return self.cls((torch.softmax(self.att(x), 0) * x).sum(0, keepdim=True)).squeeze(0)


def pAD(net, ids, norm):
    net.eval(); out = []
    with torch.no_grad():
        for i in ids: out.append(float(torch.softmax(net(torch.tensor(norm(feat[i])).cuda()), 0)[1]))
    return np.array(out)


def run(seed, standardise=False, shuffle=False, sp=None):
    sp = sp or split
    torch.manual_seed(seed); np.random.seed(seed)
    mu = np.concatenate([feat[i] for i in sp["train"]]).mean(0); sd = np.concatenate([feat[i] for i in sp["train"]]).std(0) + 1e-5
    norm = (lambda a: (a - mu) / sd) if standardise else (lambda a: a)
    net = Net().cuda(); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss()
    yv = np.array([rows[i]["label"] for i in sp["validation"]]); yt = np.array([rows[i]["label"] for i in sp["test"]])
    best, state, best_ep = -1, None, 0; order = list(sp["train"])
    for ep in range(1, 51):
        net.train()
        if shuffle: np.random.shuffle(order)                        # their loop does NOT shuffle (manifest order every epoch); shuffled variant reported separately
        for i in order:
            opt.zero_grad(); lossf(net(torch.tensor(norm(feat[i])).cuda()).unsqueeze(0), torch.tensor([rows[i]["label"]]).cuda()).backward(); opt.step()
        f1 = f1_score(yv, (pAD(net, sp["validation"], norm) >= .5).astype(int), zero_division=0)
        if f1 > best: best, state, best_ep = f1, {k: v.clone() for k, v in net.state_dict().items()}, ep
    net.load_state_dict(state); p = pAD(net, sp["test"], norm); m = metrics(yt, p)
    return dict(seed=seed, standardise=standardise, shuffle=shuffle, best_val_f1=float(best), best_epoch=best_ep, test=m, p_min=float(p.min()), p_max=float(p.max()), p_share_45_55=float(((p > .45) & (p < .55)).mean()))


def cv():
    from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedShuffleSplit
    ids = sorted(split["train"] + split["validation"]); y = np.array([rows[i]["label"] for i in ids]); out = []          # the 108 labelled train subjects only
    for k, (a, b) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(ids, y)):
        ia, iv = next(StratifiedShuffleSplit(1, test_size=23, random_state=k).split(a, y[a]))
        sp = dict(train=[ids[i] for i in a[ia]], validation=[ids[i] for i in a[iv]], test=[ids[i] for i in b])
        r = run(k, False, False, sp); out.append(r); print(f"fold {k + 1:2d}: val F1 {r['best_val_f1']:.3f} @ep{r['best_epoch']:2d} | held-out acc {r['test']['acc']:.3f} auc {r['test']['auc']:.3f}", flush=True)
    a = np.array([r["test"]["acc"] for r in out]); u = np.array([r["test"]["auc"] for r in out])
    print(f"CV (5x3) of their recipe: acc {a.mean():.3f} +- {a.std():.3f} | AUC {u.mean():.3f} +- {u.std():.3f}")
    json.dump(out, open(ROOT / "results/experiments/audio_exp9_friend_protocol_cv.json", "w"))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cv": cv(); sys.exit()
    print("subjects train/val/test:", {k: len(v) for k, v in split.items()}, "| chunks/subject mean", round(np.mean([len(feat[i]) for i in S]), 1))
    out = []
    for std, shuf in ((False, False), (False, True), (True, True)):
        for seed in [42] + list(range(0, 10)):
            r = run(seed, std, shuf); out.append(r)
            print(f"standardise={std!s:5s} shuffle={shuf!s:5s} seed {seed:2d}: val F1 {r['best_val_f1']:.3f} @ep{r['best_epoch']:2d} | TEST acc {r['test']['acc']:.3f} auc {r['test']['auc']:.3f} rec {r['test']['rec']:.2f} spec {r['test']['spec']:.2f} | p in [{r['p_min']:.2f},{r['p_max']:.2f}]", flush=True)
        a = [r["test"]["acc"] for r in out if r["standardise"] == std and r["shuffle"] == shuf]; u = [r["test"]["auc"] for r in out if r["standardise"] == std and r["shuffle"] == shuf]
        print(f"== standardise={std} shuffle={shuf}: test acc mean {np.mean(a):.3f} +- {np.std(a):.3f} (min {min(a):.3f}, max {max(a):.3f}) | AUC mean {np.mean(u):.3f}", flush=True)
    json.dump(out, open(ROOT / "results/experiments/audio_exp9_friend_protocol.json", "w"))
