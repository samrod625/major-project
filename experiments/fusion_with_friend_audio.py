"""Fusion Transformer with the FRIEND'S audio recipe (Exp 9: per-chunk layer-5 vectors, raw features, attention MLP, Adam 1e-3 / wd 1e-4, 50 epochs,
first epoch with best validation F1) in place of our audio branch. Our re-implementation, our features; none of their code is executed.
Out-of-fold predictions use the same folds as the other branches (StratifiedKFold 5, seed 42); each training set gets an inner 21% validation split.
5 seeds (42, 0, 1, 2, 3) are reported separately because the recipe is very seed-dependent.

    HOW TO RUN (project root, .venv active; needs features/chunks_2020; about 30 minutes):
      python experiments/fusion_with_friend_audio.py preds     # -> results/experiments/friend_audio_branch.json
      python experiments/fusion_with_friend_audio.py fuse      # -> results/experiments/fusion_with_friend_audio.json
"""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit, RepeatedStratifiedKFold
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "text")); sys.path.insert(0, str(ROOT / "fusion"))
from data import load_all
from clinicalbert import metrics

SEEDS = [42, 0, 1, 2, 3]; OUTB = ROOT / "results/experiments/friend_audio_branch.json"
rows = load_all(); tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
ids_tr = [r["id"] for r in tr]; ids_te = [r["id"] for r in te]; ytr = np.array([r["label"] for r in tr]); lab = {r["id"]: r["label"] for r in rows}


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))
        self.cls = nn.Sequential(nn.Linear(768, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 2))

    def forward(self, x): return self.cls((torch.softmax(self.att(x), 0) * x).sum(0, keepdim=True)).squeeze(0)


def make_preds():
    feat = {r["id"]: torch.tensor(np.load(ROOT / "features/chunks_2020" / f"{r['id']}.npy").astype(np.float32)[:, 5 - 3]).cuda() for r in rows}

    def p_ad(net, ids):
        net.eval()
        with torch.no_grad(): return np.array([float(torch.softmax(net(feat[i]), 0)[1]) for i in ids])

    def recipe(train_ids, seed):
        torch.manual_seed(seed); rng = np.random.RandomState(seed); y = np.array([lab[i] for i in train_ids])
        ia, iv = next(StratifiedShuffleSplit(1, test_size=int(round(.21 * len(train_ids))), random_state=seed).split(train_ids, y))
        order = [train_ids[i] for i in rng.permutation(ia)]; vids = [train_ids[i] for i in iv]; yv = np.array([lab[i] for i in vids])
        net = Net().cuda(); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-4); lossf = nn.CrossEntropyLoss(); best, state = -1, None
        for ep in range(1, 51):
            net.train()
            for i in order: opt.zero_grad(); lossf(net(feat[i]).unsqueeze(0), torch.tensor([lab[i]]).cuda()).backward(); opt.step()
            f1 = f1_score(yv, (p_ad(net, vids) >= .5).astype(int), zero_division=0)
            if f1 > best: best, state = f1, {k: v.clone() for k, v in net.state_dict().items()}
        net.load_state_dict(state); return net

    res = json.load(open(OUTB)) if OUTB.exists() else {}
    for s in SEEDS:
        if str(s) in res: continue
        oof = np.zeros(len(ids_tr))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=42).split(ids_tr, ytr): oof[b] = p_ad(recipe([ids_tr[i] for i in a], s), [ids_tr[i] for i in b])
        pt = p_ad(recipe(ids_tr, s), ids_te)
        res[str(s)] = dict(oof=oof.tolist(), test=pt.tolist()); json.dump(res, open(OUTB, "w"))
        print(f"seed {s}: OOF acc {metrics(ytr, oof)['acc']:.3f} auc {metrics(ytr, oof)['auc']:.3f} | test acc {metrics(np.array([lab[i] for i in ids_te]), pt)['acc']:.3f} auc {metrics(np.array([lab[i] for i in ids_te]), pt)['auc']:.3f} | test p [{pt.min():.2f},{pt.max():.2f}]", flush=True)


def fuse():
    from fusion_transformer import logit, fit_predict
    P = json.load(open(ROOT / "results/fusion/branch_preds.json")); y, yt = np.array(P["y"]), np.array(P["yt"]); assert P["test_ids"] == ids_te and (y == ytr).all()
    B = json.load(open(OUTB)); variants = {"Our audio model": (np.array(P["oof"]["audio"]), np.array(P["test"]["audio"]))}
    for s in SEEDS: variants[f"Friend recipe, seed {s}"] = (np.array(B[str(s)]["oof"]), np.array(B[str(s)]["test"]))
    variants["Friend recipe, 5-seed average"] = (np.mean([B[str(s)]["oof"] for s in SEEDS], 0), np.mean([B[str(s)]["test"] for s in SEEDS], 0))
    res = {}
    for vn, (ao, at) in variants.items():
        r = dict(audio=dict(oof=metrics(y, ao), test=metrics(yt, at)))
        for cn, extra in (("Text + Audio", []), ("Text + Audio + MMSE", ["clinical"])):
            Z = np.stack([logit(P["oof"]["text"]), logit(ao)] + [logit(P["oof"][e]) for e in extra], 1); Zt = np.stack([logit(P["test"]["text"]), logit(at)] + [logit(P["test"][e]) for e in extra], 1)
            cv = [metrics(y[b], fit_predict(Z[a], y[a], Z[b], 1)) for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(Z, y)]
            pt = np.mean([fit_predict(Z, y, Zt, s) for s in (1, 2, 3, 4, 5)], 0)
            r[cn] = dict(cv=dict(acc=float(np.mean([c["acc"] for c in cv])), auc=float(np.mean([c["auc"] for c in cv]))), test=metrics(yt, pt), late_test=metrics(yt, np.mean([1 / (1 + np.exp(-Zt[:, i])) for i in range(Zt.shape[1])], 0)))
        res[vn] = r
        a, f1_, f2 = r["audio"], r["Text + Audio"], r["Text + Audio + MMSE"]
        print(f"{vn:30s} audio OOF {a['oof']['acc']:.3f}/{a['oof']['auc']:.3f} test {a['test']['acc']:.3f}/{a['test']['auc']:.3f} | T+A fusion CV {f1_['cv']['acc']:.3f}/{f1_['cv']['auc']:.3f} test {f1_['test']['acc']:.3f}/{f1_['test']['auc']:.3f} | +MMSE CV {f2['cv']['acc']:.3f}/{f2['cv']['auc']:.3f} test {f2['test']['acc']:.3f}/{f2['test']['auc']:.3f}", flush=True)
    json.dump(res, open(ROOT / "results/experiments/fusion_with_friend_audio.json", "w"))


if __name__ == "__main__":
    {"preds": make_preds, "fuse": fuse}[sys.argv[1]]()
