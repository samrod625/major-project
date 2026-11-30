"""Cross-dataset (ADReSSo 2021) check of the fusion Transformer with the FRIEND'S audio recipe vs our audio model. Everything is trained on 2020 only.
The friend's recipe works on per-chunk vectors; 2021 has no official chunks, so the 2021 participant segments are cut into 1.2 s windows (the mean length of the
2020 official chunks) and each window gets a wav2vec2-base layer-5 mean vector. This chunking is an assumption and a source of shift. Scored on the 105 clean subjects.

    HOW TO RUN (project root, .venv active; run fusion_with_friend_audio.py preds and cross_dataset_2021/evaluate_with_mmse.py first; about 15 minutes):
      python experiments/cross2021_friend_audio.py     # -> results/experiments/cross2021_friend_audio.json
"""
import sys, json
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
for p in ("text", "audio", "fusion"): sys.path.insert(0, str(ROOT / p))
from data import load_all
from clinicalbert import metrics
from asr import load_wav, SR
from extract import jobs
from fusion_transformer import logit, fit_predict

SEEDS = [42, 0, 1, 2, 3]; WIN = int(1.2 * SR); CH21 = ROOT / "features/chunks_2021"
rows = load_all(); tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]; lab = {r["id"]: r["label"] for r in rows}
ids_tr = [r["id"] for r in tr]; ids_te = [r["id"] for r in te]


def extract_2021():
    from transformers import Wav2Vec2Model
    CH21.mkdir(parents=True, exist_ok=True); model = Wav2Vec2Model.from_pretrained(str(ROOT / "models/wav2vec2-base")).cuda().eval()
    for sid, wav, spans in jobs("2021"):
        if (CH21 / f"{sid}.npy").exists(): continue
        x = load_wav(wav); chunks = []
        for a, b in spans:
            seg = x[int(a * SR / 1000): int(b * SR / 1000)]
            for i in range(0, len(seg), WIN):
                c = seg[i:i + WIN]
                if len(c) >= 0.3 * SR: chunks.append((c - c.mean()) / (c.std() + 1e-7))
        feats = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, len(chunks), 32):
                grp = chunks[i:i + 32]
                if all(len(c) == WIN for c in grp): feats += list(model(torch.tensor(np.stack(grp), dtype=torch.float32, device="cuda"), output_hidden_states=True).hidden_states[5].float().mean(1).cpu().numpy())
                else:
                    for c in grp: feats.append(model(torch.tensor(c, dtype=torch.float32, device="cuda")[None], output_hidden_states=True).hidden_states[5][0].float().mean(0).cpu().numpy())
        np.save(CH21 / f"{sid}.npy", np.array(feats, np.float16)); print(sid, len(feats), flush=True)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(768, 128), nn.Tanh(), nn.Linear(128, 1))
        self.cls = nn.Sequential(nn.Linear(768, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 2))

    def forward(self, x): return self.cls((torch.softmax(self.att(x), 0) * x).sum(0, keepdim=True)).squeeze(0)


def main():
    extract_2021()
    feat = {r["id"]: torch.tensor(np.load(ROOT / "features/chunks_2020" / f"{r['id']}.npy").astype(np.float32)[:, 5 - 3]).cuda() for r in rows}
    C = json.load(open(ROOT / "results/cross_2021/final.json")); W = json.load(open(ROOT / "results/cross_2021/with_mmse.json")); ids21 = C["ids"]; y21 = np.array(C["y"]); clean = np.array(C["clean"])
    for i in ids21:
        a = np.load(CH21 / f"{i}.npy").astype(np.float32); feat[i] = torch.tensor(a if a.ndim == 2 and len(a) else np.zeros((1, 768), np.float32)).cuda()
    clean = clean & np.array([np.load(CH21 / f"{i}.npy").ndim == 2 for i in ids21])           # 5 control subjects have no participant segments (interviewer-only CSV): not scored
    print("scored subjects:", int(clean.sum()), "(105 clean minus 5 without participant segments)")
    print("2021 chunks per subject: mean %.1f | 2020: mean %.1f" % (np.mean([len(feat[i]) for i in ids21]), np.mean([len(feat[i]) for i in ids_tr])))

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

    B = json.load(open(ROOT / "results/experiments/friend_audio_branch.json")); P = json.load(open(ROOT / "results/fusion/branch_preds.json")); y20 = np.array(P["y"])
    f21 = {}
    for s in SEEDS:
        net = recipe(ids_tr, s); f21[s] = p_ad(net, ids21); same = np.abs(p_ad(net, ids_te) - np.array(B[str(s)]["test"])).max()
        m = metrics(y21[clean], f21[s][clean]); print(f"seed {s}: 2021 audio alone acc {m['acc']:.3f} auc {m['auc']:.3f} p[{f21[s].min():.2f},{f21[s].max():.2f}] (2020 test preds differ from saved by max {same:.3f})", flush=True)
    variants = {f"Friend seed {s}": (np.array(B[str(s)]["oof"]), f21[s]) for s in SEEDS}
    variants["Friend 5-seed average"] = (np.mean([B[str(s)]["oof"] for s in SEEDS], 0), np.mean([f21[s] for s in SEEDS], 0))
    pt21, pa21, pc21 = np.array(C["text"]), np.array(C["audio"]), np.array(W["clinical"]); rng = np.random.default_rng(0)
    ours = {"Text + Audio": np.array(C["fusion"]), "Text + Audio + MMSE": np.array(W["fusion"])}

    def ci(yy, pp):
        a = []
        for _ in range(1000):
            k = rng.integers(0, len(yy), len(yy))
            if len(set(yy[k])) > 1: a.append(metrics(yy[k], pp[k])["acc"])
        return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]

    res = {"ours": {}}
    for cn, extra in (("Text + Audio", []), ("Text + Audio + MMSE", ["clinical"])):
        m = metrics(y21[clean], ours[cn][clean]); m["acc_ci95"] = ci(y21[clean], ours[cn][clean]); res["ours"][cn] = m
        print(f"{'OUR audio model':24s} {cn:22s} acc {m['acc']:.3f} [{m['acc_ci95'][0]:.2f}-{m['acc_ci95'][1]:.2f}] auc {m['auc']:.3f}")
    for vn, (ao, a21) in variants.items():
        res[vn] = {"audio_alone_2021": metrics(y21[clean], a21[clean])}
        for cn, extra in (("Text + Audio", []), ("Text + Audio + MMSE", ["clinical"])):
            Z = np.stack([logit(P["oof"]["text"]), logit(ao)] + [logit(P["oof"][e]) for e in extra], 1); Z21 = np.stack([logit(pt21), logit(a21)] + [logit(pc21) for _ in extra], 1)
            pf = np.mean([fit_predict(Z, y20, Z21, s) for s in (1, 2, 3, 4, 5)], 0); m = metrics(y21[clean], pf[clean]); m["acc_ci95"] = ci(y21[clean], pf[clean])
            d = [metrics(y21[clean][k], pf[clean][k])["acc"] - metrics(y21[clean][k], ours[cn][clean][k])["acc"] for k in (rng.integers(0, int(clean.sum()), int(clean.sum())) for _ in range(1000)) if len(set(y21[clean][k])) > 1]
            m["acc_diff_vs_ours_ci95"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]; res[vn][cn] = m
            print(f"{vn:24s} {cn:22s} acc {m['acc']:.3f} [{m['acc_ci95'][0]:.2f}-{m['acc_ci95'][1]:.2f}] prec {m['prec']:.3f} rec {m['rec']:.3f} auc {m['auc']:.3f} | diff vs ours {m['acc'] - res['ours'][cn]['acc']:+.3f} [{m['acc_diff_vs_ours_ci95'][0]:+.2f},{m['acc_diff_vs_ours_ci95'][1]:+.2f}]", flush=True)
    json.dump(res, open(ROOT / "results/experiments/cross2021_friend_audio.json", "w"))


if __name__ == "__main__":
    main()
