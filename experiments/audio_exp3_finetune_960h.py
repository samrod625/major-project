"""PPT Exp 3 - fine-tune the TOP 4 transformer layers of wav2vec2-base-960h (AdamW, cosine decay, AMP), ADReSS 2020.

    python experiments/audio_exp3_finetune_960h.py extract 2020|2021   # cache layer-8 hidden states (the frozen lower 8 layers) of participant speech
    LR=2e-5 REPEATS=1 python experiments/audio_exp3_finetune_960h.py cv      # CV on the 108 train subjects (settings are chosen here, never on test)
    python experiments/audio_exp3_finetune_960h.py preds                      # out-of-fold + test predictions (needs the cv choice of LR) -> results/experiments/audio_ft960_preds.json
The lower 8 layers + CNN are frozen, so their output is cached once; training then only runs layers 9-12 + a head (fast on 4 GB).
"""
import sys, os, json, copy
from pathlib import Path
import numpy as np, torch, torch.nn as nn
from transformers import Wav2Vec2Model
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "text")); sys.path.insert(0, str(ROOT / "audio"))
from asr import load_wav, SR
from extract import participant_audio, jobs, WIN
from data import load_all
from clinicalbert import metrics

M960 = str(ROOT / "models" / "wav2vec2-base-960h"); CUT = 8; CROP = 300           # 300 frames = 6 s at 50 Hz
OUT = ROOT / "models" / "audio_ft960"; _BASE = []


def feat_dir(year): return ROOT / "features" / f"ft960_L{CUT}_{year}"


@torch.no_grad()
def extract(year):
    d = feat_dir(year); d.mkdir(parents=True, exist_ok=True)
    m = Wav2Vec2Model.from_pretrained(M960); m.encoder.layers = m.encoder.layers[:CUT]; m = m.cuda().eval()
    for sid, wav, spans in jobs(year):
        f = d / f"{sid}.npz"
        if f.exists(): continue
        x = participant_audio(load_wav(wav), spans); wins = []
        for i in range(0, len(x), WIN):
            c = x[i:i + WIN]
            if len(c) < 0.5 * SR: continue
            c = (c - c.mean()) / (c.std() + 1e-7)
            with torch.autocast("cuda", dtype=torch.float16):
                h = m(torch.tensor(c, dtype=torch.float32, device="cuda")[None], output_hidden_states=True).hidden_states[CUT]
            wins.append(h[0].float().cpu().numpy().astype(np.float16))
        np.savez(f, *wins); print(sid, flush=True)


def load(ids, year="2020"):
    out = []
    for i in ids:
        z = np.load(feat_dir(year) / f"{i}.npz"); out.append([torch.from_numpy(z[k]) for k in z.files])
    return out


class Top(nn.Module):
    def __init__(self):
        super().__init__()
        if not _BASE: _BASE.append(Wav2Vec2Model.from_pretrained(M960))
        self.layers = copy.deepcopy(nn.ModuleList(_BASE[0].encoder.layers[CUT:]))
        self.head = nn.Sequential(nn.LayerNorm(768), nn.Dropout(0.3), nn.Linear(768, 1))

    def forward(self, x):
        for l in self.layers:
            o = l(x); x = o[0] if isinstance(o, tuple) else o
        return self.head(x.mean(1)).squeeze(-1)


def crop(wins, rng):
    ok = [w for w in wins if len(w) >= CROP]
    if not ok:
        w = max(wins, key=len); return w[:CROP] if len(w) >= CROP else torch.cat([w, w.new_zeros(CROP - len(w), w.shape[1])])
    w = ok[rng.choice(len(ok), p=np.array([len(w) for w in ok], float) / sum(len(w) for w in ok))]; s = rng.integers(0, len(w) - CROP + 1)
    return w[s:s + CROP]


def fit(fs, y, seed, lr=None, epochs=21, K=4, bs=8):
    lr = lr or float(os.environ.get("LR", 2e-5)); torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Top().cuda(); opt = torch.optim.AdamW([{"params": net.layers.parameters(), "lr": lr}, {"params": net.head.parameters(), "lr": lr * 20}], weight_decay=1e-2)
    steps = epochs * int(np.ceil(len(fs) * K / bs)); sch = torch.optim.lr_scheduler.OneCycleLR(opt, [lr, lr * 20], total_steps=steps, pct_start=0.1, anneal_strategy="cos")
    sc = torch.amp.GradScaler(); yt = torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        idx = rng.permutation(np.repeat(np.arange(len(fs)), K)); net.train()
        for b in range(0, len(idx), bs):
            ii = idx[b:b + bs]; x = torch.stack([crop(fs[i], rng) for i in ii]).float().cuda()
            with torch.autocast("cuda", dtype=torch.float16): out = net(x)
            loss = nn.functional.binary_cross_entropy_with_logits(out.float(), yt[ii].cuda()); opt.zero_grad(); sc.scale(loss).backward(); sc.step(opt); sc.update(); sch.step()
    return net.eval()


@torch.no_grad()
def probs(net, fs):
    res = []
    for wins in fs:
        ps, ws = [], []
        for w in wins:
            with torch.autocast("cuda", dtype=torch.float16): ps.append(torch.sigmoid(net(w[None].float().cuda()).float()).item())
            ws.append(len(w))
        res.append(np.average(ps, weights=ws))
    return np.array(res)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "extract": extract(sys.argv[2]); sys.exit()
    rows = load_all(); tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
    Ftr = load([r["id"] for r in tr]); y = np.array([r["label"] for r in tr])
    if mode == "cv":
        reps = int(os.environ.get("REPEATS", 1)); cv = []
        for k, (a, b) in enumerate(RepeatedStratifiedKFold(n_splits=5, n_repeats=reps, random_state=42).split(Ftr, y)):
            net = fit([Ftr[i] for i in a], y[a], k); m = metrics(y[b], probs(net, [Ftr[i] for i in b])); cv.append(m); print(k, {q: round(v, 3) for q, v in m.items()}, flush=True)
            del net; torch.cuda.empty_cache()
        s = {q: (float(np.mean([c[q] for c in cv])), float(np.std([c[q] for c in cv]))) for q in cv[0]}
        print("CV", {q: f"{v[0]:.3f}+-{v[1]:.3f}" for q, v in s.items()})
        json.dump(dict(lr=os.environ.get("LR", "2e-5"), repeats=reps, cv=s), open(ROOT / "results" / "experiments" / f"audio_ft960_cv_lr{os.environ.get('LR', '2e-5')}.json", "w"))
    if mode == "preds":      # out-of-fold (same folds as fusion/fusion_transformer.py) + final-model test predictions, for the Exp 8 ensemble / fusion
        lr = float(os.environ.get("LR", 3e-4)); Fte = load([r["id"] for r in te]); yt = np.array([r["label"] for r in te]); oof = np.zeros(len(y))
        for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(Ftr, y)):
            oof[b] = np.mean([probs(fit([Ftr[i] for i in a], y[a], s, lr), [Ftr[i] for i in b]) for s in (1, 2)], 0); torch.cuda.empty_cache(); print("fold", k + 1, flush=True)
        pt = np.mean([probs(fit(Ftr, y, s, lr), Fte) for s in (1, 2, 3, 4, 5)], 0)
        print("OOF", {q: round(v, 3) for q, v in metrics(y, oof).items()}); print("TEST", {q: round(v, 3) for q, v in metrics(yt, pt).items()})
        json.dump(dict(lr=lr, oof=oof.tolist(), test=pt.tolist(), test_ids=[r["id"] for r in te]), open(ROOT / "results" / "experiments" / "audio_ft960_preds.json", "w"))
