"""Fusion Transformer over the FINAL branch models (text ClinicalBERT, audio attention model, clinical) - ADReSS 2020 only.

    HOW TO RUN (project root, .venv active):
      python fusion/fusion_transformer.py fuse     # FUSION-MODEL ACCURACY: fusion Transformer vs late fusion, 5x3 CV + test once (fast, uses saved branch predictions)
      python fusion/fusion_transformer.py preds    # (optional, slow) re-compute the out-of-fold branch predictions that 'fuse' reads
Leakage control: the final branch models saw all 108 train labels, so fusion is trained on OUT-OF-FOLD branch outputs
(5 folds, each branch model re-fit without the held-out subjects). Test inputs come from the final saved branch models.
"""
import sys, json, importlib.util
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "text"))
from data import load_all
import clinicalbert as cb
from clinicalbert import metrics

def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
AUD = _load("audio_model", ROOT / "audio" / "audio_model.py"); CLI = _load("clinical_model", ROOT / "clinical" / "clinical_model.py")
OUT = ROOT / "results" / "fusion" / "branch_preds.json"
SEEDS = (1, 2, 3)


def make_preds():
    rows = load_all(); tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
    y = np.array([r["label"] for r in tr]); n = len(tr); oof = {k: np.zeros(n) for k in ("text", "audio", "clinical")}
    Ftr = AUD.load([r["id"] for r in tr]); Xc, Mc = CLI.features(tr); texts = [r["text"] for r in tr]
    for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(tr, y)):
        print("fold", k + 1, flush=True)
        oof["text"][b] = np.mean([cb._probs(*(lambda t_m: (t_m[0], t_m[1]))(cb.fit([texts[i] for i in a], y[a], s)), [texts[i] for i in b]) for s in SEEDS], 0)
        torch.cuda.empty_cache()
        mu, sd = AUD.scaler([Ftr[i] for i in a]); Za = [(Ftr[i] - mu) / sd for i in a]; Zb = [(Ftr[i] - mu) / sd for i in b]
        oof["audio"][b] = np.mean([AUD.probs(AUD.fit(Za, y[a], s), Zb) for s in SEEDS], 0)
        oof["clinical"][b] = np.mean([CLI.fit_predict(Xc[a], Mc[a], y[a], Xc[b], Mc[b], [0, 1, 2], s) for s in SEEDS], 0)
    # final-model predictions on the 48 test subjects (already computed and saved by each branch)
    t = json.load(open(ROOT / "results" / "text" / "clinicalbert_final.json")); a_ = json.load(open(ROOT / "results" / "audio" / "final.json"))
    c = json.load(open(ROOT / "results" / "clinical" / "final.json"))["full"]
    assert t["test_ids"] == a_["test_ids"] == [r["id"] for r in te]
    test = dict(text=t["ensemble"], audio=a_["test_prob"], clinical=c["test_prob"])
    yt = [r["label"] for r in te]
    for k in oof: print(f"{k:9s} OOF acc {metrics(y, oof[k])['acc']:.3f} auc {metrics(y, oof[k])['auc']:.3f} | test acc {metrics(yt, np.array(test[k]))['acc']:.3f} auc {metrics(yt, np.array(test[k]))['auc']:.3f}")
    json.dump(dict(y=y.tolist(), yt=yt, oof={k: v.tolist() for k, v in oof.items()}, test=test, test_ids=[r["id"] for r in te]), open(OUT, "w"))


def logit(p): p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4); return np.log(p / (1 - p))


class StackTransformer(nn.Module):
    """One token per modality (its logit) + modality embedding, 2-layer self-attention encoder, modality dropout."""
    def __init__(self, M, D=32, p_mod=0.25):
        super().__init__(); self.p_mod = p_mod
        self.val = nn.Linear(1, D); self.typ = nn.Parameter(torch.randn(M, D) * 0.1); self.cls = nn.Parameter(torch.zeros(1, 1, D))
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(D, 4, 64, 0.1, batch_first=True, norm_first=True), 2)
        self.head = nn.Sequential(nn.LayerNorm(D), nn.Linear(D, 1))

    def forward(self, z):                                    # z (B,M) logits
        B, M = z.shape; keep = torch.ones(B, M, dtype=torch.bool, device=z.device)
        if self.training and self.p_mod > 0 and M > 1:
            keep = torch.rand(B, M, device=z.device) > self.p_mod; keep[~keep.any(1), 0] = True
        x = torch.cat([self.cls.expand(B, -1, -1), self.val(z[..., None] / 3) + self.typ], 1)
        pad = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=z.device), ~keep], 1)
        return self.head(self.enc(x, src_key_padding_mask=pad)[:, 0]).squeeze(-1)


def fit_predict(Ztr, ytr, Zte, seed, epochs=250):
    torch.manual_seed(seed); net = StackTransformer(Ztr.shape[1]); opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-2)
    zt, yt = torch.tensor(Ztr, dtype=torch.float32), torch.tensor(ytr, dtype=torch.float32)
    for _ in range(epochs):
        net.train(); loss = nn.functional.binary_cross_entropy_with_logits(net(zt), yt); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor(Zte, dtype=torch.float32))).numpy()


def fuse():
    P = json.load(open(OUT)); y, yt = np.array(P["y"]), np.array(P["yt"])
    combos = {"Text + Audio": ["text", "audio"], "Text + Audio + Clinical(MMSE)": ["text", "audio", "clinical"],
              "Text + Clinical(MMSE)": ["text", "clinical"], "Audio + Clinical(MMSE)": ["audio", "clinical"]}
    res = {}
    for name, mods in combos.items():
        Z = np.stack([logit(P["oof"][m]) for m in mods], 1); Zt = np.stack([logit(P["test"][m]) for m in mods], 1)
        rows = {"Late fusion (mean prob)": (lambda a, b, c, d: np.mean([1 / (1 + np.exp(-d[:, i])) for i in range(d.shape[1])], 0)),
                "Fusion Transformer": (lambda a, b, c, d: np.mean([fit_predict(a, b, c, s) for s in (1, 2, 3)], 0) if False else fit_predict(a, b, c, 1))}
        out = {}
        for rn, fn in rows.items():
            cv = []
            for a, b in RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=42).split(Z, y):
                cv.append(metrics(y[b], fn(Z[a], y[a], Z[b], Z[b])))
            if rn == "Fusion Transformer": pt = np.mean([fit_predict(Z, y, Zt, s) for s in (1, 2, 3, 4, 5)], 0)
            else: pt = fn(Z, y, Zt, Zt)
            m = metrics(yt, pt); cvm = {k: float(np.mean([c[k] for c in cv])) for k in cv[0]}
            out[rn] = dict(cv=cvm, test=m, test_prob=pt.tolist())
            print(f"{name:32s} {rn:24s} CV acc {cvm['acc']:.3f} auc {cvm['auc']:.3f} | test acc {m['acc']:.3f} prec {m['prec']:.3f} rec {m['rec']:.3f} f1 {m['f1']:.3f} auc {m['auc']:.3f}", flush=True)
        res[name] = out
    json.dump(res, open(ROOT / "results" / "fusion" / "final.json", "w"))


if __name__ == "__main__":
    {"preds": make_preds, "fuse": fuse}[sys.argv[1]]()
