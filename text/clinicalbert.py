"""Final text model: fine-tuned Bio_ClinicalBERT (5-seed ensemble) on ADReSS 2020 transcripts.

    HOW TO RUN (from the project root, with the .venv active):
      python text/clinicalbert.py eval      # TEXT-MODEL ACCURACY: loads the 5 saved checkpoints, scores the 48 test subjects (fast)
      python text/clinicalbert.py train     # (optional, slow) re-train 5 seeds on the 108 train subjects, overwrite checkpoints, eval on test
    from clinicalbert import predict      # predict(list_of_texts) -> AD probability (mean of the 5 seeds)

Hyper-parameters (fixed, never tuned on test): lr 3e-5, 8 epochs, batch 8, AdamW wd 0.01,
10% warm-up + linear decay, fp16 autocast, max 512 tokens.
"""
import sys, json, random
from pathlib import Path
import numpy as np
import torch
from scipy.stats import rankdata
from transformers import AutoTokenizer, AutoModelForSequenceClassification

sys.path.insert(0, str(Path(__file__).parent))
from data import load_all, ROOT

CKPT = "emilyalsentzer/Bio_ClinicalBERT"
MODEL_DIR = ROOT / "models" / "text_clinicalbert"
SEEDS = [1, 2, 3, 4, 5]
LR, EPOCHS, BS = 3e-5, 8, 8


def metrics(y, p, thr=0.5):
    y = np.asarray(y); pr = (np.asarray(p) >= thr).astype(int)
    tp = np.sum((y == 1) & (pr == 1)); rec = tp / np.sum(y == 1); spec = np.sum((y == 0) & (pr == 0)) / np.sum(y == 0)
    prec = tp / max(1, np.sum(pr == 1)); f1 = 0 if prec + rec == 0 else 2 * prec * rec / (prec + rec)
    r = rankdata(p); n1 = np.sum(y == 1); auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))
    return dict(acc=float(np.mean(y == pr)), prec=float(prec), rec=float(rec), spec=float(spec), f1=float(f1), auc=float(auc))


def _batches(tok, texts, bs, y=None, rng=None):
    idx = np.arange(len(texts))
    if rng is not None:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        enc = tok([texts[k] for k in j], truncation=True, max_length=512, padding=True, return_tensors="pt")
        if y is not None:
            enc["labels"] = torch.tensor(np.asarray(y)[j])
        yield enc


def fit(texts, y, seed):
    torch.manual_seed(seed); random.seed(seed); rng = np.random.RandomState(seed)
    tok = AutoTokenizer.from_pretrained(CKPT)
    mdl = AutoModelForSequenceClassification.from_pretrained(CKPT, num_labels=2).cuda()
    opt = torch.optim.AdamW(mdl.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * int(np.ceil(len(texts) / BS))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.1 * steps), max(0.0, (steps - s) / (0.9 * steps))))
    scaler = torch.amp.GradScaler("cuda"); mdl.train()
    for _ in range(EPOCHS):
        for enc in _batches(tok, texts, BS, y, rng):
            enc = {k: v.cuda() for k, v in enc.items()}
            with torch.autocast("cuda", dtype=torch.float16):
                loss = mdl(**enc).loss
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sch.step()
    return tok, mdl.eval()


@torch.no_grad()
def _probs(tok, mdl, texts):
    out = []
    for enc in _batches(tok, texts, 16):
        enc = {k: v.cuda() for k, v in enc.items()}
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(torch.softmax(mdl(**enc).logits.float(), -1)[:, 1].cpu().numpy())
    return np.concatenate(out)


def predict(texts):
    """Mean AD probability over the saved seed checkpoints."""
    ps = []
    for s in SEEDS:
        d = MODEL_DIR / f"seed{s}"
        tok = AutoTokenizer.from_pretrained(d); mdl = AutoModelForSequenceClassification.from_pretrained(d).cuda().eval()
        ps.append(_probs(tok, mdl, texts)); del mdl; torch.cuda.empty_cache()
    return np.mean(ps, 0)


def train():
    rows = load_all()
    tr = [r for r in rows if r["split"] == "train"]; te = [r for r in rows if r["split"] == "test"]
    Xtr, ytr = [r["text"] for r in tr], np.array([r["label"] for r in tr])
    Xte, yte = [r["text"] for r in te], np.array([r["label"] for r in te])
    per_seed = []
    for s in SEEDS:
        tok, mdl = fit(Xtr, ytr, s)
        p = _probs(tok, mdl, Xte); per_seed.append(p)
        mdl.save_pretrained(MODEL_DIR / f"seed{s}"); tok.save_pretrained(MODEL_DIR / f"seed{s}")
        m = metrics(yte, p); print(f"seed {s}: acc {m['acc']:.3f} f1 {m['f1']:.3f} auc {m['auc']:.3f}", flush=True)
        del mdl; torch.cuda.empty_cache()
    ens = np.mean(per_seed, 0); m = metrics(yte, ens)
    print("5-seed ensemble on test:", {k: round(v, 3) for k, v in m.items()})
    out = ROOT / "results" / "text" / "clinicalbert_final.json"
    json.dump(dict(test_ids=[r["id"] for r in te], y=yte.tolist(), per_seed=[p.tolist() for p in per_seed],
                   ensemble=ens.tolist(), metrics=m), open(out, "w"))


def evaluate():
    """Score the saved 5-seed ensemble on the 48 ADReSS 2020 test subjects."""
    te = [r for r in load_all() if r["split"] == "test"]; y = np.array([r["label"] for r in te])
    for k, v in metrics(y, predict([r["text"] for r in te])).items(): print(f"{k:5s} {v:.3f}")


if __name__ == "__main__":
    if sys.argv[1:] == ["train"]:
        train()
    elif sys.argv[1:] == ["eval"]:
        evaluate()
