"""Fusion Transformer figures from saved results: results/fusion/final.json, results/fusion/branch_preds.json, results/cross_2021/final.json.
Architecture numbers come from fusion/fusion_transformer.py (StackTransformer)."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from PIL import Image
import sys

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "text"))
from clinicalbert import metrics
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
BLUE, GREY, LBLUE, INK = "#1f4e9c", "#9a9a9a", "#e8f0fb", "#111111"
plt.rcParams.update({"font.size": 15, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "figure.facecolor": "white", "axes.facecolor": "white"})
R = json.load(open(ROOT / "results/fusion/final.json")); P = json.load(open(ROOT / "results/fusion/branch_preds.json")); C = json.load(open(ROOT / "results/cross_2021/final.json"))
yt = np.array(P["yt"]); TA, TAM, TM, AM = "Text + Audio", "Text + Audio + Clinical(MMSE)", "Text + Clinical(MMSE)", "Audio + Clinical(MMSE)"
LATE, FT = "Late fusion (mean prob)", "Fusion Transformer"


def save(fig, name, **kw):
    fig.savefig(OUT / f"{name}.png", dpi=200, **kw); plt.close(fig); Image.open(OUT / f"{name}.png").convert("RGB").save(OUT / f"{name}.jpg", quality=95, dpi=(200, 200))


def box(ax, x, y, w, h, t, hl=False, fs=13.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=LBLUE if hl else "white", ec=BLUE, lw=2.6 if hl else 1.8))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=BLUE if hl else INK, fontweight="bold" if hl else None)


def arrow(ax, x1, y1, x2, y2): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))


# 1 architecture
fig, ax = plt.subplots(figsize=(21, 9)); ax.axis("off"); ax.set_xlim(0, 21); ax.set_ylim(0, 9.4)
ys = [6.2, 3.8, 1.4]; names = ["Text branch\nBio_ClinicalBERT\n(5-seed ensemble)", "Audio branch\nwav2vec2 layer 5 +\nattention pooling", "Clinical branch\nage, gender, MMSE\n(feature-token Transformer)"]
for y0, t in zip(ys, names):
    box(ax, .2, y0, 3.9, 1.7, t); box(ax, 5.0, y0 + .2, 2.6, 1.3, "Logit\nlog(p/(1-p)) / 3"); box(ax, 8.5, y0, 3.0, 1.7, "Token\nLinear(1 to 32)\n+ modality embedding")
    arrow(ax, 4.1, y0 + .85, 5.0, y0 + .85); arrow(ax, 7.6, y0 + .85, 8.5, y0 + .85); arrow(ax, 11.5, y0 + .85, 12.5, 4.95)
box(ax, 8.5, 8.5, 3.0, .8, "[CLS] token (learned)", fs=13); arrow(ax, 11.5, 8.9, 12.5, 7.0)
box(ax, 12.5, 1.2, 3.9, 6.5, "Transformer\nencoder\n\n2 layers\n4 attention heads\nwidth 32, FFN 64\npre-norm, dropout 0.1\n\nModality dropout 0.25\n(training only: a branch\nis randomly hidden)", hl=True, fs=14)
box(ax, 17.4, 3.5, 3.4, 2.9, "CLS output\nLayerNorm + Linear\n\nAD probability", hl=True, fs=14); arrow(ax, 16.4, 4.95, 17.4, 4.95)
ax.text(10.5, .55, "17,345 trainable parameters (text + audio) | 17,377 (text + audio + MMSE) | AdamW lr 3e-3, weight decay 0.01, 250 epochs, BCE loss", ha="center", fontsize=14)
ax.text(10.5, 9.15 - 0.05, "", ha="center"); fig.suptitle("Fusion Transformer architecture", color=BLUE, fontweight="bold", fontsize=22, y=.98)
save(fig, "fusion_architecture", bbox_inches="tight")

# 2 protocol
fig, ax = plt.subplots(figsize=(21, 5.9)); ax.axis("off"); ax.set_xlim(0, 21); ax.set_ylim(0, 5.9)
rows = [(3.4, ["108 train\nsubjects", "5 folds (seed 42):\neach branch re-trained\nwithout the held-out fold", "Out-of-fold\nbranch logits\n(108 subjects)", "Fusion Transformer\ntrained on the\nout-of-fold logits", "5x3 CV on the logits\n+ final fit (5 seeds)"]),
        (.3, ["48 test\nsubjects", "Final branch models\n(trained on all 108)", "Branch logits\n(48 subjects)", "Fusion Transformer\n(final fit, frozen)", "Test metrics\n(scored once)"])]
for y0, labs in rows:
    for i, t in enumerate(labs):
        x0 = .2 + i * 4.15; box(ax, x0, y0, 3.5, 2.1, t, hl=i in (0, 4) and False, fs=13.5)
        if i < 4: arrow(ax, x0 + 3.5, y0 + 1.05, x0 + 4.15, y0 + 1.05)
ax.text(.2, 5.65, "Training (leakage control)", fontsize=15, color=BLUE, fontweight="bold"); ax.text(.2, 2.55, "Held-out test", fontsize=15, color=BLUE, fontweight="bold")
save(fig, "fusion_protocol", bbox_inches="tight")

# 3 transformer vs late fusion
combos = [TA, TAM, TM, AM]; labs = ["Text\n+ Audio", "Text + Audio\n+ MMSE", "Text\n+ MMSE", "Audio\n+ MMSE"]; x = np.arange(4); w = .38
fig, axs = plt.subplots(1, 2, figsize=(20, 7.8), sharey=True)
for ax, key, title in ((axs[0], "cv", "5x3 cross-validation (108 subjects)"), (axs[1], "test", "Held-out test (48 subjects)")):
    for dx, rn, c in ((-w / 2, LATE, GREY), (w / 2, FT, BLUE)):
        for i, cn in enumerate(combos):
            v = R[cn][rn][key]["acc"]; ax.bar(i + dx, v, w, color=c, edgecolor=INK, lw=.8); ax.text(i + dx, v + .008, f"{v * 100:.1f}%", ha="center", fontsize=13, color=BLUE if rn == FT else INK, fontweight="bold" if rn == FT else None)
    ax.set_xticks(x); ax.set_xticklabels(labs); ax.set_ylim(.6, 1.02); ax.set_title(title, color=BLUE, fontweight="bold", fontsize=17)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[1].axhline(.854, color=INK, ls="--", lw=1.4); axs[1].text(-.45, .862, "text alone 85.4%", ha="left", fontsize=12.5)
axs[0].set_ylabel("Accuracy"); fig.suptitle("Fusion Transformer vs late fusion (average of branch probabilities)", color=BLUE, fontweight="bold", fontsize=20)
fig.legend(handles=[Patch(fc=GREY, ec=INK, label="Late fusion"), Patch(fc=BLUE, ec=INK, label="Fusion Transformer")], loc="lower center", ncol=2, frameon=False, fontsize=15)
fig.tight_layout(rect=(0, .07, 1, .95)); save(fig, "fusion_results_comparison")


def roc(y, p):
    o = np.argsort(-p); ys = y[o]; tp = np.cumsum(ys == 1) / (y == 1).sum(); fp = np.cumsum(ys == 0) / (y == 0).sum(); return np.r_[0, fp], np.r_[0, tp]


# 4 ROC
curves = [("Text (ClinicalBERT)", np.array(P["test"]["text"]), GREY, "-"), ("Audio (wav2vec2)", np.array(P["test"]["audio"]), "#c9c9c9", "-"), ("Clinical (MMSE)", np.array(P["test"]["clinical"]), "#6b6b6b", "--"),
          ("Fusion: text + audio", np.array(R[TA][FT]["test_prob"]), "#6f9be0", "-"), ("Fusion: text + audio + MMSE", np.array(R[TAM][FT]["test_prob"]), BLUE, "-")]
fig, ax = plt.subplots(figsize=(9.5, 8.5))
for n, p, c, ls in curves:
    f, t = roc(yt, p); a = metrics(yt, p)["auc"]; ax.plot(f, t, color=c, ls=ls, lw=3.4 if c == BLUE else 2.2, label=f"{n} (AUC {a:.3f})")
ax.plot([0, 1], [0, 1], color=INK, ls=":", lw=1); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate"); ax.legend(loc="lower right", fontsize=12.5, frameon=False)
ax.set_title("ROC curves on the 48 test subjects", color=BLUE, fontweight="bold", fontsize=18)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); save(fig, "fusion_roc_curves")

# 5 confusion
fig, axs = plt.subplots(1, 2, figsize=(14, 6.6))
for ax, cn, ttl in ((axs[0], TA, "Text + audio"), (axs[1], TAM, "Text + audio + MMSE")):
    q = (np.array(R[cn][FT]["test_prob"]) >= .5).astype(int); M = np.array([[((yt == 0) & (q == 0)).sum(), ((yt == 0) & (q == 1)).sum()], [((yt == 1) & (q == 0)).sum(), ((yt == 1) & (q == 1)).sum()]])
    ax.imshow(M, cmap="Blues", vmin=0, vmax=24)
    for (i, j), v in np.ndenumerate(M): ax.text(j, i, str(v), ha="center", va="center", fontsize=32, fontweight="bold", color="white" if v > 14 else INK)
    t = R[cn][FT]["test"]; ax.set_xticks([0, 1]); ax.set_xticklabels(["Control", "AD"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Control", "AD"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{ttl}\nacc {t['acc'] * 100:.1f}%  prec {t['prec']:.2f}  recall {t['rec']:.2f}", color=BLUE, fontweight="bold", fontsize=15)
fig.suptitle("Fusion Transformer - confusion matrices (test, 48 subjects)", color=BLUE, fontweight="bold", fontsize=18); fig.tight_layout(rect=(0, 0, 1, .94)); save(fig, "fusion_confusion")

# 6 branches vs fusion
items = [("Text", P["test"]["text"]), ("Audio", P["test"]["audio"]), ("Clinical\n(MMSE)", P["test"]["clinical"]), ("Fusion\ntext + audio", R[TA][FT]["test_prob"]), ("Fusion\ntext + audio\n+ MMSE", R[TAM][FT]["test_prob"])]
fig, ax = plt.subplots(figsize=(15, 7.5))
for i, (n, p) in enumerate(items):
    p = np.array(p); a = float(((p >= .5) == yt).mean()); auc = metrics(yt, p)["auc"]; c = BLUE if i >= 3 else GREY
    ax.bar(i, a, .6, color=c, edgecolor=INK, lw=.8); ax.text(i, a + .01, f"{a * 100:.1f}%\nAUC {auc:.3f}", ha="center", fontsize=14, color=BLUE if i >= 3 else INK, fontweight="bold" if i >= 3 else None)
ax.set_xticks(range(5)); ax.set_xticklabels([n for n, _ in items]); ax.set_ylim(.5, 1.05); ax.set_ylabel("Test accuracy"); ax.set_title("Each branch alone vs fusion (48 test subjects)", color=BLUE, fontweight="bold", fontsize=19)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); save(fig, "fusion_branches_vs_fusion")

# 7 cross-dataset 2021
M21 = C["metrics"]; order = [("Text", "Text (ClinicalBERT, Whisper text)"), ("Audio", "Audio (wav2vec2 attention)"), ("Late fusion", "Late fusion (mean prob)"), ("Fusion\nTransformer", "Fusion Transformer")]
fig, ax = plt.subplots(figsize=(15, 7.5)); w = .38
for i, (n, k) in enumerate(order):
    m = M21["clean_105 | " + k]; hl = i == 3; lo, hi = m["acc_ci95"]
    ax.bar(i - w / 2, m["acc"], w, color=BLUE if hl else GREY, edgecolor=INK, lw=.8, yerr=[[m["acc"] - lo], [hi - m["acc"]]], capsize=6, ecolor=INK)
    ax.text(i - w / 2, hi + .012, f"{m['acc'] * 100:.1f}%", ha="center", fontsize=14, color=BLUE if hl else INK, fontweight="bold" if hl else None)
    ax.bar(i + w / 2, m["auc"], w, color="#8fb0e3" if hl else "#cfcfcf", edgecolor=INK, lw=.8); ax.text(i + w / 2, m["auc"] + .012, f"{m['auc']:.3f}", ha="center", fontsize=14)
ax.set_xticks(range(4)); ax.set_xticklabels([n for n, _ in order]); ax.set_ylim(.4, 1.0); ax.set_ylabel("Score")
ax.set_title("ADReSSo 2021 (105 clean subjects): models trained on 2020 only", color=BLUE, fontweight="bold", fontsize=19)
ax.legend(handles=[Patch(fc=GREY, ec=INK, label="Accuracy (bar = 95% bootstrap CI)"), Patch(fc="#cfcfcf", ec=INK, label="ROC-AUC")], loc="upper left", frameon=False, fontsize=13)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); save(fig, "fusion_cross2021")
print("ok")
