"""Text-modality figures. Values = the 7-configuration table in PPT/ADReSS_2020_Text_Modality_Algorithm_Comparison_Report.pdf (p.13).
Confusion matrices are derived from the reported test precision/recall and the 24 AD / 24 CN test split (checked against reported accuracy)."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch

OUT = Path(__file__).resolve().parents[1] / "figures"; OUT.mkdir(exist_ok=True)
BLUE, GREY, LBLUE, LGREY, INK = "#1f4e9c", "#8c8c8c", "#8fb0e3", "#cfcfcf", "#111111"
plt.rcParams.update({"font.size": 15, "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "figure.facecolor": "white", "axes.facecolor": "white"})

# name, cv_acc, cv_auc, test_acc, test_prec, test_rec, test_f1, test_auc
R = [("TF-IDF + SVM", .7870, .8337, .7917, 1.0000, .5833, .7368, .9010), ("TF-IDF + LogReg", .7407, .7706, .7500, .8750, .5833, .7000, .9010),
     ("BERT", .7593, .7826, .6250, 1.0000, .2500, .4000, .9167), ("ClinicalBERT", .6389, .7051, .7083, 1.0000, .4167, .5882, .8594),
     ("BiLSTM + GloVe", .6759, .7178, .5625, .6154, .3333, .4324, .6111), ("Linguistic + RF", .6019, .6235, .6250, .7143, .4167, .5263, .7066),
     ("Linguistic + XGBoost", .5926, .5806, .5833, .6667, .3333, .4444, .7431)]


def cm(prec, rec, acc):
    tp = round(rec * 24); fp = round(tp / prec - tp); fn = 24 - tp; tn = 24 - fp
    assert abs((tp + tn) / 48 - acc) < 6e-4, (tp, tn, acc); return tn, fp, fn, tp


def wrap(n): return n.replace(" + ", "\n+ ")


S = sorted(R, key=lambda r: -r[3]); names = [wrap(r[0]) for r in S]; x = np.arange(len(S)); w = .38
fig, ax = plt.subplots(figsize=(15, 7.5))
for i, r in enumerate(S):
    c1, c2 = (BLUE, LBLUE) if i == 0 else (GREY, LGREY)
    for dx, v, c in ((-w / 2, r[3], c1), (w / 2, r[7], c2)):
        ax.bar(i + dx, v, w, color=c, edgecolor=INK, lw=.8); ax.text(i + dx, v + .012, f"{v:.3f}" if dx > 0 else f"{v * 100:.1f}%", ha="center", fontsize=13, color=BLUE if i == 0 else INK, fontweight="bold" if i == 0 else None)
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.08); ax.set_ylabel("Score"); ax.axhline(.5, color=INK, ls=":", lw=1)
ax.set_title("Text models: held-out accuracy and ROC-AUC (48 test subjects)", color=BLUE, fontweight="bold", fontsize=18)
ax.legend(handles=[Patch(fc=BLUE, ec=INK, label="Accuracy (best)"), Patch(fc=LBLUE, ec=INK, label="ROC-AUC (best)"), Patch(fc=GREY, ec=INK, label="Accuracy (others)"), Patch(fc=LGREY, ec=INK, label="ROC-AUC (others)")], ncol=4, loc="upper center", bbox_to_anchor=(.5, -.2), frameon=False, fontsize=13)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "text_model_comparison.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(15, 7.5)); w = .38
for i, r in enumerate(S):
    for dx, v, c in ((-w / 2, r[1], BLUE), (w / 2, r[3], GREY)):
        ax.bar(i + dx, v, w, color=c, edgecolor=INK, lw=.8); ax.text(i + dx, v + .012, f"{v * 100:.1f}%", ha="center", fontsize=13)
    ax.text(i, .035, f"gap\n{(r[3] - r[1]) * 100:+.1f}", ha="center", fontsize=13, color="white", fontweight="bold", bbox=dict(fc=INK, ec="none", pad=2))
ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.0); ax.set_ylabel("Accuracy"); ax.axhline(.5, color=INK, ls=":", lw=1)
ax.set_title("5-fold CV accuracy vs held-out test accuracy", color=BLUE, fontweight="bold", fontsize=18)
ax.legend(handles=[Patch(fc=BLUE, ec=INK, label="5-fold CV (108 subjects)"), Patch(fc=GREY, ec=INK, label="Held-out test (48 subjects)")], ncol=2, loc="upper center", bbox_to_anchor=(.5, -.2), frameon=False, fontsize=13)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); fig.savefig(OUT / "text_cv_vs_test_gap.png", dpi=200); plt.close(fig)

b = S[0]; tn, fp, fn, tp = cm(b[4], b[5], b[3]); M = np.array([[tn, fp], [fn, tp]])
fig, ax = plt.subplots(figsize=(7.5, 7)); ax.imshow(M, cmap="Blues", vmin=0, vmax=24)
for (i, j), v in np.ndenumerate(M): ax.text(j, i, str(v), ha="center", va="center", fontsize=34, fontweight="bold", color="white" if v > 14 else INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Control", "AD"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Control", "AD"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
ax.set_title(f"{b[0]} - held-out test\nAccuracy {b[3] * 100:.2f}%  Precision {b[4]:.2f}  Recall {b[5]:.2f}", color=BLUE, fontweight="bold", fontsize=15)
fig.tight_layout(); fig.savefig(OUT / "text_confusion_best.png", dpi=200); plt.close(fig)

fig, ax = plt.subplots(figsize=(19, 4.6)); ax.axis("off"); ax.set_xlim(0, 18.8); ax.set_ylim(0.4, 4.6)
boxes = ["CHAT\ntranscripts\n156 subjects", "*PAR extraction\n(*INV excluded)\nclean text",
         "Feature\nrepresentation\n5 families:\nTF-IDF, BERT,\nClinicalBERT,\nGloVe+BiLSTM,\nLinguistic (7)",
         "7 model\nconfigurations", "5-fold CV\n(108 train)\n+ held-out test\n(48, once)", "Best on test:\nTF-IDF + SVM\n79.17% acc\nAUC 0.901"]
wd, gap, h = 2.55, 0.6, 2.9
for i, t_ in enumerate(boxes):
    x0 = 0.1 + i * (wd + gap); last = i == len(boxes) - 1
    ax.add_patch(FancyBboxPatch((x0, 2.5 - h / 2), wd, h, boxstyle="square,pad=0", fc="#e8f0fb" if last else "white", ec=BLUE, lw=2.5 if last else 1.8))
    ax.text(x0 + wd / 2, 2.5, t_, ha="center", va="center", fontsize=13.5, color=BLUE if last else INK, fontweight="bold" if last else None)
    if not last: ax.annotate("", xy=(x0 + wd + gap - .03, 2.5), xytext=(x0 + wd + .03, 2.5), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
ax.text(9.2, 4.35, "Text modality pipeline - ADReSS 2020", ha="center", fontsize=18, color=BLUE, fontweight="bold")
fig.savefig(OUT / "text_pipeline.png", dpi=200, bbox_inches="tight"); plt.close(fig)
for r in S: print(r[0], "test CM (TN FP FN TP):", cm(r[4], r[5], r[3]))
