"""Figure: ClinicalBERT vs TF-IDF + SVM as the text branch. Values: results/experiments/tfidf_vs_clinicalbert.json."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; R = json.load(open(ROOT / "results/experiments/tfidf_vs_clinicalbert.json"))
BLUE, GREY, INK = "#1f4e9c", "#9a9a9a", "#111111"
plt.rcParams.update({"font.size": 15, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK})
CB, TF = "ClinicalBERT", "TF-IDF + SVM"; F = lambda n: R["fusion"][f"Text + Audio | {n}"]; B = lambda n: R["branch"][n]
panels = [("2020 cross-validation\n(108 subjects)", [("Text branch\nAUC", lambda n: B(n)["oof"]["auc"]), ("Fusion\nAUC", lambda n: F(n)["cv"]["auc"]), ("Fusion\naccuracy", lambda n: F(n)["cv"]["acc"])]),
          ("2020 held-out test\n(48 subjects)", [("Text branch\naccuracy", lambda n: B(n)["test"]["acc"]), ("Fusion\naccuracy", lambda n: F(n)["test"]["acc"]), ("Fusion\nAUC", lambda n: F(n)["test"]["auc"])]),
          ("ADReSSo 2021, Whisper (ASR) text\n(105 subjects, trained on 2020 only)", [("Text branch\naccuracy", lambda n: B(n)["whisper2021_clean105"]["acc"]), ("Text branch\nAUC", lambda n: B(n)["whisper2021_clean105"]["auc"]),
                                                                       ("Fusion\naccuracy", lambda n: F(n)["whisper2021_clean105"]["acc"]), ("Fusion\nAUC", lambda n: F(n)["whisper2021_clean105"]["auc"])])]
fig, axs = plt.subplots(1, 3, figsize=(21, 8), gridspec_kw=dict(width_ratios=[3, 3, 4]), sharey=True)
for ax, (title, items) in zip(axs, panels):
    for i, (lab, fn) in enumerate(items):
        for dx, n, c in ((-.2, CB, BLUE), (.2, TF, GREY)):
            v = fn(n); ax.bar(i + dx, v, .38, color=c, edgecolor=INK, lw=.8); ax.text(i + dx, v + .012, f"{v:.3f}", ha="center", fontsize=13, color=BLUE if n == CB else INK, fontweight="bold" if n == CB else None)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([l for l, _ in items], fontsize=13); ax.set_ylim(.4, 1.0); ax.set_title(title, color=BLUE, fontweight="bold", fontsize=15)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Score")
fig.suptitle("ClinicalBERT vs TF-IDF + SVM as the text branch (same folds, same fusion Transformer)", color=BLUE, fontweight="bold", fontsize=20, y=.99)
fig.legend(handles=[Patch(fc=BLUE, ec=INK, label="Fine-tuned ClinicalBERT (5 seeds)"), Patch(fc=GREY, ec=INK, label="TF-IDF + linear SVM")], loc="lower center", ncol=2, frameon=False, fontsize=15, bbox_to_anchor=(.5, .06))
fig.text(.5, .015, "Fusion = text + audio. Test set is 48 subjects (one subject = 2.1 points); y-axis starts at 0.4.", ha="center", fontsize=13)
fig.tight_layout(rect=(0, .1, 1, .95)); OUTD = ROOT / "figures"; fig.savefig(OUTD / "why_clinicalbert.png", dpi=200); plt.close(fig)
Image.open(OUTD / "why_clinicalbert.png").convert("RGB").save(OUTD / "why_clinicalbert.jpg", quality=95, dpi=(200, 200))
