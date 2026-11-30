"""Fusion Transformer with our audio model vs the friend's Exp 9 audio recipe (5 seeds). Source: results/experiments/fusion_with_friend_audio.json."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; R = json.load(open(ROOT / "results/experiments/fusion_with_friend_audio.json"))
BLUE, GREY, INK = "#1f4e9c", "#9a9a9a", "#111111"
plt.rcParams.update({"font.size": 15, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK})
seeds = [k for k in R if k.startswith("Friend recipe, seed")]; combos = [("Text + Audio", "Text + audio"), ("Text + Audio + MMSE", "Text + audio + MMSE")]
fig, axs = plt.subplots(1, 2, figsize=(17, 7.6), sharey=True); w = .38
for ax, (src, ttl) in zip(axs, (("cv", "5x3 cross-validation (108 subjects)"), ("test", "Held-out test (48 subjects)"))):
    for i, (ck, _) in enumerate(combos):
        ours = R["Our audio model"][ck][src]["acc"]; fr = np.array([R[s][ck][src]["acc"] for s in seeds])
        ax.bar(i - w / 2, ours, w, color=BLUE, edgecolor=INK, lw=.8); ax.text(i - w / 2, ours + .012, f"{ours * 100:.1f}%", ha="center", fontsize=13.5, color=BLUE, fontweight="bold")
        ax.bar(i + w / 2, fr.mean(), w, color=GREY, edgecolor=INK, lw=.8, hatch="//", yerr=[[fr.mean() - fr.min()], [fr.max() - fr.mean()]], capsize=6, ecolor=INK)
        ax.text(i + w / 2, fr.max() + .012, f"{fr.mean() * 100:.1f}%\n({fr.min() * 100:.0f}-{fr.max() * 100:.0f})", ha="center", fontsize=12.5)
    ax.set_xticks(range(2)); ax.set_xticklabels([t for _, t in combos]); ax.set_ylim(.6, 1.04); ax.set_title(ttl, color=BLUE, fontweight="bold", fontsize=17)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Fusion Transformer accuracy")
fig.suptitle("Fusion Transformer: our audio model vs friend's audio recipe", color=BLUE, fontweight="bold", fontsize=20)
fig.legend(handles=[Patch(fc=BLUE, ec=INK, label="Our audio model"), Patch(fc=GREY, ec=INK, hatch="//", label="Friend's recipe: mean of 5 seeds (bar = min to max)")], loc="lower center", ncol=2, frameon=False, fontsize=14)
fig.tight_layout(rect=(0, .07, 1, .94)); OUT = ROOT / "figures"; fig.savefig(OUT / "fusion_our_vs_friend_audio.png", dpi=200); plt.close(fig)
Image.open(OUT / "fusion_our_vs_friend_audio.png").convert("RGB").save(OUT / "fusion_our_vs_friend_audio.jpg", quality=95, dpi=(200, 200))
for ck, _ in combos:
    for src in ("cv", "test"): print(ck, src, "ours", round(R["Our audio model"][ck][src]["acc"], 3), "friend mean", round(float(np.mean([R[s][ck][src]["acc"] for s in seeds])), 3))
