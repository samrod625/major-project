"""ADReSSo 2021 (100 subjects with participant segments): fusion with our audio model vs friend's audio recipe (5 seeds). Source: results/experiments/cross2021_friend_audio.json, results/cross_2021/final.json."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "text"))
from clinicalbert import metrics
R = json.load(open(ROOT / "results/experiments/cross2021_friend_audio.json")); C = json.load(open(ROOT / "results/cross_2021/final.json"))
BAD = {"adrso018", "adrso019", "adrso021", "adrso022", "adrso023"}; ok = np.array([i not in BAD for i in C["ids"]]) & np.array(C["clean"]); y = np.array(C["y"])[ok]
BLUE, GREY, INK = "#1f4e9c", "#9a9a9a", "#111111"
plt.rcParams.update({"font.size": 15, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK})
seeds = [k for k in R if k.startswith("Friend seed")]
groups = [("Audio alone", metrics(y, np.array(C["audio"])[ok])["acc"], [R[s]["audio_alone_2021"]["acc"] for s in seeds]), ("Fusion:\ntext + audio", R["ours"]["Text + Audio"]["acc"], [R[s]["Text + Audio"]["acc"] for s in seeds]),
          ("Fusion:\ntext + audio + MMSE", R["ours"]["Text + Audio + MMSE"]["acc"], [R[s]["Text + Audio + MMSE"]["acc"] for s in seeds])]
fig, ax = plt.subplots(figsize=(15, 7.6)); w = .38
for i, (n, ours, fr) in enumerate(groups):
    fr = np.array(fr); ax.bar(i - w / 2, ours, w, color=BLUE, edgecolor=INK, lw=.8); ax.text(i - w / 2, ours + .012, f"{ours * 100:.1f}%", ha="center", fontsize=14, color=BLUE, fontweight="bold")
    ax.bar(i + w / 2, fr.mean(), w, color=GREY, edgecolor=INK, lw=.8, hatch="//", yerr=[[fr.mean() - fr.min()], [fr.max() - fr.mean()]], capsize=6, ecolor=INK)
    ax.text(i + w / 2, fr.max() + .012, f"{fr.mean() * 100:.1f}%\n({fr.min() * 100:.0f}-{fr.max() * 100:.0f})", ha="center", fontsize=12.5)
ax.set_xticks(range(3)); ax.set_xticklabels([g[0] for g in groups]); ax.set_ylim(.4, 1.08); ax.set_ylabel("Accuracy")
ax.set_title("ADReSSo 2021 (100 subjects, trained on 2020 only): our audio model vs friend's recipe", color=BLUE, fontweight="bold", fontsize=18)
ax.legend(handles=[Patch(fc=BLUE, ec=INK, label="Our audio model"), Patch(fc=GREY, ec=INK, hatch="//", label="Friend's recipe: mean of 5 seeds (bar = min to max)")], loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False, fontsize=13.5)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); OUT = ROOT / "figures"; fig.savefig(OUT / "fusion_cross2021_our_vs_friend_audio.png", dpi=200); plt.close(fig)
Image.open(OUT / "fusion_cross2021_our_vs_friend_audio.png").convert("RGB").save(OUT / "fusion_cross2021_our_vs_friend_audio.jpg", quality=95, dpi=(200, 200))
for n, o, f in groups: print(n.replace("\n", " "), "ours", round(o, 3), "friend mean", round(float(np.mean(f)), 3))
