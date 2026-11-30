"""Our audio model vs the friend's Exp 9 audio model (saved test predictions) on ADReSS 2020 test: alone and in late fusion (average of probabilities)."""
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
BLUE, GREY, INK = "#1f4e9c", "#9a9a9a", "#111111"
plt.rcParams.update({"font.size": 15, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK})
P = json.load(open(ROOT / "results/fusion/branch_preds.json")); F = json.load(open(ROOT / "results/experiments/friend_audio_test_preds.json"))["friend_p"]
ids = P["test_ids"]; yt = np.array(P["yt"]); pt, pa, pc = (np.array(P["test"][k]) for k in ("text", "audio", "clinical")); pf = np.array([F[i] for i in ids])
sets = [("Audio alone", pa, pf), ("Late fusion\ntext + audio", (pt + pa) / 2, (pt + pf) / 2), ("Late fusion\ntext + audio + MMSE", (pt + pa + pc) / 3, (pt + pf + pc) / 3)]
fig, axs = plt.subplots(1, 2, figsize=(18, 7.8), sharey=True); w = .38
for ax, key, ttl in ((axs[0], "acc", "Accuracy"), (axs[1], "auc", "ROC-AUC")):
    for i, (n, a, b) in enumerate(sets):
        for dx, p, c, h in ((-w / 2, a, BLUE, None), (w / 2, b, GREY, "//")):
            v = metrics(yt, p)[key]; ax.bar(i + dx, v, w, color=c, edgecolor=INK, lw=.8, hatch=h); ax.text(i + dx, v + .01, f"{v * 100:.1f}%" if key == "acc" else f"{v:.3f}", ha="center", fontsize=13.5)
    ax.set_xticks(range(3)); ax.set_xticklabels([s[0] for s in sets], fontsize=13); ax.set_ylim(.5, 1.03); ax.set_title(ttl, color=BLUE, fontweight="bold", fontsize=17)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Score")
fig.suptitle("Audio branch: our model vs friend's Exp 9 model (ADReSS 2020 test, 48 subjects)", color=BLUE, fontweight="bold", fontsize=19)
fig.legend(handles=[Patch(fc=BLUE, ec=INK, label="Our audio model (wav2vec2 L5, whole recording, 5 seeds)"), Patch(fc=GREY, ec=INK, hatch="//", label="Friend's Exp 9 model (per-chunk attention; saved predictions, one run)")], loc="lower center", bbox_to_anchor=(.5, .045), ncol=1, frameon=False, fontsize=13.5)
fig.text(.5, .005, "Late fusion = average of branch probabilities (text = ClinicalBERT, MMSE = clinical branch). The fusion Transformer was not run with the friend's model (no out-of-fold predictions).", ha="center", fontsize=11.5)
fig.tight_layout(rect=(0, .15, 1, .94)); OUT = ROOT / "figures"; fig.savefig(OUT / "audio_ours_vs_friend.png", dpi=200); plt.close(fig)
Image.open(OUT / "audio_ours_vs_friend.png").convert("RGB").save(OUT / "audio_ours_vs_friend.jpg", quality=95, dpi=(200, 200))
