"""Cross-dataset (ADReSSo 2021) figures from results/cross_2021/{final,significance,with_mmse}.json, results/fusion/{final,branch_preds}.json."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]; OUT = ROOT / "figures"; sys.path.insert(0, str(ROOT / "text"))
from clinicalbert import metrics
BLUE, GREY, LBLUE, INK = "#1f4e9c", "#9a9a9a", "#e8f0fb", "#111111"
plt.rcParams.update({"font.size": 15, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": INK, "figure.facecolor": "white", "axes.facecolor": "white"})
C = json.load(open(ROOT / "results/cross_2021/final.json")); S = json.load(open(ROOT / "results/cross_2021/significance.json")); W = json.load(open(ROOT / "results/cross_2021/with_mmse.json"))["metrics"]
M21 = C["metrics"]; F20 = json.load(open(ROOT / "results/fusion/final.json")); P = json.load(open(ROOT / "results/fusion/branch_preds.json")); yt = np.array(P["yt"])
TXT, AUD, LATE, FUS = "clean_105 | Text (ClinicalBERT, Whisper text)", "clean_105 | Audio (wav2vec2 attention)", "clean_105 | Late fusion (mean prob)", "clean_105 | Fusion Transformer"
CLI, LATE3, FUS3 = "Clinical (age, gender, MMSE)", "Late fusion text + audio + MMSE", "Fusion Transformer text + audio + MMSE"


def save(fig, name, **kw):
    fig.savefig(OUT / f"{name}.png", dpi=200, **kw); plt.close(fig); Image.open(OUT / f"{name}.png").convert("RGB").save(OUT / f"{name}.jpg", quality=95, dpi=(200, 200))


def box(ax, x, y, w, h, t, hl=False, fs=13.5, dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="square,pad=0", fc=LBLUE if hl else "white", ec=BLUE, lw=2.6 if hl else 1.8, ls="--" if dashed else "-"))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=BLUE if hl else INK, fontweight="bold" if hl else None)


def arrow(ax, x1, y1, x2, y2, dashed=False): ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=INK, lw=2, ls="--" if dashed else "-"))


# 1 pipeline
fig, ax = plt.subplots(figsize=(21, 10.4)); ax.axis("off"); ax.set_xlim(0, 21); ax.set_ylim(0, 11.2)
box(ax, .2, 4.1, 3.4, 2.4, "ADReSSo 2021\n166 labelled subjects\n(61 also in 2020:\nexcluded, 105 scored)")
lanes = [(7.6, ["Whisper-small.en\n(participant speech)", "Transcript", "ClinicalBERT\n(trained on 2020,\n5 seeds)"], False), (4.1, ["Participant audio\nwav2vec2-base L5", "Frame features", "Attention model\n(trained on 2020,\n5 seeds)"], False),
         (.6, ["Metadata file\ndx-mmse.csv", "Age, gender,\nMMSE", "Clinical model\n(trained on 2020,\n5 seeds)"], True)]
for y0, labs, dash in lanes:
    for i, t in enumerate(labs):
        x0 = 4.6 + i * 3.2; box(ax, x0, y0, 2.7, 1.9, t, dashed=dash)
        if i < 2: arrow(ax, x0 + 2.7, y0 + .95, x0 + 3.2, y0 + .95, dash)
    box(ax, 14.0, y0 + .3, 1.9, 1.3, "Logit", fs=13, dashed=dash); arrow(ax, 4.6 + 2 * 3.2 + 2.7, y0 + .95, 14.0, y0 + .95, dash)
    arrow(ax, 3.6, 5.3, 4.6, y0 + .95, dash); arrow(ax, 15.9, y0 + .95, 16.8, 5.3, dash)
box(ax, 16.8, 4.1, 4.0, 2.4, "Fusion Transformer\n(trained on 2020,\nfrozen)\n-> AD probability", hl=True, fs=14)
ax.text(10.5, 10.9, "ADReSSo 2021 cross-dataset pipeline: every model trained on 2020 only, no re-training", ha="center", fontsize=17, color=BLUE, fontweight="bold")
ax.text(10.5, 10.3,"Solid lanes = speech and text only. Dashed lane = clinical branch, used only in the + MMSE variant.", ha="center", fontsize=13.5)
save(fig, "fusion_cross2021_pipeline", bbox_inches="tight")

# 2 all results
groups = [("Text", M21[TXT], 0, False), ("Audio", M21[AUD], 1, False), ("Late\nfusion", M21[LATE], 2, False), ("Fusion\nTransformer", M21[FUS], 3, True),
          ("Clinical\n(MMSE)", W[CLI], 4.9, False), ("Late fusion\n+ MMSE", W[LATE3], 5.9, False), ("Fusion Transf.\n+ MMSE", W[FUS3], 6.9, True)]
fig, ax = plt.subplots(figsize=(18, 8)); w = .38
for n, m, x, hl in groups:
    lo, hi = m["acc_ci95"]
    ax.bar(x - w / 2, m["acc"], w, color=BLUE if hl else GREY, edgecolor=INK, lw=.8, yerr=[[m["acc"] - lo], [hi - m["acc"]]], capsize=5, ecolor=INK)
    ax.text(x - w / 2, min(hi, .995) + .012, f"{m['acc'] * 100:.1f}%", ha="center", fontsize=13, color=BLUE if hl else INK, fontweight="bold" if hl else None)
    ax.bar(x + w / 2, m["auc"], w, color="#8fb0e3" if hl else "#cfcfcf", edgecolor=INK, lw=.8); ax.text(x + w / 2, m["auc"] + .012, f"{m['auc']:.3f}", ha="center", fontsize=13)
ax.set_xticks([g[2] for g in groups]); ax.set_xticklabels([g[0] for g in groups], fontsize=13); ax.set_ylim(.4, 1.1); ax.set_yticks([.4, .5, .6, .7, .8, .9, 1.0]); ax.set_ylabel("Score")
ax.text(1.5, 1.065, "Speech and text only", ha="center", fontsize=15, color=BLUE, fontweight="bold"); ax.text(5.9, 1.065, "With MMSE (clinical branch)", ha="center", fontsize=15, color=BLUE, fontweight="bold")
ax.set_title("ADReSSo 2021 (105 subjects): models trained on 2020 only", color=BLUE, fontweight="bold", fontsize=19, pad=28)
ax.legend(handles=[Patch(fc=GREY, ec=INK, label="Accuracy (bar = 95% bootstrap CI)"), Patch(fc="#cfcfcf", ec=INK, label="ROC-AUC")], loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False, fontsize=13)
for s in ("top", "right"): ax.spines[s].set_visible(False)
fig.tight_layout(); save(fig, "fusion_cross2021_all")

# 3 2020 vs 2021
R20 = {"Text": (metrics(yt, np.array(P["test"]["text"])), M21[TXT]), "Audio": (metrics(yt, np.array(P["test"]["audio"])), M21[AUD]), "Clinical\n(MMSE)": (metrics(yt, np.array(P["test"]["clinical"])), W[CLI]),
       "Fusion\ntext + audio": (F20["Text + Audio"]["Fusion Transformer"]["test"], M21[FUS]), "Fusion\n+ MMSE": (F20["Text + Audio + Clinical(MMSE)"]["Fusion Transformer"]["test"], W[FUS3])}
fig, axs = plt.subplots(1, 2, figsize=(20, 7.8), sharey=True); w = .38
for ax, key, ttl in ((axs[0], "acc", "Accuracy"), (axs[1], "auc", "ROC-AUC")):
    for i, (n, (a, b)) in enumerate(R20.items()):
        for dx, v, c in ((-w / 2, a[key], BLUE), (w / 2, b[key], GREY)):
            ax.bar(i + dx, v, w, color=c, edgecolor=INK, lw=.8); ax.text(i + dx, v + .01, f"{v * 100:.1f}" if key == "acc" else f"{v:.3f}", ha="center", fontsize=12.5)
    ax.set_xticks(range(5)); ax.set_xticklabels(list(R20), fontsize=13); ax.set_ylim(.5, 1.02); ax.set_title(ttl, color=BLUE, fontweight="bold", fontsize=17)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
axs[0].set_ylabel("Score (accuracy in %)"); fig.suptitle("Trained on 2020: held-out 2020 test vs ADReSSo 2021", color=BLUE, fontweight="bold", fontsize=20)
fig.legend(handles=[Patch(fc=BLUE, ec=INK, label="ADReSS 2020 test (48 subjects, manual transcripts)"), Patch(fc=GREY, ec=INK, label="ADReSSo 2021 (105 subjects, Whisper transcripts)")], loc="lower center", ncol=2, frameon=False, fontsize=14)
fig.tight_layout(rect=(0, .07, 1, .94)); save(fig, "fusion_2020_vs_2021")

# 4 confusion matrices
fig, axs = plt.subplots(1, 2, figsize=(14, 6.6))
for ax, ttl, cmv, m in ((axs[0], "Fusion: text + audio", S["fusion_confusion_TN_FP_FN_TP"], M21[FUS]), (axs[1], "Fusion: text + audio + MMSE", W[FUS3]["confusion_TN_FP_FN_TP"], W[FUS3])):
    tn, fp, fn, tp = cmv; Mx = np.array([[tn, fp], [fn, tp]]); ax.imshow(Mx, cmap="Blues", vmin=0, vmax=57)
    for (i, j), v in np.ndenumerate(Mx): ax.text(j, i, str(v), ha="center", va="center", fontsize=32, fontweight="bold", color="white" if v > 30 else INK)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Control", "AD"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["Control", "AD"]); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"{ttl}\nacc {m['acc'] * 100:.1f}%  prec {m['prec']:.2f}  recall {m['rec']:.2f}", color=BLUE, fontweight="bold", fontsize=14.5)
fig.suptitle("ADReSSo 2021 (105 subjects): confusion matrices", color=BLUE, fontweight="bold", fontsize=18); fig.tight_layout(rect=(0, 0, 1, .94)); save(fig, "fusion_cross2021_confusion")
print("ok")
