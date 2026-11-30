# Fusion Transformer after Cross-Dataset Validation on ADReSSo 2021 (3 slides)

## Slide 1: Cross-Dataset Setup - Applying the 2020 Fusion Model to ADReSSo 2021
**Details**
- Goal: test whether the models trained on ADReSS 2020 still work on a different dataset, with no re-training and no tuning on the new data.
- Data: ADReSSo 2021 diagnosis training set, 166 labelled recordings (87 AD / 79 control). It is audio only, so there are no manual transcripts.
- Overlap: 61 of the 166 are the same recordings as 2020 subjects (found by matching their Whisper transcripts). The models have seen those, so they are excluded and we score the remaining 105 (48 control / 57 AD).
- Everything is frozen from 2020: ClinicalBERT (5 seeds), audio attention model (5 seeds), clinical model (5 seeds) and the fusion Transformer (trained on 2020 out-of-fold logits).
- What changes per branch: **text** comes from Whisper-small.en speech recognition instead of manual transcripts; **audio** uses the same wav2vec2 layer-5 extraction on the 2021 participant segments; **clinical** uses age, gender and MMSE from `dx-mmse.csv`.
- Two variants are scored: speech and text only (text + audio), and with the clinical branch (text + audio + MMSE).
- Metrics: accuracy with a 95% bootstrap interval (1,000 resamples), precision, recall, specificity, F1 and ROC-AUC, at threshold 0.5.

**Diagram (cross-dataset pipeline)**

![ADReSSo 2021 pipeline](figures/fusion_cross2021_pipeline.jpg)

---PAGEBREAK---

## Slide 2: Cross-Dataset Results on 105 Unseen Subjects
**Details** (models trained on 2020 only; threshold 0.5)

| Model | Accuracy (95% CI) | Prec | Recall | Spec | F1 | AUC |
|---|---|---|---|---|---|---|
| Text (ClinicalBERT, Whisper text) | 66.7% (58-75) | 0.720 | 0.632 | 0.708 | 0.673 | 0.777 |
| Audio (wav2vec2 attention) | 68.6% (60-77) | 0.800 | 0.561 | 0.833 | 0.660 | 0.727 |
| Late fusion (text + audio) | 68.6% (60-77) | 0.833 | 0.526 | 0.875 | 0.645 | 0.807 |
| **Fusion Transformer (text + audio)** | **80.0% (72-88)** | 0.909 | 0.702 | 0.917 | 0.792 | 0.827 |
| Clinical (age, gender, MMSE) | 96.2% (92-99) | 0.965 | 0.965 | 0.958 | 0.965 | 0.991 |
| Late fusion (text + audio + MMSE) | 89.5% (83-95) | 1.000 | 0.807 | 1.000 | 0.893 | 0.966 |
| **Fusion Transformer (text + audio + MMSE)** | **96.2% (92-99)** | 0.982 | 0.947 | 0.979 | 0.964 | 0.980 |

- Speech and text only: the fusion Transformer reaches 80.0%, +13.3 points over text and +11.4 over audio.
- Confusion matrices: text + audio 44 TN, 4 FP, 17 FN, 40 TP; text + audio + MMSE 47 TN, 1 FP, 3 FN, 54 TP.

**Diagrams (all models; confusion matrices)**

![All models on ADReSSo 2021](figures/fusion_cross2021_all.jpg)

![Confusion matrices](figures/fusion_cross2021_confusion.jpg)

---PAGEBREAK---

## Slide 3: 2020 vs 2021 - What Generalised and What Did Not
**Details**
- The fused model held up: text + audio fusion scored 79.2% on the 2020 test set and 80.0% on 2021 (AUC 0.892 to 0.827), with no re-training.
- The text branch dropped from 85.4% to 66.7% (AUC 0.920 to 0.777), most likely because Whisper transcripts are noisier than manual ones. The audio branch stayed about the same (66.7% to 68.6%).
- Is the fusion gain real? Paired bootstrap on the 105 subjects: fusion minus text +13.3 points (95% CI +4.8 to +22.9), minus audio +11.4 (+3.8 to +19.0), minus late fusion +11.4 (+5.7 to +18.1). In AUC the gain over audio is clear (+0.100, CI +0.011 to +0.186) but over text (+0.050) and late fusion (+0.020) the interval includes zero.
- Why it beats averaging in accuracy: mostly the decision threshold. Averaged probabilities lean towards Control on 2021 (recall 0.53). As a diagnostic, late fusion at its best possible threshold would reach 79.0% against 81.0% for the fusion model; this is not a result, only an explanation.
- With MMSE the fusion scores 96.2%, but MMSE alone also scores 96.2% (AUC 0.991), so fusion adds nothing over MMSE on 2021 either. MMSE is flagged as near-leakage, so the speech and text result (80.0%) is the honest generalisation number.
- Caveats: 105 subjects give wide intervals (80.0% could be 72-88%); the 2021 text is machine-transcribed; scoring all 166 would be inflated (84.3%) because 61 recordings were seen in training.

**Diagram (2020 test vs 2021)**

![2020 vs 2021](figures/fusion_2020_vs_2021.jpg)
