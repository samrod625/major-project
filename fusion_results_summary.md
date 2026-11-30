# Fusion Transformer - final model details (ADReSS 2020, checked on ADReSSo 2021)

All numbers are read from saved files: `results/fusion/final.json`, `results/fusion/branch_preds.json`, `results/cross_2021/final.json`, and the branch result files. Test = the 48 held-out ADReSS 2020 subjects, scored once. Threshold 0.5.

## 1. What the model is
A small Transformer that fuses the outputs of the three trained branch models. It does not look at raw text, audio or clinical data; it reads one number (a logit) per branch.

| Part | Setting |
|---|---|
| Inputs | logit of the text branch (fine-tuned Bio_ClinicalBERT), audio branch (wav2vec2 layer 5 + attention pooling), clinical branch (age, gender, MMSE Transformer) |
| Tokens | a learned [CLS] token + one token per modality: Linear(1 to 32) of logit/3, plus a learned modality embedding |
| Modality dropout | 0.25 during training (a branch is hidden at random, at least one is kept), so the model learns to cope with a missing modality |
| Encoder | 2 Transformer layers, 4 heads, width 32, feed-forward 64, pre-LayerNorm, dropout 0.1 |
| Output | [CLS] vector, LayerNorm, Linear to 1, sigmoid = AD probability |
| Size | 17,377 parameters (3 modalities), 17,345 (2 modalities) |
| Optimiser | AdamW, lr 3e-3, weight decay 1e-2, 250 full-batch epochs, binary cross-entropy |
| Baseline | late fusion = mean of the branch probabilities (no training) |

## 2. Training protocol (no leakage)
- The final branch models saw all 108 training labels, so the fusion model is NOT trained on their in-sample outputs. It is trained on **out-of-fold** branch logits: 5 folds on the 108 train subjects, each branch re-fit without the held-out fold (3 seeds per fold).
- Test inputs come from the final saved branch models (5 seeds each).
- CV score = mean over 5x3 repeated stratified folds (`random_state=42`, one seed per fold). The CV standard deviation is not saved in the result file.
- Test prediction = mean of 5 fusion seeds (1-5).

## 3. Branch inputs

| Branch | Out-of-fold acc | OOF AUC | Test acc | Test AUC |
|---|---|---|---|---|
| Text (ClinicalBERT) | 78.7% | 0.863 | 85.4% | 0.920 |
| Audio (wav2vec2 attention) | 74.1% | 0.805 | 66.7% | 0.767 |
| Clinical (age, gender, MMSE) | 93.5% | 0.989 | 89.6% | 0.978 |

## 4. Fusion results - held-out test (48 subjects)

| Inputs | Method | CV acc | CV AUC | Test acc (95% CI) | Prec | Recall | Spec | F1 | AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Text + Audio | Late fusion (mean prob) | 80.5% | 0.879 | 77.1% (65-88%) | 0.783 | 0.750 | 0.792 | 0.766 | 0.880 | 19 | 5 | 6 | 18 |
| Text + Audio | Fusion Transformer | 80.3% | 0.885 | 79.2% (67-90%) | 0.818 | 0.750 | 0.833 | 0.783 | 0.892 | 20 | 4 | 6 | 18 |
| Text + Audio + Clinical(MMSE) | Late fusion (mean prob) | 90.7% | 0.966 | 91.7% (83-98%) | 1.000 | 0.833 | 1.000 | 0.909 | 0.969 | 24 | 0 | 4 | 20 |
| Text + Audio + Clinical(MMSE) | Fusion Transformer | 96.9% | 0.980 | 91.7% (83-98%) | 0.955 | 0.875 | 0.958 | 0.913 | 0.972 | 23 | 1 | 3 | 21 |
| Text + Clinical(MMSE) | Late fusion (mean prob) | 95.3% | 0.968 | 89.6% (81-98%) | 0.913 | 0.875 | 0.917 | 0.894 | 0.979 | 22 | 2 | 3 | 21 |
| Text + Clinical(MMSE) | Fusion Transformer | 97.2% | 0.986 | 91.7% (83-98%) | 0.955 | 0.875 | 0.958 | 0.913 | 0.983 | 23 | 1 | 3 | 21 |
| Audio + Clinical(MMSE) | Late fusion (mean prob) | 92.6% | 0.977 | 85.4% (75-96%) | 0.815 | 0.917 | 0.792 | 0.863 | 0.962 | 19 | 5 | 2 | 22 |
| Audio + Clinical(MMSE) | Fusion Transformer | 96.3% | 0.978 | 91.7% (83-98%) | 0.955 | 0.875 | 0.958 | 0.913 | 0.955 | 23 | 1 | 3 | 21 |

(Test metrics are recomputed here from the saved test probabilities at threshold 0.5; they match `results/fusion/final.json`.)

## 5. Cross-dataset: ADReSSo 2021 (audio only, no MMSE)
Models trained on 2020 only; fusion fitted on the 2020 out-of-fold text + audio logits and applied unchanged. Text = ClinicalBERT on Whisper transcripts. Scored on the 105 subjects that are not in ADReSS 2020 (61 of the 166 labelled 2021 subjects are the same recordings as 2020 subjects).

| Model | Accuracy (95% CI) | Precision | Recall | Specificity | F1 | AUC |
|---|---|---|---|---|---|---|
| Text | 66.7% (58-75%) | 0.720 | 0.632 | 0.708 | 0.673 | 0.777 |
| Audio | 68.6% (60-77%) | 0.800 | 0.561 | 0.833 | 0.660 | 0.727 |
| Late fusion | 68.6% (60-77%) | 0.833 | 0.526 | 0.875 | 0.645 | 0.807 |
| Fusion Transformer | 80.0% (72-88%) | 0.909 | 0.702 | 0.917 | 0.792 | 0.827 |

## 6. How to read these results (caveats)
- **Without MMSE, fusion does not beat the best branch on test.** Text + audio: 79.2% against text alone 85.4% (cross-validation 80.3% against 78.7%, so a small gain there).
- **The 91.7% needs MMSE.** MMSE alone already gives 89.6% on test; adding text and/or audio gives 91.7%. Audio adds nothing on top of MMSE (text + MMSE and audio + MMSE are also 91.7%). The Phase 3 report flags MMSE as potential leakage.
- **One test subject is 2.1 points.** Differences of 1-2 subjects (for example 89.6% against 91.7%) are noise; see the confidence intervals.
- **2021:** the fusion Transformer's 80.0% against 68.6% for late fusion is partly threshold recalibration (it is fitted on 2020 outputs); the AUC gain is smaller (0.827 against 0.807). Confidence intervals overlap.

## 7. Files
- Code: `fusion/fusion_transformer.py` (branch predictions + fusion), `cross_dataset_2021/evaluate_all.py` (2021).
- Results: `results/fusion/final.json`, `results/fusion/branch_preds.json`, `results/cross_2021/final.json`.
- Figures: `figures/fusion_architecture`, `fusion_comparison`, `fusion_roc`, `fusion_confusion`, `fusion_cross2021` (.png and .jpg); script `reports/make_fusion_report.py`.
- Seeds: CV `random_state=42`; fusion test seeds 1-5; branch seeds 1-5. Libraries: torch 2.11.0+cu128, numpy 2.5.4, scikit-learn 1.9.1, matplotlib 3.11.2.
