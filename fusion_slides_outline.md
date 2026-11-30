# Fusion Transformer - slide outline (ADReSS 2020, final models)

All numbers come from saved files: `results/fusion/final.json`, `results/fusion/branch_preds.json`, `results/cross_2021/final.json`, and the architecture from `fusion/fusion_transformer.py`. Figures are in `figures/` (PNG and JPEG).

## Slide 1 - Multimodal Fusion: Combining Text, Audio and Clinical Signals
- Goal: one AD-vs-control decision from three final branch models.
- Branches: ClinicalBERT (transcripts), wav2vec2 + attention pooling (speech), age / gender / MMSE Transformer (clinical).
- Fusion: a small Transformer that reads one token per branch.

## Slide 2 - The Three Final Branch Models Feeding the Fusion
| Branch | Model | Out-of-fold acc (108) | OOF AUC | Test acc (48) | Test AUC |
|---|---|---|---|---|---|
| Text | Bio_ClinicalBERT, 5 seeds | 78.7% | 0.863 | 85.4% | 0.920 |
| Audio | wav2vec2-base L5 + attention pooling, 5 seeds | 74.1% | 0.805 | 66.7% | 0.767 |
| Clinical | feature-token Transformer (age, gender, MMSE) | 93.5% | 0.989 | 89.6% | 0.978 |

Note: the clinical branch is almost entirely MMSE (age and gender carry no signal); the Phase 3 report flags MMSE as near-leakage.

## Slide 3 - Fusion Transformer Architecture   (figure: `fusion_architecture`)
- Each branch outputs a probability; it is converted to a logit and divided by 3.
- Each logit becomes one token: Linear(1 to 32) plus a learned modality embedding.
- A learned [CLS] token is added; a 2-layer Transformer encoder (4 heads, width 32, FFN 64, pre-norm, dropout 0.1) mixes the tokens.
- CLS output goes through LayerNorm and a linear layer to give the AD probability.
- Modality dropout 0.25 during training: a branch is randomly hidden so the model learns to cope without it.
- 17,345 trainable parameters (text + audio); 17,377 with the clinical branch.

## Slide 4 - Training Protocol: Leakage-Free Stacking   (figure: `fusion_protocol`)
- Branch models were trained on all 108 training subjects, so their predictions on those subjects would be overconfident.
- Fix: for each of 5 folds (seed 42) each branch is re-trained without the held-out fold; its out-of-fold logits train the fusion model.
- Fusion training: AdamW, lr 3e-3, weight decay 0.01, 250 epochs, binary cross-entropy; final test prediction averages 5 seeds.
- Evaluation: 5x3 cross-validation on the out-of-fold logits, then the 48 test subjects scored once with the final branch models.

## Slide 5 - Results: Cross-Validation and Held-Out Test   (figure: `fusion_results_comparison`)
Fusion Transformer:
| Inputs | CV acc | CV AUC | Test acc | Test prec | Test recall | Test F1 | Test AUC |
|---|---|---|---|---|---|---|---|
| Text + audio | 80.3% | 0.885 | 79.2% | 0.818 | 0.750 | 0.783 | 0.892 |
| Text + audio + MMSE | 96.9% | 0.980 | 91.7% | 0.955 | 0.875 | 0.913 | 0.972 |
| Text + MMSE | 97.2% | 0.986 | 91.7% | 0.955 | 0.875 | 0.913 | 0.983 |
| Audio + MMSE | 96.3% | 0.978 | 91.7% | 0.955 | 0.875 | 0.913 | 0.955 |

Late fusion (average of probabilities) for comparison - test acc: text + audio 77.1%, + MMSE 91.7%, text + MMSE 89.6%, audio + MMSE 85.4%.
CV accuracy spread across the 15 folds: about 8 points (text + audio), about 4 points (with MMSE).

## Slide 6 - What Each Modality Adds   (figure: `fusion_branches_vs_fusion`)
- With MMSE the fusion reaches 91.7% on test, inside the project goal of 88-92%.
- Without MMSE, fusion (79.2%) is below the text branch alone (85.4%) on test; in cross-validation it is slightly above text alone (80.3% vs 78.7%).
- Audio adds nothing once MMSE is present (text + MMSE and audio + MMSE both 91.7%).

## Slide 7 - ROC Analysis on the Test Subjects   (figure: `fusion_roc_curves`)
- AUC on 48 test subjects: text 0.920, audio 0.767, clinical 0.978, fusion text + audio 0.892, fusion text + audio + MMSE 0.972.

## Slide 8 - Error Analysis: Confusion Matrices   (figure: `fusion_confusion`)
- Text + audio: 20 TN, 4 FP, 6 FN, 18 TP (accuracy 79.2%).
- Text + audio + MMSE: 23 TN, 1 FP, 3 FN, 21 TP (accuracy 91.7%).
- One subject is 2.1 points on a 48-subject test set.

## Slide 9 - Cross-Dataset Check on ADReSSo 2021   (figure: `fusion_cross2021`)
Models trained on 2020 only, no re-training; Whisper transcripts and audio; 105 subjects that do not overlap with 2020 (speech and text only; MMSE scores exist for 2021 and were evaluated separately: fusion with MMSE 96.2%, MMSE alone 96.2%):
| Model | Accuracy (95% CI) | AUC |
|---|---|---|
| Text | 66.7% (58-75) | 0.777 |
| Audio | 68.6% (60-77) | 0.727 |
| Late fusion | 68.6% (60-77) | 0.807 |
| Fusion Transformer | 80.0% (72-88) | 0.827 |
Fusion Transformer detail: precision 0.909, recall 0.702, specificity 0.917, F1 0.792. Part of the gain over averaging is threshold re-calibration; the confidence intervals overlap.

## Slide 10 - Limitations and Honest Interpretation
- The test set has 48 subjects; differences of 1-2 subjects are noise.
- MMSE drives the best result; treat 91.7% with the near-leakage caveat.
- The audio branch is weak (about 67-71%); the 83.33% reported for Exp 9 did not reproduce.
- Fusion beats plain averaging mostly in cross-validation; on test the two are equal for text + audio + MMSE.

## Slide 11 - Conclusion and Next Steps
- A 17k-parameter Transformer fuses text, audio and clinical branches without data leakage.
- Best reliable multimodal result without MMSE: 79.2% test, 80.0% on 2021.
- Next: improve the audio branch, test on more data, report intervals with every number.
