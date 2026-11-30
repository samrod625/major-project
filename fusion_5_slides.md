# How We Built the Fusion Transformer - ADReSS 2020 (5 slides)

## Slide 1: Fusion Overview - Three Final Models, One Decision
**Details**
- Data: ADReSS 2020 Cookie Theft, 108 training subjects (54 AD / 54 control) and 48 held-out test subjects (24 / 24).
- Fusion combines the outputs of three final branch models, each trained on its own modality:
- **Text:** Bio_ClinicalBERT fine-tuned on the participant's transcript, 5 seeds averaged. Test 85.4%, AUC 0.920.
- **Audio:** frozen wav2vec2-base layer 5 + learned attention pooling over the whole recording, 5 seeds averaged. Test 66.7%, AUC 0.767.
- **Clinical:** small Transformer over age, gender and MMSE. Test 89.6%, AUC 0.978. In practice this is MMSE only; age and gender carry no signal.
- Each branch outputs one number: the probability that the subject has AD. Fusion learns how to combine these numbers.
- Combinations tested: text + audio, text + audio + MMSE, text + MMSE, audio + MMSE.

**Diagram (headline result: each branch alone vs fusion, test set)**

![Each branch alone vs fusion](figures/fusion_branches_vs_fusion.jpg)

---PAGEBREAK---

## Slide 2: How the Fusion Training Data Was Built - Out-of-Fold Stacking
**Details**
- Problem: the final branch models saw all 108 training labels, so their predictions on those same subjects are overconfident. Training fusion on them would leak labels.
- Step 1: split the 108 training subjects into 5 folds (stratified, seed 42).
- Step 2: for each fold, re-train every branch model on the other 4 folds (3 seeds each) and predict the held-out fold. The text model is fine-tuned again, the audio model is re-fitted with its own scaler, and the clinical model is re-fitted.
- Step 3: stitch the 5 held-out predictions together. Every training subject now has one prediction from a model that never saw that subject (out-of-fold).
- Step 4: convert each prediction to a logit, log(p / (1 - p)), and train the fusion Transformer on these out-of-fold logits.
- Step 5 (test): the 48 test subjects are scored by the final branch models (trained on all 108), and the final fusion model predicts from those logits. The test set is scored once.

**Diagram (training and testing flow)**

![Fusion training protocol](figures/fusion_protocol.jpg)

---PAGEBREAK---

## Slide 3: The Fusion Transformer - Model and Training Settings
**Details**
- Input: one logit per branch (2 or 3 numbers per subject), divided by 3 for scale.
- Each logit becomes a token: Linear(1 to 32) plus a learned modality embedding that says which branch it came from. A learned [CLS] token is added.
- Encoder: 2 Transformer layers, 4 attention heads, width 32, feed-forward size 64, pre-norm, dropout 0.1. Self-attention lets the model weigh the branches against each other.
- Output: the CLS token goes through LayerNorm and a linear layer to give the AD probability (threshold 0.5).
- Modality dropout 0.25 during training: each branch token is hidden at random (at least one always kept), so the model does not depend on a single branch.
- Training: AdamW, learning rate 3e-3, weight decay 0.01, 250 full-batch epochs, binary cross-entropy. The final prediction averages 5 seeds.
- Size: 17,345 trainable parameters (text + audio), 17,377 with MMSE.
- Baseline for comparison: late fusion, the plain average of the branch probabilities (no training).
- Evaluation: 5-fold x 3-repeat cross-validation on the out-of-fold logits (seed 42), then the 48 test subjects once.

**Diagram (architecture)**

![Fusion Transformer architecture](figures/fusion_architecture.jpg)

---PAGEBREAK---

## Slide 4: Results - Cross-Validation and Held-Out Test
**Details** (fusion Transformer; test set = 48 subjects, threshold 0.5)

| Inputs | CV acc | CV AUC | Test acc | Precision | Recall | F1 | Test AUC |
|---|---|---|---|---|---|---|---|
| Text + audio | 80.3% | 0.885 | 79.2% | 0.818 | 0.750 | 0.783 | 0.892 |
| Text + audio + MMSE | 96.9% | 0.980 | 91.7% | 0.955 | 0.875 | 0.913 | 0.972 |
| Text + MMSE | 97.2% | 0.986 | 91.7% | 0.955 | 0.875 | 0.913 | 0.983 |
| Audio + MMSE | 96.3% | 0.978 | 91.7% | 0.955 | 0.875 | 0.913 | 0.955 |

- Late fusion (average) test accuracy for the same four: 77.1%, 91.7%, 89.6%, 85.4%.
- Confusion matrix (test): text + audio 20 TN, 4 FP, 6 FN, 18 TP; text + audio + MMSE 23 TN, 1 FP, 3 FN, 21 TP.
- With MMSE the fusion reaches 91.7%, inside the project goal of 88-92%.

**Diagrams (Transformer vs late fusion; confusion matrices)**

![Fusion Transformer vs late fusion](figures/fusion_results_comparison.jpg)

![Confusion matrices](figures/fusion_confusion.jpg)

---PAGEBREAK---

## Slide 5: What the Fusion Shows - Interpretation and Limitations
**Details**
- Without MMSE, fusion (79.2% test) is below the text branch alone (85.4%) on the test set; in cross-validation it is slightly above text alone (80.3% vs 78.7% out-of-fold).
- With MMSE, the result is 91.7%, but MMSE alone already gives 89.6%. Text + MMSE and audio + MMSE both reach 91.7%, so audio adds nothing once MMSE is present.
- The Transformer is better than plain averaging mainly in cross-validation (for example 96.9% vs 90.7% with MMSE); on test the two are equal for text + audio + MMSE (91.7%).
- The audio branch is the weak part (about 67-71% alone); the 83.33% reported for the original Experiment 9 did not reproduce.
- Caveats: the test set has 48 subjects, so one subject is 2.1 points and differences of 1-2 subjects are noise. MMSE is flagged as near-leakage in the Phase 3 report. Cross-validating on the stacked logits re-splits them, which is slightly optimistic; the 48-subject test is the clean number.
- Check on a second dataset (ADReSSo 2021, 105 non-overlapping subjects, models trained on 2020 only, speech and text only): fusion Transformer 80.0% (AUC 0.827). MMSE scores also exist for 2021 and are covered in the 2021 slides.

**Diagram (ROC curves on the test set)**

![ROC curves](figures/fusion_roc_curves.jpg)
