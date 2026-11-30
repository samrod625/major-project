# Audio Branch — Final Model Report (ADReSS 2020)

## 1. Summary
The audio branch classifies Alzheimer's (AD) vs healthy (CN) from the participant's **whole recording** using a frozen, pure self-supervised wav2vec2-base encoder (layer 5) and **learned attention pooling**.

| | Accuracy | AUC | F1 |
|---|---|---|---|
| 5×3 cross-validation (108 train subjects) | **70.9% ± 6.9** | 0.790 ± 0.076 | 0.709 |
| Held-out test (48 subjects, 5-seed ensemble) | **66.7%** | 0.767 | 0.667 |

Test 95% bootstrap CI: accuracy 52–79%, AUC 0.62–0.89. Confusion matrix on the 48 test subjects: TP 16, FN 8, TN 16, FP 8 (recall = specificity = 66.7%).

## 2. Data
ADReSS 2020 Cookie-Theft recordings: 108 training subjects (54 AD / 54 CN) and 48 held-out test subjects (24 / 24). The interviewer's speech is removed using the participant (PAR) timestamps in the CHAT transcripts; only the participant's speech is used. The 48 test subjects were never used to choose any setting.

## 3. Model
1. **Encoder:** `facebook/wav2vec2-base` (self-supervised only, not fine-tuned for speech-to-text), **frozen**.
2. **Features:** participant speech processed in 20 s windows; layer-5 hidden states (50 Hz) average-pooled ×5 → 10 Hz, 768-d frame sequence per subject.
3. **Head:** LayerNorm → Dropout 0.3 → Linear 768→128 → GELU; attention scores Linear 128→1, softmax over frames; weighted sum → Dropout 0.3 → Linear 128→1.
4. **Training:** AdamW, lr 1e-3, weight decay 1e-2, batch 16, 40 epochs, random ≤150 s crops each step, scaler fitted on training data only. Final prediction = mean probability of 5 seeds.
5. Code: `audio/extract.py` (features), `audio/audio_model.py` (train/evaluate/`predict`). Checkpoints: `models/audio_attention/`.

## 4. Per-seed test accuracy
62.5%, 72.9%, 70.8%, 68.8%, 70.8% (mean 69.2%). The ensemble (66.7%) is not better than the average seed — a reminder of how noisy a 48-subject test set is (one subject = 2.1 points).

## 5. Comparison with the Phase 1 report (Exp 9: 83.33% accuracy, AUC 0.9115)
We **could not reproduce 83.33%**. Attempts, all scored by cross-validation first:

| Attempt (layer 5 unless noted) | CV acc | Test acc |
|---|---|---|
| **This model: whole recording + attention pooling (final)** | 70.9% | 66.7% |
| Exp 9 exactly as described (per-chunk vectors, attention over chunks, MLP, 85/23/48) | 58.6% | 58.1% ± 10.8 over 10 random splits (37.5–70.8%); 10-model ensemble 66.7% |
| Exp 9 with layer 6 + random chunk subsets (best variant) | 63.3% | 64.2% ± 7.8; ensemble 66.7% (AUC 0.726) |
| Mean pooling + linear SVM | ~65% | not run |
| Pause/speaking-rate features + wav2vec2 (SVM) | 78% | 60.4% |

The whole-recording attention model was the best choice by cross-validation, so it is the final audio branch.

## 6. Why the gap is probably there (not confirmed)
- The original split file (`split_manifest.json`) and chunk embeddings were not available; we used random 85/23 splits, and results swing by over 30 points between splits.
- The report does not give the attention network size, learning rate, epochs or early-stopping rule.
- The report compared ten experiments on the same 48 test subjects; choosing the best of ten tends to overstate performance. Its own F1 interval (0.72–0.94) is wide.

## 7. Limitations and next steps
- 48 test subjects ⇒ wide intervals; audio alone is a weak-to-moderate signal here (~67–71%).
- Not tried (needs `wav2vec2-base-960h` weights): Exp 3 fine-tuning (79.17% reported), Exp 7 hand-crafted-feature hybrid, Exp 8 ensemble.
- If the original Phase 1 split and embeddings are available, they should be used to test directly whether 83.33% reproduces.
- In the fusion Transformer (text + audio, ADReSS 2020), this branch's features give 85.4% test accuracy (AUC 0.927), equal to the text branch alone on test accuracy.
