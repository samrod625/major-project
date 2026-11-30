# Why the PPT-Faithful Audio Model Scored Low (Experiment 9 Replication)

## 1. Summary
The Phase 1 report describes its best audio model (Experiment 9) as: frozen wav2vec2-base (pure self-supervised), layer 5, one 768-d vector per official speech chunk, learned attention pooling across a patient's chunks, then an MLP, with an 85 / 23 / 48 train / validation / test split. It reports **83.33% accuracy (AUC 0.9115)** on the 48 test subjects.

We rebuilt exactly that model. It scored **58.6% in cross-validation and 58.1% on test (average of 10 splits)**, about 25 points lower. This report explains the likely reasons and says which ones we tested.

## 2. Results of the faithful replication
| Setting | Accuracy | AUC |
|---|---|---|
| Report (Exp 9, as stated) | 83.33% | 0.9115 |
| Our replication, 5x3 CV on 108 train subjects | 58.6% +- 9.1 | 0.647 |
| Our replication, paper protocol, mean of 10 random 85/23 splits (test) | 58.1% +- 10.8 (range 37.5-70.8%) | 0.620 |
| Our replication, 10-model ensemble on test | 66.7% (95% CI 54-79%) | 0.707 |

Variants (chosen by CV): random 50% chunk subsets per step 60.2%; lower learning rate 59.6%; 30% subsets 60.9%; only chunks of 2 s or more 62.4%; layer 6 with subsets 63.3% (test: 64.2% +- 7.8 over 10 splits, ensemble 66.7%, AUC 0.726). None came close to 83%.

## 3. Likely reasons, with evidence
| Reason | Evidence | Status |
|---|---|---|
| **The official chunks are very short**, not the 3-10 s the report describes. Per-chunk vectors from about 1 s clips carry little diagnostic signal. | Of the 4,077 chunks: median 0.95 s, 52% under 1 s, 84% under 2 s, only 5.5% are 3-10 s. The report's own count (4,077 chunks, about 2,200 for 85 subjects) matches these short files. | Measured |
| **Chunk-level pooling loses information** that a whole-recording view keeps. | Same encoder and layer, but frames from the whole recording with attention pooling: 70.9% CV, 66.7% test (AUC 0.790 / 0.767), versus 58.6% for per-chunk. | Tested |
| **Dropping very short chunks helps only a little.** | Keeping chunks of 2 s or more: 62.4% vs 58.6%, within the fold-to-fold spread (+-8). | Tested |
| **Layer 5 is not special on this checkpoint.** The report picked layer 5 by sweeping a different model (wav2vec2-base-960h) and reused it. | With identical settings, layer 6 gave 63.3% CV vs 60.2% for layer 5. | Tested |
| **Very small data and a noisy validation set.** 85 training subjects; early stopping on 23 subjects (each is 4.3 points). | The same 48 test subjects gave anywhere from 37.5% to 70.8% depending only on which subjects went into train vs validation. | Tested |
| **The original number may include luck or selection.** Ten experiments were compared on the same 48 test subjects and the best was reported. | If the true accuracy were 65%, getting 40+/48 right has a 0.4% chance; at 70% it is 2.7%; at 75% it is 12%; at 80% it is 36%. So 83% suggests either a true accuracy of about 75-80% or some luck/selection. The report's own F1 interval (0.72-0.94) is wide. | Calculated, not provable |
| **Details missing from the report**: the exact 85/23 split file, the saved chunk embeddings, the attention network size, learning rate, epochs, early-stopping rule. | We used random splits and reasonable choices. | Not testable without the original files |

## 4. What we cannot say
We cannot say the 83.33% is wrong. It may come from details we could not see (for example how embeddings were pooled or which subjects were in the split). We can say that building Experiment 9 from the description in the report did not reproduce it, and that the result is highly split-dependent.

## 5. Recommendations
1. Report the audio-only result as about 67-71% (whole-recording attention model: 70.9% CV, 66.7% test), not 83.33%, unless the original files reproduce it.
2. Ask for the original `split_manifest.json` and `chunk_embeddings/pure_base/*.h5`; with them we can test the replication directly.
3. When the wav2vec2-base-960h weights are available, try Exp 3 (fine-tuning, 79.17% reported).
4. Report intervals with every audio number: with 48 test subjects one subject is 2.1 points.
