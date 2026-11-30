# Text modality - results summary (ADReSS 2020)

## 0. Read this first - where the numbers come from
- **The 7-configuration comparison exists only as numbers in `PPT/ADReSS_2020_Text_Modality_Algorithm_Comparison_Report.pdf`** (pages 3-17). Its reference [8] names the scripts that produced them (`clinicalbert.py, bert.py, tfidf_svm.py, bilstm_glove.py, linguistic_rf_xgb.py, metrics.py`). **None of these scripts, and no result/prediction file for these 7 runs, exists in this project folder.** Every "PDF" value below is therefore copied from the report, not recomputed.
- Values marked **derived** are arithmetic on reported numbers (test confusion matrices from precision, recall and the 24 AD / 24 control test split; each was checked against the reported accuracy and matches).
- **I deleted files you may need.** In the clean-up I removed `results/text/archive_model_comparison/`, `text/archive_model_comparison/` (my own earlier rebuild of a text-model comparison) and `results/text/ft_clinicalbert*.json`. They are not in the Recycle Bin (deleted from the command line). The printed results of that rebuild survive in the session log and are listed in section 7; check the OneDrive online recycle bin, which may still hold the files.
- Anything not saved anywhere is written **NOT FOUND**.

## 1. Data and transcripts
| Item | Value | Source |
|---|---|---|
| Dataset | ADReSS 2020, Cookie Theft picture description (CHAT .cha transcripts) | PDF p.3, code |
| Participants | 156 total (78 AD, 78 control) | PDF p.5; `text/data.py` count |
| Train | 108 (54 AD / 54 control) | PDF p.5; `text/data.py` count |
| Test | 48 (24 AD / 24 control), used once | PDF p.5; `text/data.py` count |
| Extraction | Only `*PAR` utterances kept, `*INV` excluded, utterances concatenated into one transcript per subject | PDF p.5; `text/data.py` |

Cleaning actually applied by `text/data.py` (`clean_utt`), the only transcript code in the project: remove media bullets and timestamps; replace `word [: target]` by the target word; drop other bracket annotations (`[/]`, `[//]`, `[* ..]`); keep fillers (`&uh` becomes `uh`); expand `fallin(g)` to `falling`; remove pause marks `(.)`; remove `< > + / ...` symbols and `xxx` (untranscribed); collapse whitespace. Cleaning used by the original 7-config scripts: **NOT FOUND**.

## 2. Feature representations (5 families)
| Family | Settings in the PDF (p.5-11) | Missing from the PDF |
|---|---|---|
| TF-IDF | word + bigram, max 5,000 features, English stop words removed | n-gram range stated only as "word/bigram"; min_df, sublinear: **NOT FOUND** |
| BERT | `bert-base-uncased`, fine-tuned end to end, "controlled transformer training setup" | epochs, learning rate, batch size, max length, pooling: **NOT FOUND** |
| ClinicalBERT | `Bio_ClinicalBERT`, fine-tuned, same setup as BERT | epochs, learning rate, batch size, max length, pooling: **NOT FOUND** |
| BiLSTM + GloVe | frozen 300-d GloVe vectors, bidirectional LSTM over word sequence | GloVe variant, hidden size, epochs, learning rate: **NOT FOUND** |
| Linguistic (7 features) | type-token ratio, mean sentence length, utterance ratio, pronoun ratio, filler count, repetition count, idea density | exact definitions: **NOT FOUND** |

The fine-tuned ClinicalBERT used later in this project (not one of the 7 PDF configs) is documented in `text/clinicalbert.py`: checkpoint `emilyalsentzer/Bio_ClinicalBERT`, fine-tuned end to end with a Hugging Face sequence-classification head, max 512 tokens, lr 3e-5, 8 epochs, batch 8, AdamW weight decay 0.01, 10% warm-up then linear decay, fp16, 5 seeds (1-5) averaged.

## 3. The 7 model configurations
| # | Name | Features | Classifier | Key hyperparameters | Tuning |
|---|---|---|---|---|---|
| 1 | TF-IDF + SVM | TF-IDF | linear-kernel SVM | C: **NOT FOUND** | **NOT FOUND** |
| 2 | TF-IDF + LogReg | TF-IDF | logistic regression | C: **NOT FOUND** | **NOT FOUND** |
| 3 | BERT | bert-base-uncased | fine-tuned classification head | **NOT FOUND** | none stated; PDF p.16: transformer hyperparameters "held constant" |
| 4 | ClinicalBERT | Bio_ClinicalBERT | fine-tuned classification head | **NOT FOUND** | same as BERT |
| 5 | BiLSTM + GloVe | frozen GloVe 300-d | BiLSTM | **NOT FOUND** | **NOT FOUND** |
| 6 | Linguistic + RF | 7 features | Random Forest | **NOT FOUND** | **NOT FOUND** |
| 7 | Linguistic + XGBoost | 7 features | XGBoost | **NOT FOUND** | **NOT FOUND** |

Grid or random search, and fold stratification: **NOT FOUND**. The PDF only says "108 training subjects divided into five folds".

## 4. Results (PDF values; threshold 0.5 for all non-AUC test metrics, PDF p.16)
**Held-out test (48 subjects)**
| Configuration | Acc | Prec | Rec | F1 | AUC | TN | FP | FN | TP (derived) |
|---|---|---|---|---|---|---|---|---|---|
| TF-IDF + SVM | 79.17% | 1.0000 | 0.5833 | 0.7368 | 0.9010 | 24 | 0 | 10 | 14 |
| TF-IDF + LogReg | 75.00% | 0.8750 | 0.5833 | 0.7000 | 0.9010 | 22 | 2 | 10 | 14 |
| ClinicalBERT | 70.83% | 1.0000 | 0.4167 | 0.5882 | 0.8594 | 24 | 0 | 14 | 10 |
| BERT | 62.50% | 1.0000 | 0.2500 | 0.4000 | 0.9167 | 24 | 0 | 18 | 6 |
| Linguistic + RF | 62.50% | 0.7143 | 0.4167 | 0.5263 | 0.7066 | 20 | 4 | 14 | 10 |
| Linguistic + XGBoost | 58.33% | 0.6667 | 0.3333 | 0.4444 | 0.7431 | 20 | 4 | 16 | 8 |
| BiLSTM + GloVe | 56.25% | 0.6154 | 0.3333 | 0.4324 | 0.6111 | 19 | 5 | 16 | 8 |

**5-fold CV (108 training subjects) and the CV-to-test gap**
| Configuration | CV acc (mean +- std) | CV Prec | CV Rec | CV F1 | CV AUC | Test acc minus CV acc |
|---|---|---|---|---|---|---|
| TF-IDF + SVM | 78.70% (std NOT FOUND) | 0.8605 | 0.6852 | 0.7629 | 0.8337 | +0.47 pts |
| TF-IDF + LogReg | 74.07% | 0.7955 | 0.6481 | 0.7143 | 0.7706 | +0.93 |
| BERT | 75.93% | 0.7500 | 0.7778 | 0.7636 | 0.7826 | -13.43 |
| ClinicalBERT | 63.89% | 0.6154 | 0.7407 | 0.6723 | 0.7051 | +6.94 |
| BiLSTM + GloVe | 67.59% | 0.6863 | 0.6481 | 0.6667 | 0.7178 | -11.34 |
| Linguistic + RF | 60.19% | 0.6078 | 0.5741 | 0.5905 | 0.6235 | +2.31 |
| Linguistic + XGBoost | 59.26% | 0.5962 | 0.5741 | 0.5849 | 0.5806 | -0.93 |

- CV standard deviations: **NOT FOUND** for all 7. Every CV accuracy is a multiple of 1/108 (for example 78.70% = 85/108), which suggests pooled out-of-fold predictions; the PDF does not say so.
- CV confusion matrices: **NOT FOUND**.
- Decision threshold: 0.5 (PDF p.16).
- The PDF text (p.10) calls BiLSTM the "largest CV-to-test drop", but by its own table BERT's drop (-13.43) is larger than BiLSTM's (-11.34).

## 5. Findings
- **Best overall (PDF):** TF-IDF + SVM, 79.17% test accuracy, 78.70% CV accuracy, smallest CV-test gap (+0.47). **Best test ROC-AUC:** BERT, 0.9167 (TF-IDF + SVM and + LogReg 0.9010). Best CV F1: BERT 0.7636, just above TF-IDF + SVM 0.7629.
- **High AUC, low recall at 0.5:** BERT (AUC 0.9167, recall 0.25, F1 0.40) and ClinicalBERT (AUC 0.8594, recall 0.4167). The PDF says validation-based threshold calibration "could potentially improve" this (p.8). **Threshold tuning on these 7 runs: NOT FOUND** (no before/after reported). Threshold calibration was tried in my separate rebuild (section 7).
- **Most informative words:** NOT FOUND. The PDF (p.14) gives only a qualitative statement (controls use more specific nouns and richer detail; AD uses more generic or vague references). No coefficients or top-feature lists are saved anywhere.
- **Candidate for fusion:** the PDF (p.15) recommends TF-IDF + SVM because it is the most stable performer. **What the project's fusion actually uses is different:** the fine-tuned Bio_ClinicalBERT 5-seed ensemble (test 85.4%, AUC 0.920, section 7). Decide which to present; the two are not the same model and the PDF's ClinicalBERT row (70.83%) is not the model that was fused.

## 6. Files, seeds, versions
| What | Path |
|---|---|
| 7-config report (the only source of the 7-config numbers) | `PPT/ADReSS_2020_Text_Modality_Algorithm_Comparison_Report.pdf` |
| Transcript parser | `text/data.py` |
| Final text model code | `text/clinicalbert.py` |
| Final text model checkpoints (5 seeds) | `models/text_clinicalbert/seed1` ... `seed5` |
| Final text model test predictions and metrics | `results/text/clinicalbert_final.json` |
| Out-of-fold text predictions (108 train) | `results/fusion/branch_preds.json` |
| Whisper transcripts and manual-vs-Whisper comparison | `results/asr/whisper_2020.json`, `results/asr/compare_2020.json` |
| Figures | `figures/text_model_comparison.png`, `text_cv_vs_test_gap.png`, `text_confusion_best.png`, `text_pipeline.png` |
| Figure script | `reports/make_text_figures.py` |

- Seeds: final ClinicalBERT 1-5; fusion/CV splits `random_state=42`. Seeds for the original 7 runs: **NOT FOUND**.
- Library versions (this project's environment): torch 2.11.0+cu128, transformers 5.23.0, scikit-learn 1.9.1, numpy 2.5.4, scipy 1.18.1, matplotlib 3.11.2. Versions for the original 7 runs: **NOT FOUND**.
- Saved predictions for the 7 configurations: **NOT FOUND**, so no ROC curves can be drawn for them (`text_roc_curves.png` was not created).

## 7. Results actually produced in this project (not part of the PDF's 7)
**Final ClinicalBERT, 5-seed ensemble (file exists: `results/text/clinicalbert_final.json`)**
| | Acc | Prec | Rec | Spec | F1 | AUC | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|---|---|---|
| Test (48) | 85.4% | 0.947 | 0.750 | 0.958 | 0.837 | 0.920 | 23 | 1 | 6 | 18 |
| Out-of-fold (108, 5-fold, 3 seeds/fold) | 78.7% | 0.792 | 0.778 | 0.796 | 0.785 | 0.863 | 43 | 11 | 12 | 42 |

Per-seed test accuracy: 85.4, 83.3, 83.3, 85.4, 81.2%. Threshold 0.5.

**My earlier rebuild of a 7-model comparison (result files deleted in the clean-up; numbers below are the printed output preserved in the session log, `d33e1fa4-...jsonl`)**
| Model | CV acc (mean +- std) | CV AUC | Test acc @0.5 | Test AUC | Test acc after threshold calibration |
|---|---|---|---|---|---|
| tfidf_logreg | 0.827 +- 0.016 | 0.865 | 0.771 | 0.898 | 0.750 |
| tfidf_svm | 0.827 +- 0.016 | 0.861 | 0.771 | 0.911 | 0.729 |
| frozen_bert_lr | 0.821 +- 0.023 | 0.893 | 0.812 | 0.906 | 0.792 |
| frozen_clinicalbert_lr | 0.806 +- 0.008 | 0.903 | 0.771 | 0.905 | 0.792 |
| ft_bert | 0.818 +- 0.027 | 0.878 | 0.792 | 0.917 | 0.792 (threshold 0.38) |
| ft_clinicalbert | 0.775 +- 0.031 | 0.860 | 0.896 | 0.931 | 0.875 (threshold 0.05) |
| ft_roberta | 0.812 +- 0.004 | 0.820 | 0.833 | 0.932 | 0.854 (threshold 0.63) |

These use repeated CV on the 108 subjects (different protocol from the PDF) and a calibrated threshold chosen on out-of-fold predictions. Per-model hyperparameters for this rebuild are in the deleted `compare.py`; they were not re-read for this summary. Do not mix these rows with the PDF table without saying so.
