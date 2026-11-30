# Alzheimer's detection from speech - ADReSS 2020 (multimodal), checked on ADReSSo 2021

Text (ClinicalBERT), audio (wav2vec2 + attention pooling) and clinical (age / gender / MMSE) branches,
combined by a fusion Transformer. How to run each part is written at the top of its script.

```
datasets/              ADReSS 2020 and ADReSSo 2021 data (unchanged)
PPT/                   the Phase 1 / Phase 3 / text-comparison reports (reference targets)

text/                  TEXT branch
  data.py              CHAT transcript parser, labels
  clinicalbert.py      final text model (ClinicalBERT, 5 seeds)
  asr.py               Whisper transcription (2020 and 2021)
  compare_asr.py       Whisper vs manual transcripts
audio/                 AUDIO branch
  extract.py           wav2vec2-base layer-5 features of participant speech
  audio_model.py       final audio model (attention pooling, 5 seeds)
clinical/
  clinical_model.py    clinical branch (age / gender / MMSE Transformer)
fusion/
  fusion_transformer.py  out-of-fold branch predictions + fusion Transformer vs late fusion
cross_dataset_2021/    models trained on 2020, evaluated on ADReSSo 2021
  text_on_2021.py      text branch on Whisper text of 2021
  overlap_check.py     finds the 61 subjects shared with 2020 (excluded from scoring)
  evaluate_all.py      text, audio, late fusion and fusion Transformer on the 105 clean subjects
  evaluate_with_mmse.py  same, adding the clinical branch (age, gender, MMSE from dx-mmse.csv)
  significance.py      paired bootstrap, confusion matrix and calibration diagnostic on the 105
experiments/           tried and not adopted (kept so the reports can be reproduced)
  audio_exp9_*         PPT Exp 9 replication (per-chunk attention)
  audio_exp3_*         PPT Exp 3, fine-tuning wav2vec2-base-960h
  audio_exp7_*         hand-crafted pause / pitch / MFCC features
  audio_exp8_*         audio ensemble
  fusion_with_handcrafted.py
reports/               written reports (.md and .pdf) and the PDF builder

models/                saved checkpoints: text_clinicalbert, audio_attention, wav2vec2-base, wav2vec2-base-960h, whisper-small.en
features/              cached wav2vec2 features (audio_2020, audio_2021) and hand-crafted features
results/               asr/, text/, audio/, clinical/, fusion/, cross_2021/, experiments/
```
