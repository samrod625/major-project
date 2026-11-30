"""Whisper ASR of participant speech only (interviewer removed), for ADReSS 2020 and ADReSSo 2021.

    HOW TO RUN (project root, .venv active; GPU, slow - transcripts are already cached in results/asr/):
      python text/asr.py 2020      # -> results/asr/whisper_2020.json  {subject_id: text}
      python text/asr.py 2021      # -> results/asr/whisper_2021.json

Participant segments: 2020 from the PAR timestamps inside the .cha files,
2021 from the diarisation CSVs (speaker == PAR).  Audio = full enhanced recording.
"""
import re, sys, json, csv
from pathlib import Path
import numpy as np
import torch
import scipy.io.wavfile as wavfile
from scipy.signal import resample_poly
from transformers import WhisperProcessor, WhisperForConditionalGeneration

sys.path.insert(0, str(Path(__file__).parent))
from data import ROOT, DATA, _utterances

D21 = ROOT / "datasets" / "ADReSSo21"
OUT = ROOT / "results" / "asr"
OUT.mkdir(parents=True, exist_ok=True)
WHISPER = str(ROOT / "models" / "whisper-small.en")  # downloaded locally (openai/whisper-small.en)
SR = 16000
MAXLEN = 28 * SR


def load_wav(path):
    sr, x = wavfile.read(path)
    x = x.astype(np.float32)
    if x.ndim > 1:
        x = x.mean(1)
    if np.issubdtype(np.dtype(wavfile.read(path)[1].dtype), np.integer):
        x /= np.iinfo(wavfile.read(path)[1].dtype).max
    if sr != SR:
        g = np.gcd(sr, SR); x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x


def spans_2020(cha):
    out = []
    for u in _utterances(cha):
        m = re.findall(r"(\d+)_(\d+)\s*$", u.strip().strip("\x15"))
        if m:
            a, b = map(int, m[-1]); out.append((a, b))
    return out


def spans_2021(csv_path):
    out = []
    for r in csv.DictReader(open(csv_path)):
        if r["speaker"] == "PAR":
            out.append((int(float(r["begin"])), int(float(r["end"]))))
    return out


def _dedup(t):
    t = re.sub(r"\b(\w+)(?:-\1)+\b", r"\1", t)                      # b-b-b-b
    t = re.sub(r"\b((?:[\w']+[ ,.]+){1,4}?)(?:\1){2,}", r"\1", t)   # phrase repeated >=3x
    return t


class Whisper:
    def __init__(self):
        self.proc = WhisperProcessor.from_pretrained(WHISPER)
        self.model = WhisperForConditionalGeneration.from_pretrained(WHISPER, torch_dtype=torch.float16).cuda().eval()

    @torch.no_grad()
    def transcribe(self, wav, spans, bs=16):
        pieces = []
        for a, b in spans:
            seg = wav[int(a * SR / 1000): int(b * SR / 1000)]
            for i in range(0, len(seg), MAXLEN):
                if len(seg[i:i + MAXLEN]) > 0.3 * SR:
                    pieces.append(seg[i:i + MAXLEN])
        texts = []
        for i in range(0, len(pieces), bs):
            f = self.proc([p for p in pieces[i:i + bs]], sampling_rate=SR, return_tensors="pt").input_features.cuda().half()
            mx = int(max(len(p) for p in pieces[i:i + bs]) / SR * 5) + 12   # ~5 tokens/s cap
            ids = self.model.generate(f, max_new_tokens=min(220, mx), num_beams=1, no_repeat_ngram_size=4)
            texts += [_dedup(t) for t in self.proc.batch_decode(ids, skip_special_tokens=True)]
        return " ".join(t.strip() for t in texts if t.strip())


def run_2020(w):
    res = {}
    for split in ("train", "test"):
        for cha in sorted((DATA / split / "transcription").rglob("*.cha")):
            sid = cha.stem
            wav = sorted((DATA / split / "Full_wave_enhanced_audio").rglob(f"{sid}.wav"))[0]
            res[sid] = w.transcribe(load_wav(wav), spans_2020(cha))
            print(sid, len(res[sid].split()), "words", flush=True)
    json.dump(res, open(OUT / "whisper_2020.json", "w"), indent=1)


def run_2021(w):
    base = D21 / "ADReSSo21" / "diagnosis" / "train"
    f = OUT / "whisper_2021.json"
    res = json.load(open(f)) if f.exists() else {}
    for grp in ("ad", "cn"):
        for wav in sorted((base / "audio" / grp).glob("*.wav")):
            if wav.stem in res:
                continue
            seg = base / "segmentation" / grp / f"{wav.stem}.csv"
            res[wav.stem] = w.transcribe(load_wav(wav), spans_2021(seg))
            print(wav.stem, len(res[wav.stem].split()), "words", flush=True)
            json.dump(res, open(f, "w"), indent=1)


if __name__ == "__main__":
    w = Whisper()
    {"2020": run_2020, "2021": run_2021}[sys.argv[1]](w)
