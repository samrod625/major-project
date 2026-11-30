"""wav2vec2-base (pure SSL) layer-5 frame features of PARTICIPANT speech, both datasets.

    HOW TO RUN (project root, .venv active; GPU; features are already cached in features/):
      python audio/extract.py 2020    # -> features/audio_2020/<id>.npy   (T, 768) float16 @ 10 Hz
      python audio/extract.py 2021    # -> features/audio_2021/<id>.npy

Participant speech = concatenated PAR segments (interviewer removed), processed in 20 s windows;
layer 5 hidden states (50 Hz) are average-pooled x5 -> 10 Hz to keep storage small.
"""
import sys
from pathlib import Path
import numpy as np, torch
from transformers import Wav2Vec2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "text"))
from asr import load_wav, spans_2020, spans_2021, SR, D21
from data import ROOT, DATA

W2V = str(ROOT / "models" / "wav2vec2-base")
LAYER, WIN, POOL = 5, 20 * SR, 5


def participant_audio(wav, spans):
    segs = [wav[int(a * SR / 1000): int(b * SR / 1000)] for a, b in spans]
    segs = [s for s in segs if len(s) > 0.2 * SR]
    return np.concatenate(segs) if segs else np.zeros(SR, np.float32)


@torch.no_grad()
def embed(model, x, dev="cuda", layers=(LAYER,)):
    out = {l: [] for l in layers}
    for i in range(0, len(x), WIN):
        c = x[i:i + WIN]
        if len(c) < 0.5 * SR: continue
        c = (c - c.mean()) / (c.std() + 1e-7)                      # wav2vec2-base feature-extractor normalisation
        t = torch.tensor(c, dtype=torch.float32, device=dev)[None]
        with torch.autocast("cuda", dtype=torch.float16, enabled=dev == "cuda"):
            hs = model(t, output_hidden_states=True).hidden_states
        for l in layers:
            h = hs[l][0].float(); n = (len(h) // POOL) * POOL
            out[l].append(h[:n].view(-1, POOL, h.shape[-1]).mean(1).cpu().numpy())
    res = {l: np.concatenate(v).astype(np.float16) for l, v in out.items()}
    return res[layers[0]] if len(layers) == 1 else res


def jobs(year):
    if year == "2020":
        for split in ("train", "test"):
            for cha in sorted((DATA / split / "transcription").rglob("*.cha")):
                wav = sorted((DATA / split / "Full_wave_enhanced_audio").rglob(f"{cha.stem}.wav"))[0]
                yield cha.stem, wav, spans_2020(cha)
    else:
        base = D21 / "ADReSSo21" / "diagnosis" / "train"
        for g in ("ad", "cn"):
            for wav in sorted((base / "audio" / g).glob("*.wav")):
                yield wav.stem, wav, spans_2021(base / "segmentation" / g / f"{wav.stem}.csv")


if __name__ == "__main__":
    year = sys.argv[1]; layers = tuple(int(x) for x in sys.argv[2].split(",")) if len(sys.argv) > 2 else (LAYER,)
    outs = {l: ROOT / "features" / (f"audio_{year}" if l == LAYER else f"audio_{year}_L{l}") for l in layers}
    for o in outs.values(): o.mkdir(parents=True, exist_ok=True)
    model = Wav2Vec2Model.from_pretrained(W2V).cuda().eval()
    for sid, wav, spans in jobs(year):
        if all((o / f"{sid}.npy").exists() for o in outs.values()): continue
        r = embed(model, participant_audio(load_wav(wav), spans), layers=layers)
        r = r if isinstance(r, dict) else {layers[0]: r}
        for l, o in outs.items(): np.save(o / f"{sid}.npy", r[l])
        print(sid, flush=True)
