"""Per-chunk wav2vec2-base features from the official ADReSS 2020 'Normalised_audio-chunks' (participant speech only).

    python experiments/audio_exp9_extract_chunks.py   -> features/chunks_2020/<id>.npy  (n_chunks, 7, 768) float16 (mean over time, layers 3..9)
                                        features/chunks_2020/<id>_dur.npy (n_chunks,) seconds
"""
import sys
from pathlib import Path
import numpy as np, torch
from transformers import Wav2Vec2Model

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "text"))
from asr import load_wav, SR
from data import ROOT, DATA

LAYERS = list(range(3, 10))
OUT = ROOT / "features" / "chunks_2020"; OUT.mkdir(parents=True, exist_ok=True)

if __name__ == "__main__":
    model = Wav2Vec2Model.from_pretrained(str(ROOT / "models" / "wav2vec2-base")).cuda().eval()
    files = {}
    for split in ("train", "test"):
        for w in sorted((DATA / split / "Normalised_audio-chunks").rglob("*.wav")):
            files.setdefault(w.name.split("-")[0], []).append(w)
    for sid, ws in sorted(files.items()):
        if (OUT / f"{sid}.npy").exists(): continue
        feats, durs = [], []
        for w in sorted(ws, key=lambda p: int(p.stem.split("-")[1])):
            x = load_wav(w)
            if len(x) < 0.1 * SR: continue
            x = (x - x.mean()) / (x.std() + 1e-7)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                hs = model(torch.tensor(x, dtype=torch.float32, device="cuda")[None], output_hidden_states=True).hidden_states
            feats.append(torch.stack([hs[l][0].float().mean(0) for l in LAYERS]).cpu().numpy()); durs.append(len(x) / SR)
        np.save(OUT / f"{sid}.npy", np.array(feats, np.float16)); np.save(OUT / f"{sid}_dur.npy", np.array(durs, np.float32))
        print(sid, len(feats), flush=True)
