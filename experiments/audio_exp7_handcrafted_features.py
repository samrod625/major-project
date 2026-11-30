"""55 hand-crafted acoustic/prosodic biomarkers (Phase-1 Exp 7), numpy/scipy only (librosa unavailable here).

    python experiments/audio_exp7_handcrafted_features.py  -> features/handcrafted_2020.npy (156,55) in sorted-id order + features/handcrafted_ids.json
Groups: pause dynamics (9), pitch F0 (10), jitter/shimmer/HNR proxies (3), spectral shape (7), 13 MFCC means + 13 MFCC stds (26) = 55... see NAMES.
Input = the participant's speech (interviewer removed).
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.fft import dct
from scipy.signal import get_window

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "text")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audio"))
from data import ROOT
from asr import load_wav, SR
from extract import participant_audio, jobs

FL, HOP = 400, 160                      # 25 ms / 10 ms


def frames(x):
    n = 1 + (len(x) - FL) // HOP
    idx = np.arange(FL)[None] + HOP * np.arange(n)[:, None]
    return x[idx] * get_window("hann", FL)[None]


def mel_fb(n_mel=26, nfft=512):
    f = lambda m: 700 * (10 ** (m / 2595) - 1); h = lambda f_: 2595 * np.log10(1 + f_ / 700)
    pts = f(np.linspace(h(80), h(SR / 2), n_mel + 2)); b = np.floor((nfft + 1) * pts / SR).astype(int)
    fb = np.zeros((n_mel, nfft // 2 + 1))
    for i in range(1, n_mel + 1):
        fb[i - 1, b[i - 1]:b[i]] = np.linspace(0, 1, b[i] - b[i - 1], endpoint=False)
        fb[i - 1, b[i]:b[i + 1]] = np.linspace(1, 0, b[i + 1] - b[i], endpoint=False)
    return fb


FB = mel_fb()


def feats(x):
    x = x.astype(np.float32); x = x / (np.abs(x).max() + 1e-9); F = frames(x)
    rms = np.sqrt((F ** 2).mean(1) + 1e-12); thr = max(0.1 * np.percentile(rms, 95), 1e-4)
    voiced_e = rms > thr; t = HOP / SR
    # --- pause dynamics (9)
    runs = np.diff(np.concatenate([[0], voiced_e.astype(int), [0]])); st, en = np.where(runs == 1)[0], np.where(runs == -1)[0]
    seg = (en - st) * t; gaps = (st[1:] - en[:-1]) * t if len(st) > 1 else np.array([0.0]); long_p = gaps[gaps > 0.3]
    dur = len(rms) * t
    pause = [1 - voiced_e.mean(), len(long_p) / dur, long_p.mean() if len(long_p) else 0, long_p.max() if len(long_p) else 0,
             long_p.std() if len(long_p) else 0, seg.mean(), seg.std(), len(st) / dur,
             (np.diff(np.where((rms[1:-1] > rms[:-2]) & (rms[1:-1] > rms[2:]) & (rms[1:-1] > 2 * thr))[0]).size + 1) / dur]   # syllable-nuclei rate
    # --- spectrum
    S = np.abs(np.fft.rfft(F, 512)) ** 2 + 1e-12; fr = np.linspace(0, SR / 2, S.shape[1]); P = S / S.sum(1, keepdims=True)
    cen = (P * fr).sum(1); bw = np.sqrt((P * (fr[None] - cen[:, None]) ** 2).sum(1)); roll = fr[(np.cumsum(P, 1) >= 0.85).argmax(1)]
    flat = np.exp(np.log(S).mean(1)) / S.mean(1); zcr = (np.diff(np.sign(F), axis=1) != 0).mean(1)
    flux = np.r_[0, np.sqrt((np.diff(P, axis=0) ** 2).sum(1))]
    v = voiced_e
    spec = [cen[v].mean(), cen[v].std(), bw[v].mean(), roll[v].mean(), flat[v].mean(), zcr[v].mean(), flux[v].mean()]
    # --- MFCC (13 means + 13 stds)
    mf = dct(np.log(S @ FB.T + 1e-10), type=2, axis=1, norm="ortho")[:, :13][v]
    mfcc = list(mf.mean(0)) + list(mf.std(0))
    # --- F0 / jitter / shimmer / HNR via autocorrelation on voiced frames
    Fv = F[v][::2]                                              # every 20 ms (speed)
    ac = np.fft.irfft(np.abs(np.fft.rfft(Fv, 1024)) ** 2)[:, :SR // 50]
    ac = ac / (ac[:, :1] + 1e-12); lo, hi = SR // 400, SR // 60
    pk = ac[:, lo:hi].argmax(1) + lo; strength = ac[np.arange(len(ac)), pk]; ok = strength > 0.4
    f0 = SR / pk[ok]; per = pk[ok] / SR; amp = np.sqrt((Fv[ok] ** 2).mean(1))
    if len(f0) < 5: f0 = np.array([100.0] * 5); per = 1 / f0; amp = np.ones(5); strength = np.ones(5)
    f0f = [f0.mean(), f0.std(), f0.min(), f0.max(), f0.max() - f0.min(), np.median(f0), np.percentile(f0, 10), np.percentile(f0, 90),
           np.polyfit(np.arange(len(f0)), f0, 1)[0], ok.mean()]
    jit = np.abs(np.diff(per)).mean() / per.mean(); shim = np.abs(np.diff(amp)).mean() / (amp.mean() + 1e-9)
    s = np.clip(strength[ok] if ok.any() else strength, 1e-3, 0.999); hnr = (10 * np.log10(s / (1 - s))).mean()
    return np.array(pause + f0f + [jit, shim, hnr] + spec + mfcc, np.float32)


NAMES = (["pause_frac", "long_pause_rate", "long_pause_mean", "long_pause_max", "long_pause_std", "seg_mean", "seg_std", "seg_rate", "syl_rate"]
         + ["f0_mean", "f0_std", "f0_min", "f0_max", "f0_range", "f0_med", "f0_p10", "f0_p90", "f0_slope", "voiced_frac"]
         + ["jitter", "shimmer", "hnr"] + ["cen_mean", "cen_std", "bw", "rolloff", "flatness", "zcr", "flux"]
         + [f"mfcc{i}_mean" for i in range(13)] + [f"mfcc{i}_std" for i in range(13)])

if __name__ == "__main__":
    ids, out = [], []
    for sid, wav, sp in jobs("2020"):
        out.append(feats(participant_audio(load_wav(wav), sp))); ids.append(sid)
    out = np.array(out); print(out.shape, len(NAMES), "nan:", int(np.isnan(out).sum()))
    np.save(ROOT / "features" / "handcrafted_2020.npy", out); json.dump(dict(ids=ids, names=NAMES), open(ROOT / "features" / "handcrafted_ids.json", "w"))
