"""판정기 진단과 D007 학습에 쓴 열화 체인 (노이즈, 잔향, EQ, 코덱, 컴프레서, 클리핑, 0 구간, peak 무작위화).

- apply_chain(y, sr, rng, p, holdout, strength): 연산을 확률적으로 순서대로 적용
- concat_same_class(...): 같은 클래스 클립을 크로스페이드로 이어 긴 클립을 만듦 (eval이 더 길다는 통계 확인 후 사용)
- 학습 체인에서 일부러 뺀 홀드아웃(white_noise, opus, telephone)은 '처음 보는 열화' 평가용
- op_noise의 기본 SNR 범위는 (-5, 30) dB (처음엔 (0, 30)이었다가 센 잡음 약점을 확인하고 넓힘)
ffmpeg가 필요해요 (codec 연산).
"""
import subprocess, tempfile
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy import signal

EPS = 1e-9
DEFAULT_P = dict(reverb=0.3, noise=0.5, eq=0.4, codec=0.4, comp=0.4, clip=0.15, zero=0.3)
HOLDOUT_DEFAULT = {"white_noise", "opus", "telephone"}   # 학습 체인에서 일부러 뺀 조건 (홀드아웃)


def _clip(y): return np.clip(y, -1.0, 1.0).astype(np.float32)
def _fix_len(y, n): return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
def _rms(y): return float(np.sqrt(np.mean(y ** 2)) + EPS)
def _ffmpeg(args): subprocess.run(["ffmpeg", "-y", "-loglevel", "error"] + args, check=True)


def colored_noise(n, beta, rng):
    W = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n); f[0] = f[1]
    x = np.fft.irfft(W * f ** (-beta / 2), n)
    return x / (np.std(x) + EPS)


def op_reverb(y, sr, rng):
    rt60, wet = rng.uniform(0.1, 0.8), rng.uniform(0.05, 0.3)
    t = np.arange(int(rt60 * sr)) / sr
    rir = wet * rng.standard_normal(len(t)) * np.exp(-6.9 * t / rt60)
    rir[0] = 1.0
    out = signal.fftconvolve(y, rir)[: len(y)]
    return (out * (_rms(y) / _rms(out))).astype(np.float32), {"rt60": round(rt60, 2), "wet": round(wet, 2)}


def op_noise(y, sr, rng, holdout, beta=None, snr_range=(-5, 30)):
    if beta is None:
        beta = float(rng.choice([1, 2, -1] + ([0] if "white_noise" not in holdout else [])))
    snr = float(rng.uniform(*snr_range))
    noise = colored_noise(len(y), beta, rng)
    noise *= np.sqrt(np.mean(y ** 2) / 10 ** (snr / 10) + EPS)
    return (y + noise).astype(np.float32), {"beta": beta, "snr": round(snr, 1)}


def op_eq(y, sr, rng):
    kind = str(rng.choice(["lowpass", "highpass", "shelf"]))
    if kind == "lowpass":
        fc = float(rng.uniform(4000, 7500))
        y = signal.sosfilt(signal.butter(4, fc, "low", fs=sr, output="sos"), y); info = {"lowpass": round(fc)}
    elif kind == "highpass":
        fc = float(rng.uniform(20, 300))
        y = signal.sosfilt(signal.butter(2, fc, "high", fs=sr, output="sos"), y); info = {"highpass": round(fc)}
    else:
        g = float(rng.uniform(-6, 6))
        hp = signal.sosfilt(signal.butter(2, 4000, "high", fs=sr, output="sos"), y)
        y = y + (10 ** (g / 20) - 1) * hp; info = {"shelf_db": round(g, 1)}
    return y.astype(np.float32), info


def op_codec(y, sr, rng, holdout):
    kinds = ["mp3"] + (["opus"] if "opus" not in holdout else []) + (["telephone"] if "telephone" not in holdout else [])
    kind, n = str(rng.choice(kinds)), len(y)
    with tempfile.TemporaryDirectory() as td:
        a, b = f"{td}/a.wav", f"{td}/b.wav"
        sf.write(a, _clip(y), sr, subtype="PCM_16")
        if kind in ("mp3", "opus"):
            br = int(rng.choice([32, 48, 64, 96, 128] if kind == "mp3" else [12, 16, 24, 32]))
            m = f"{td}/m.{kind}"
            _ffmpeg(["-i", a, "-c:a", "libmp3lame" if kind == "mp3" else "libopus", "-b:a", f"{br}k", m])
            _ffmpeg(["-i", m, "-ar", str(sr), "-ac", "1", "-c:a", "pcm_s16le", b]); info = {"codec": f"{kind}_{br}k"}
        else:
            _ffmpeg(["-i", a, "-af", f"highpass=f=300,lowpass=f=3400,aresample=8000,aresample={sr}",
                     "-ac", "1", "-c:a", "pcm_s16le", b]); info = {"codec": "telephone"}
        out, _ = sf.read(b, dtype="float32")
    return _fix_len(out, n), info


def op_comp(y, sr, rng):
    pk = float(np.max(np.abs(y)) + EPS)
    thr = 20 * np.log10(pk) - rng.uniform(6, 30); ratio = float(rng.uniform(2, 10))
    a = np.exp(-1 / (sr * 0.01))
    env = signal.lfilter([1 - a], [1, -a], np.abs(y))
    gr = np.maximum(20 * np.log10(env + EPS) - thr, 0) * (1 - 1 / ratio)
    y = y * 10 ** (-gr / 20)
    c = float(np.max(np.abs(y)) * 10 ** (-rng.uniform(0.5, 6) / 20) + EPS)   # 소프트 리미터
    return (c * np.tanh(y / c)).astype(np.float32), {"ratio": round(ratio, 1)}


def op_clip(y, sr, rng):
    g = float(rng.uniform(3, 20))
    y = np.clip(y / (np.max(np.abs(y)) + EPS) * 10 ** (g / 20), -1, 1)
    return y.astype(np.float32), {"gain_db": round(g, 1)}


def op_zero(y, sr, rng):
    y = y.copy()
    if rng.random() < 0.5:
        for _ in range(int(rng.integers(1, 4))):
            L = int(rng.uniform(0.1, 1.0) * sr)
            if L < 0.3 * len(y):
                s = int(rng.integers(0, len(y) - L)); y[s:s + L] = 0
        return y, {"mode": "segments"}
    fr, pk = int(0.02 * sr), float(np.max(np.abs(y)) + EPS)
    thr = float(rng.uniform(-60, -40)); nf = len(y) // fr
    f = y[: nf * fr].reshape(nf, fr)
    f[20 * np.log10(np.sqrt((f ** 2).mean(1)) / pk + EPS) < thr] = 0
    return y, {"mode": "gate", "thr": round(thr)}


def op_peak(y, sr, rng):
    tgt = float(rng.uniform(-30, -0.5))
    return (y * 10 ** (tgt / 20) / (np.max(np.abs(y)) + EPS)).astype(np.float32), {"peak_db": round(tgt, 1)}


def apply_chain(y, sr, rng, p=None, holdout=None, strength=1.0):
    P = dict(DEFAULT_P); P.update(p or {})
    H = HOLDOUT_DEFAULT if holdout is None else set(holdout)
    on = lambda k: rng.random() < min(1.0, P[k] * strength)
    y = np.asarray(y, np.float32); log = {}
    if len(y) < int(0.2 * sr): return y, {"skipped": "too_short"}
    if on("reverb"): y, log["reverb"] = op_reverb(y, sr, rng)
    if on("noise"):  y, log["noise"] = op_noise(y, sr, rng, H)
    if on("eq"):     y, log["eq"] = op_eq(y, sr, rng)
    if on("codec"):  y, log["codec"] = op_codec(y, sr, rng, H)
    if on("comp"):   y, log["comp"] = op_comp(y, sr, rng)
    if on("clip"):   y, log["clip"] = op_clip(y, sr, rng)
    if on("zero"):   y, log["zero"] = op_zero(y, sr, rng)
    y, log["peak"] = op_peak(y, sr, rng)
    return _clip(y), log


def concat_same_class(pool, sr, rng, target_sec, first=None):
    """같은 클래스 클립을 크로스페이드로 이어붙여 target_sec 길이로 만든다."""
    n_t, out, used, queue = int(target_sec * sr), None, [], ([first] if first else [])
    while out is None or len(out) < n_t:
        p = queue.pop(0) if queue else pool[int(rng.integers(len(pool)))]
        y, _ = sf.read(p, dtype="float32"); used.append(Path(p).stem)
        if out is None:
            out = y; ref = _rms(y); continue
        y = y * (ref / _rms(y))                       # 이음새의 음량 차이 완화
        k = min(int(rng.uniform(0.02, 0.1) * sr), len(out), len(y))
        w = np.linspace(0, 1, k, dtype=np.float32)
        out = np.concatenate([out[:-k], out[-k:] * (1 - w) + y[:k] * w, y[k:]])
    return out[:n_t], used
