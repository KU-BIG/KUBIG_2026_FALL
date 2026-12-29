"""Data loading, train/val split, augmentation and deterministic test preprocessing.

Preprocessing keys (config `test_preproc`, applied identically at train AND test time
unless marked legacy):
  lufs_norm: float      integrated-loudness normalisation to this LUFS (BS.1770, pyloudnorm)
  dither_dbfs: float    add TPDF noise with this RMS level (dBFS) after normalisation
  vad_trim: bool        (legacy D002, test only) energy-VAD trim of leading/trailing silence
  rms_norm_db: float    (legacy D002, test only) RMS normalisation

Train-only augmentation (config `train_aug`):
  rand_trim_sec: [lo, hi]   cut U(lo, hi) s from EACH end (raw, not VAD based)
  rand_pad_sec: [lo, hi]    then add U(lo, hi) s of noise at EACH end
  pad_noise_db: [lo, hi]    RMS level (dBFS) of that pad noise, U(lo, hi)
  vad_trim_p, trim_extra_ms, random_rms_db   (legacy D002)
  noise: {p, snr_db: [lo, hi], beta: [[lo, hi], ...], bandpass_p}
                            synthetic coloured noise (spectrum ~ f^beta) added before
                            normalisation at SNR ~ U(lo, hi) dB w.r.t. whole-clip RMS (D006)
  pre_crop_sec: float       (D008/D009, speed) random window of this length taken first if the
                            clip is longer, so heavy augmentations never run on long clips
  seg: {p, sec: [lo, hi]}   (D008) with prob p keep only a random U(lo, hi) s segment of the raw
                            clip (applied first), so clip length / tiling stops being a cue
  master: {p, peak_db: [lo, hi], limit_p, drive_db: [lo, hi], requant}
                            (D008) "mastering" chain applied after noise, before normalisation:
                            peak-normalise to U(peak_db) dBFS; with prob limit_p drive the clip
                            by U(drive_db) dB into a tanh soft limiter (then re-peak); optionally
                            re-quantise to 16 bit. Mimics loud / peak-normalised / limited eval audio.
  rawboost: {p, algos: [1, 2, 3, 12, ...]}
                            (D008) RawBoost (Tak et al., ICASSP 2022), default parameters of the
                            official repo: 1 = LnL convolutive (linear + non-linear) channel noise,
                            2 = ISD impulsive signal-dependent noise, 3 = SSI stationary coloured
                            additive noise (SNR 10-40 dB), 12 = 1 then 2. One algo drawn per clip.
  rir: {p, rt60: [lo, hi], drr_db: [lo, hi]}
                            (D008) synthetic room impulse response (exponentially decaying noise,
                            RT60 ~ U(rt60) s, direct-to-reverberant ratio ~ U(drr_db) dB), applied
                            right after `seg` (room acoustics come before noise / channel effects).
                            No external RIR data is used.
  codec: {p, list: [mp3, aac, opus, mulaw, ...]}
                            (D008) ffmpeg encode/decode round trip with a random bitrate
                            (CODECS table). Needs ffmpeg on PATH (or imageio-ffmpeg).

Length fitting (config `data.pad_mode`):
  repeat : tile short clips (original AASIST)
  zero   : zero pad
  noise  : pad with white noise at `data.pad_noise_db` (train: random level in range and
           random placement of the clip; test: mean level, clip at offset 0)
"""
import json
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parents[1]
SR = 16000
LABEL2ID = {'fake': 0, 'real': 1}          # logits[:, 1] = real -> score = logit_real - logit_fake
FRAME, HOP = 400, 160
_METER = None


def read_labels(split):
    path = ROOT / 'data' / 'labels' / f'{split}_labels.jsonl'
    return [{'file_id': r['file_id'], 'label': r['label']}
            for r in map(json.loads, filter(str.strip, path.read_text(encoding='utf-8-sig').splitlines()))]


def load_audio(split, file_ids, audio_dir=None):
    d = Path(audio_dir) if audio_dir else ROOT / 'data' / split
    out = []
    for fid in file_ids:
        x, sr = sf.read(str(d / f'{fid}.wav'), dtype='int16', always_2d=True)
        assert sr == SR, (fid, sr)
        out.append(x.mean(axis=1).astype(np.int16) if x.shape[1] > 1 else x[:, 0].copy())
    return out


def train_val_split(rows, val_frac, seed, exclude=()):
    """Stratified split of the official train partition into train / val."""
    rows = [r for r in rows if r['file_id'] not in set(exclude)]
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for lab in ('real', 'fake'):
        idx = [i for i, r in enumerate(rows) if r['label'] == lab]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_frac))
        va += [rows[i] for i in idx[:n_val]]
        tr += [rows[i] for i in idx[n_val:]]
    return tr, va


# ---------------------------------------------------------------- signal ops
def det_rng(x):
    """Deterministic per-sample RNG (test-time dither / pad noise reproducible, sample-independent)."""
    return np.random.default_rng(zlib.crc32(np.ascontiguousarray(x[:SR]).tobytes()) ^ len(x))


def vad_bounds(x):
    """Energy VAD (same rule as the EDA): frame is voiced if > max(max_db-40, -60 dBFS)."""
    if len(x) < FRAME:
        return 0, len(x)
    n = 1 + (len(x) - FRAME) // HOP
    idx = np.arange(FRAME)[None, :] + HOP * np.arange(n)[:, None]
    db = 10 * np.log10(np.mean(x[idx] ** 2, axis=1) + 1e-12)
    v = np.where(db > max(db.max() - 40.0, -60.0))[0]
    if len(v) == 0:
        return 0, len(x)
    return int(v[0] * HOP), int(min(len(x), v[-1] * HOP + FRAME))


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def set_rms_db(x, target_db):
    y = x * (10 ** ((target_db - rms_db(x)) / 20))
    return np.clip(y, -1.0, 1.0)


def lufs_normalize(x, target):
    global _METER
    if _METER is None:
        import pyloudnorm as pyln
        _METER = pyln.Meter(SR)
    loud = -np.inf
    if len(x) >= int(0.4 * SR):
        try:
            loud = _METER.integrated_loudness(x.astype(np.float64))
        except Exception:
            pass
    if not np.isfinite(loud):          # too short / fully gated -> RMS as proxy
        loud = rms_db(x)
    return np.clip(x * (10 ** ((target - loud) / 20)), -1.0, 1.0)


def white(n, level_db, rng):
    return (rng.standard_normal(n) * 10 ** (level_db / 20)).astype(np.float32)


def tpdf(n, level_db, rng):
    u = rng.uniform(-1, 1, n) + rng.uniform(-1, 1, n)          # var = 2/3
    return (u * (10 ** (level_db / 20) / np.sqrt(2 / 3))).astype(np.float32)


def colored_noise(n, rng, betas, bandpass_p=0.0):
    """Synthetic non-speech noise with power spectrum ~ f^beta (beta=0 white, -1 pink, -2 brown,
    +1 blue); beta drawn uniformly from one of the `betas` ranges. Optional random band-pass.
    Returned at unit RMS."""
    lo, hi = betas[int(rng.integers(len(betas)))]
    beta = rng.uniform(lo, hi)
    spec = np.fft.rfft(rng.standard_normal(n))
    f = np.fft.rfftfreq(n, 1 / SR)
    f[0] = f[1] if n > 1 else 1.0
    spec *= f ** (beta / 2)
    if rng.random() < bandpass_p:
        lc, hc = rng.uniform(50, 1000), rng.uniform(2000, 8000)
        spec[(f < lc) | (f > hc)] = 0
    y = np.fft.irfft(spec, n)
    return (y / (np.sqrt(np.mean(y ** 2)) + 1e-12)).astype(np.float32)


def add_noise_snr(x, rng, cfg):
    """Additive synthetic noise at SNR ~ U(snr_db) w.r.t. whole-clip RMS (same definition as S5)."""
    snr = rng.uniform(*cfg['snr_db'])
    level = rms_db(x) - snr
    return x + colored_noise(len(x), rng, cfg['beta'], cfg.get('bandpass_p', 0.0)) * (10 ** (level / 20))


def peak_normalize(x, peak_db):
    return x * (10 ** (peak_db / 20) / (np.max(np.abs(x)) + 1e-9))


def master_chain(x, rng, cfg):
    """Random loudness mastering (D008): peak-normalise, optional tanh limiter, 16-bit requant."""
    peak = rng.uniform(*cfg.get('peak_db', [-6.0, -0.1]))
    if rng.random() < cfg.get('limit_p', 0.0):
        x = np.tanh(peak_normalize(x, -6.0) * 10 ** (rng.uniform(*cfg.get('drive_db', [0.0, 12.0])) / 20))
    x = np.clip(peak_normalize(x, peak), -1.0, 1.0)
    if cfg.get('requant', True):
        x = np.round(x * 32767.0) / 32767.0
    return x.astype(np.float32)


# ---------------------------------------------------------------- RawBoost (D008)
_RB = dict(nBands=5, minF=20, maxF=8000, minBW=100, maxBW=1000, minCoeff=10, maxCoeff=100,
           minG=0, maxG=0, minBiasLinNonLin=5, maxBiasLinNonLin=20, N_f=5, P=10, g_sd=2, SNRmin=10, SNRmax=40)


def _norm_peak(x, always):
    m = np.max(np.abs(x)) + 1e-12
    return x / m if (always or m > 1) else x


def _notch_coeffs(rng, nBands, minF, maxF, minBW, maxBW, minCoeff, maxCoeff, minG, maxG):
    from scipy import signal
    b = np.array([1.0])
    for _ in range(nBands):
        fc, bw = rng.uniform(minF, maxF), rng.uniform(minBW, maxBW)
        c = int(rng.integers(minCoeff, maxCoeff + 1))
        c += 1 - c % 2                                     # odd number of taps
        f1, f2 = max(fc - bw / 2, 1e-3), min(fc + bw / 2, SR / 2 - 1e-3)
        if f2 <= f1:
            continue
        b = np.convolve(signal.firwin(c, [f1, f2], window='hamming', fs=SR), b)
    _, h = signal.freqz(b, 1, fs=SR)
    g = rng.uniform(min(minG, maxG), max(minG, maxG))      # official code passes minG > maxG for i >= 1
    return 10 ** (g / 20) * b / (np.max(np.abs(h)) + 1e-12)


def _band(rng, minG, maxG):
    k = _RB
    return _notch_coeffs(rng, k['nBands'], k['minF'], k['maxF'], k['minBW'], k['maxBW'],
                         k['minCoeff'], k['maxCoeff'], minG, maxG)


def rb_lnl(x, rng):
    from scipy import signal
    k, y = _RB, np.zeros_like(x, dtype=np.float64)
    minG, maxG = k['minG'], k['maxG']
    for i in range(k['N_f']):
        if i == 1:
            minG, maxG = minG - k['minBiasLinNonLin'], maxG - k['maxBiasLinNonLin']
        y = y + signal.oaconvolve(np.power(x, i + 1), _band(rng, minG, maxG))[:len(x)]   # == lfilter(b, 1, .), faster
    return _norm_peak(y - y.mean(), True)


def rb_isd(x, rng):
    y = x.astype(np.float64).copy()
    n = int(len(x) * rng.uniform(0, _RB['P']) / 100)
    p = rng.permutation(len(x))[:n]
    y[p] = x[p] + _RB['g_sd'] * x[p] * (2 * rng.random(n) - 1) * (2 * rng.random(n) - 1)
    return _norm_peak(y, False)


def rb_ssi(x, rng):
    from scipy import signal
    noise = _norm_peak(signal.oaconvolve(rng.standard_normal(len(x)), _band(rng, _RB['minG'], _RB['maxG']))[:len(x)], True)
    snr = rng.uniform(_RB['SNRmin'], _RB['SNRmax'])
    noise = noise / (np.linalg.norm(noise) + 1e-12) * np.linalg.norm(x) / 10 ** (0.05 * snr)
    return x + noise


def rawboost(x, rng, cfg):
    algo = cfg.get('algos', [1, 2, 3, 12])
    algo = algo[int(rng.integers(len(algo)))]
    if algo == 1:
        y = rb_lnl(x, rng)
    elif algo == 2:
        y = rb_isd(x, rng)
    elif algo == 3:
        y = rb_ssi(x, rng)
    elif algo == 12:
        y = rb_isd(rb_lnl(x, rng), rng)
    else:
        raise ValueError(f'unknown RawBoost algo {algo}')
    return np.clip(y, -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- synthetic RIR (D008)
def synth_rir(rng, rt60, drr_db):
    """Exponentially decaying Gaussian noise tail (-60 dB at rt60) + unit direct path."""
    n = int(rt60 * SR * 1.2)
    t = np.arange(n) / SR
    tail = rng.standard_normal(n) * np.exp(-6.9 * t / rt60)
    tail[:int(rng.uniform(0.002, 0.02) * SR)] = 0           # pre-delay before reflections
    tail *= 10 ** (-drr_db / 20) / (np.sqrt(np.sum(tail ** 2)) + 1e-12)
    tail[0] += 1.0
    return tail


def add_reverb(x, rng, cfg):
    from scipy.signal import fftconvolve
    h = synth_rir(rng, rng.uniform(*cfg.get('rt60', [0.15, 1.0])), rng.uniform(*cfg.get('drr_db', [-5.0, 10.0])))
    y = fftconvolve(x, h)[:len(x)]
    return np.clip(y * (np.max(np.abs(x)) / (np.max(np.abs(y)) + 1e-12)), -1.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------- codec round trip (D008)
# name: (encoder, container, kbps range or None, encode sample rate)
CODECS = {
    'mp3':    ('libmp3lame', 'mp3', (24, 128), 16000),
    'aac':    ('aac', 'adts', (24, 96), 16000),
    'opus':   ('libopus', 'ogg', (12, 48), 16000),
    'vorbis': ('libvorbis', 'ogg', (32, 96), 16000),
    'mulaw':  ('pcm_mulaw', 'wav', None, 8000),        # telephone: 8 kHz G.711
    'alaw':   ('pcm_alaw', 'wav', None, 8000),
}
_FFMPEG = None
_CODEC_WARNED = set()


def ffmpeg_bin():
    global _FFMPEG
    if _FFMPEG is None:
        import shutil
        _FFMPEG = shutil.which('ffmpeg')
        if _FFMPEG is None:
            try:
                import imageio_ffmpeg
                _FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
            except ImportError:
                raise RuntimeError('codec augmentation needs ffmpeg (apt install ffmpeg / pip install imageio-ffmpeg)')
    return _FFMPEG


def codec_roundtrip(x, rng, cfg):
    import subprocess
    names = cfg.get('list', ['mp3', 'aac', 'opus', 'mulaw'])
    enc, fmt, kbps, esr = CODECS[names[int(rng.integers(len(names)))]]
    pcm = (np.clip(x, -1, 1) * 32767).astype('<i2').tobytes()
    ff = [ffmpeg_bin(), '-nostdin', '-loglevel', 'error']
    cmd = ff + ['-f', 's16le', '-ar', str(SR), '-ac', '1', '-i', 'pipe:0', '-ar', str(esr), '-c:a', enc]
    if kbps:
        cmd += ['-b:a', f'{int(rng.integers(kbps[0], kbps[1] + 1))}k']
    try:
        coded = subprocess.run(cmd + ['-f', fmt, 'pipe:1'], input=pcm, capture_output=True, check=True).stdout
        dec = subprocess.run(ff + ['-i', 'pipe:0', '-f', 's16le', '-ar', str(SR), '-ac', '1', 'pipe:1'],
                             input=coded, capture_output=True, check=True).stdout
    except subprocess.CalledProcessError as e:            # codec unavailable in this ffmpeg build
        if enc not in _CODEC_WARNED:
            _CODEC_WARNED.add(enc)
            print(f'[warn] codec {enc} failed, clip left unchanged: {e.stderr.decode()[:200]}', flush=True)
        return x
    y = np.frombuffer(dec, dtype='<i2').astype(np.float32) / 32768.0
    return np.pad(y, (0, max(0, len(x) - len(y))))[:len(x)] if len(y) else x


def fit_length(x, n, pad_mode='repeat', start=0, rng=None, noise_db=-65.0, offset=0):
    if len(x) >= n:
        return x[start:start + n]
    if pad_mode == 'repeat':
        return np.tile(x, int(np.ceil(n / max(len(x), 1))))[:n]
    if pad_mode == 'noise':
        y = white(n, noise_db, rng if rng is not None else det_rng(x))
        y[offset:offset + len(x)] = x
        return y
    return np.pad(x, (0, n - len(x)))


def pad_noise_db(dcfg):
    r = dcfg.get('pad_noise_db', [-70, -60])
    return float(np.mean(r)) if isinstance(r, (list, tuple)) else float(r)


def test_preprocess(x, cfg, rng=None):
    """Deterministic per-sample preprocessing used at val/test time (rule 7 compliant)."""
    if cfg.get('vad_trim'):
        s, e = vad_bounds(x)
        if e - s >= SR // 4:
            x = x[s:e]
    if cfg.get('rms_norm_db') is not None:
        x = set_rms_db(x, cfg['rms_norm_db'])
    if cfg.get('lufs_norm') is not None:
        x = lufs_normalize(x, cfg['lufs_norm'])
    if cfg.get('dither_dbfs') is not None:
        x = x + tpdf(len(x), cfg['dither_dbfs'], rng if rng is not None else det_rng(x))
    return x.astype(np.float32)


def stress(x, kind):
    """Dev-time perturbations used to measure reliance on recording shortcuts."""
    if kind in ('trim', 'loudnorm_trim'):
        s, e = vad_bounds(x)
        if e - s >= SR // 4:
            x = x[s:e]
    if kind in ('loudnorm', 'loudnorm_trim'):
        x = set_rms_db(x, -30.0)
    return x


def eval_input(x, cfg, crop, start=0):
    """Fit an already-preprocessed test signal to `crop` samples (deterministic)."""
    d = cfg['data']
    return fit_length(x, crop, d['pad_mode'], start, rng=det_rng(x), noise_db=pad_noise_db(d), offset=0)


# ---------------------------------------------------------------- datasets
class TrainSet(Dataset):
    def __init__(self, wavs, labels, data_cfg, aug, preproc, seed):
        self.wavs, self.labels = wavs, labels
        self.d, self.aug, self.pre, self.seed = data_cfg, aug or {}, preproc or {}, seed
        self.crop_len, self.pad_mode = data_cfg['crop_len'], data_cfg['pad_mode']
        self.epoch = 0

    def __len__(self):
        return len(self.wavs)

    def __getitem__(self, i):
        rng = np.random.default_rng((self.seed, self.epoch, i))
        x = self.wavs[i].astype(np.float32) / 32768.0
        a, p = self.aug, self.pre
        # speed (D008/D009): cut long clips to a random `pre_crop_sec` window BEFORE the heavy
        # augmentations; the final crop is crop_len anyway, so only the LUFS context changes
        if a.get('pre_crop_sec'):
            n = int(a['pre_crop_sec'] * SR)
            if len(x) > n:
                s = int(rng.integers(0, len(x) - n + 1))
                x = x[s:s + n]
        # random segment length (D008)
        sg = a.get('seg')
        if sg and rng.random() < sg.get('p', 1.0):
            n = int(rng.uniform(*sg['sec']) * SR)
            if len(x) > n >= SR // 4:
                s = int(rng.integers(0, len(x) - n + 1))
                x = x[s:s + n]
        # synthetic room reverberation (D008)
        rv = a.get('rir')
        if rv and rng.random() < rv.get('p', 1.0):
            x = add_reverb(x, rng, rv)
        # random raw trim of both ends (D004/D005)
        if a.get('rand_trim_sec'):
            lo, hi = a['rand_trim_sec']
            s, e = int(rng.uniform(lo, hi) * SR), int(rng.uniform(lo, hi) * SR)
            if len(x) - s - e >= SR // 2:
                x = x[s:len(x) - e]
        # legacy D002 augmentation
        if a.get('vad_trim_p', 0) > 0 and rng.random() < a['vad_trim_p']:
            s, e = vad_bounds(x)
            extra = int(a.get('trim_extra_ms', 0) * SR / 1000)
            if extra:
                s += int(rng.integers(0, extra + 1))
                e -= int(rng.integers(0, extra + 1))
            if e - s >= SR // 4:
                x = x[s:e]
        if a.get('random_rms_db'):
            lo, hi = a['random_rms_db']
            x = set_rms_db(x, rng.uniform(lo, hi))
        # additive noise (D006): applied to the raw clip BEFORE normalisation, so the train
        # pipeline matches "noisy wav -> LUFS -> dither" at test time
        nz = a.get('noise')
        if nz and rng.random() < nz.get('p', 1.0):
            x = add_noise_snr(x, rng, nz)
        # RawBoost then codec (D008): channel / transmission effects on the noisy recording
        rb = a.get('rawboost')
        if rb and rng.random() < rb.get('p', 1.0):
            x = rawboost(x, rng, rb)
        cd = a.get('codec')
        if cd and rng.random() < cd.get('p', 1.0):
            x = codec_roundtrip(x, rng, cd)
        # loudness mastering (D008): after noise (noise is part of the "recording"), before LUFS
        ms = a.get('master')
        if ms and rng.random() < ms.get('p', 1.0):
            x = master_chain(x, rng, ms)
        # shared train/test preprocessing (level normalisation BEFORE padding so pad level
        # does not encode the original loudness)
        if p.get('lufs_norm') is not None:
            x = lufs_normalize(x, p['lufs_norm'])
        nlo, nhi = (self.d.get('pad_noise_db') or a.get('pad_noise_db') or [-70, -60])
        if a.get('rand_pad_sec'):
            lo, hi = a['rand_pad_sec']
            lvl = rng.uniform(nlo, nhi)
            x = np.concatenate([white(int(rng.uniform(lo, hi) * SR), lvl, rng), x,
                                white(int(rng.uniform(lo, hi) * SR), lvl, rng)])
        if p.get('dither_dbfs') is not None:
            x = x + tpdf(len(x), p['dither_dbfs'], rng)
        if len(x) > self.crop_len:
            x = fit_length(x, self.crop_len, self.pad_mode, int(rng.integers(0, len(x) - self.crop_len + 1)))
        else:
            off = int(rng.integers(0, self.crop_len - len(x) + 1)) if self.pad_mode == 'noise' else 0
            x = fit_length(x, self.crop_len, self.pad_mode, 0, rng=rng, noise_db=rng.uniform(nlo, nhi), offset=off)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), self.labels[i]


class FixedEvalSet(Dataset):
    """First-crop evaluation (original AASIST protocol), batched."""

    def __init__(self, wavs, labels, cfg):
        self.wavs, self.labels, self.cfg = wavs, labels, cfg

    def __len__(self):
        return len(self.wavs)

    def __getitem__(self, i):
        x = test_preprocess(self.wavs[i].astype(np.float32) / 32768.0, self.cfg.get('test_preproc') or {})
        return torch.from_numpy(eval_input(x, self.cfg, self.cfg['data']['crop_len']).astype(np.float32)), self.labels[i]
