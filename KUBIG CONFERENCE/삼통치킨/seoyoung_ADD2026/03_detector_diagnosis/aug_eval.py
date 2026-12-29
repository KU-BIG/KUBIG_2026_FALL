"""학습 증강 후보 함수(train_aug): 원래 패딩과 DC를 제거해 클래스 지름길을 막고, 두 클래스에 같은 분포의 새 패딩과 체인을 적용."""
import numpy as np
import aug_chain as A

def strip_zeros(y):
    nz = np.flatnonzero(y != 0)
    return y[nz[0]:nz[-1] + 1] if len(nz) else y

def remove_dc(y): return (y - y.mean()).astype(np.float32)

def add_pad(y, sr, rng):
    lead = 0 if rng.random() < 0.3 else int(rng.uniform(0.02, 0.30) * sr)
    trail = 0 if rng.random() < 0.1 else int(rng.uniform(0.02, 0.30) * sr)
    return np.concatenate([np.zeros(lead, np.float32), y, np.zeros(trail, np.float32)])

def hf_shelf(y, sr, rng):
    g = float(rng.uniform(-3, 3))                       # 4 kHz 이상 ±3 dB (넓은 범위)
    hp = A.signal.sosfilt(A.signal.butter(2, 4000, "high", fs=sr, output="sos"), y)
    return (y + (10 ** (g / 20) - 1) * hp).astype(np.float32)

def train_aug(y, sr, rng, strength=1.0, use_hard=True):
    """real과 fake에 똑같이 적용. 홀드아웃(백색 잡음, Opus, 전화 대역)은 체인에서 제외."""
    y = remove_dc(strip_zeros(np.asarray(y, np.float32)))     # 원래 패딩 제거 + DC 제거 -> 클래스 지름길 차단
    if rng.random() < 0.3: y = hf_shelf(y, sr, rng)
    P = dict(reverb=0.3, noise=0.5, eq=0.3, codec=0.3, comp=0.3, clip=0.05, zero=0.0) if use_hard else \
        dict(reverb=0.0, noise=0.0, eq=0.3, codec=0.3, comp=0.3, clip=0.05, zero=0.0)
    y, _ = A.apply_chain(y, sr, rng, p=P, holdout={"white_noise", "opus", "telephone"}, strength=strength)
    return add_pad(y, sr, rng)                                 # 새 패딩 (두 클래스 동일 분포), peak는 체인이 무작위화
