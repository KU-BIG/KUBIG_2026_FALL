"""D007 계열 판정기 학습 (팀 D006 구조를 불러와 증강/SAM 옵션만 바꿔 재학습). 팀 detector_pkg 필요: --pkg <detector_pkg 폴더>
실행 예시는 run_experiments.sh 참고."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, soundfile as sf, torch, torch.nn as nn
from scipy import signal
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve

ap = argparse.ArgumentParser()
ap.add_argument('--pkg', required=True); ap.add_argument('--out', required=True)
ap.add_argument('--code', default=str(Path(__file__).resolve().parents[1] / '03_detector_diagnosis'))  # aug_chain.py, aug_eval.py 위치
ap.add_argument('--root', default='data')   # data/train, data/labels
ap.add_argument('--name', default='D007'); ap.add_argument('--epochs', type=int, default=30)
ap.add_argument('--patience', type=int, default=15); ap.add_argument('--workers', type=int, default=2)
ap.add_argument('--limit', type=int, default=0)             # 속도 시험용 샘플 수 제한
ap.add_argument('--snr_lo', type=float, default=None)       # 센 잡음: 예 -5
ap.add_argument('--reverb_p', type=float, default=0.0)      # 잔향 확률
ap.add_argument('--quant_p', type=float, default=0.0)       # 무작위 양자화 확률
ap.add_argument('--mid_eq_p', type=float, default=0.0)      # 100~1000 Hz 무작위 EQ 확률
ap.add_argument('--pad_mode', default=None)                 # 짧은 클립 패딩: noise
ap.add_argument('--sam', type=float, default=0.0)           # SAM rho (예 0.05), 0이면 끔
ap.add_argument('--samo_lam', type=float, default=0.0)   # 0이면 기존과 동일
ap.add_argument('--samo_k', type=int, default=4)
ap.add_argument('--samo_mr', type=float, default=0.7)
ap.add_argument('--samo_ms', type=float, default=0.2)
ap.add_argument('--samo_alpha', type=float, default=20.0)
ap.add_argument('--seed', type=int, default=42)
ap.add_argument('--tmax', type=int, default=0)   # 학습률 스케줄 길이(0이면 epochs). 모든 버전에 30을 쓰면 같은 스케줄
ap.add_argument('--crop_sec', type=float, default=None)   # 학습/추론 crop 길이(초), 예 2, 4, 6
ap.add_argument('--concat_p', type=float, default=0.0)    # 같은 클래스 클립을 이어붙여 긴 클립을 만들 확률 (0이면 끔)
ap.add_argument('--concat_min', type=float, default=6.0)  # 이어붙인 클립의 목표 길이 하한(초)
ap.add_argument('--concat_max', type=float, default=15.0) # 목표 길이 상한(초)
ap.add_argument('--clusters', default=None); ap.add_argument('--hold', type=int, default=-1)   # 군집 홀드아웃
a = ap.parse_args()
sys.path.insert(0, a.pkg); sys.path.insert(0, a.code)
import data as DD
import aug_chain as AC
from aasist import AASIST
from predict import score_one

ck0 = torch.load(f'{a.pkg}/models/D006/model.pt', map_location='cpu', weights_only=True)
cfg = copy.deepcopy(ck0['cfg']); cfg['name'] = a.name; cfg['optim']['epochs'] = a.epochs
if a.snr_lo is not None: cfg['train_aug']['noise']['snr_db'][0] = float(a.snr_lo)
if a.pad_mode: cfg['data']['pad_mode'] = a.pad_mode
if a.crop_sec: cfg['data']['crop_len'] = int(a.crop_sec * 16000)
dev = 'cuda' if torch.cuda.is_available() else 'cpu'

rows = [json.loads(l) for l in Path(f'{a.root}/labels/train_labels.jsonl').read_text(encoding='utf-8-sig').splitlines() if l.strip()]
ex = set(cfg['data']['exclude_ids']); rows = [r for r in rows if r['file_id'] not in ex]
ho = []
if a.hold >= 0:      # 군집 a.hold의 fake와 train real 15%를 학습과 검증에서 모두 뺀다
    cl = json.loads(Path(a.clusters).read_text())
    real_ids = [r['file_id'] for r in rows if r['label'] == 'real']
    ho_real = set(np.random.default_rng(0).choice(real_ids, size=int(0.15 * len(real_ids)), replace=False).tolist())
    ho_fake = {r['file_id'] for r in rows if r['label'] == 'fake' and cl.get(r['file_id']) == a.hold}
    hold_set = ho_real | ho_fake
    ho = [r for r in rows if r['file_id'] in hold_set]; rows = [r for r in rows if r['file_id'] not in hold_set]
    print('홀드아웃: real', len(ho_real), 'fake', len(ho_fake), flush=True)
y = np.array([1 if r['label'] == 'real' else 0 for r in rows])     # 1=real (score=logit1-logit0, 높을수록 real)
rng = np.random.default_rng(a.seed); tr_idx, val_idx = [], []
for c in (0, 1):
    idx = np.where(y == c)[0]; rng.shuffle(idx); n = int(len(idx) * cfg['data']['val_frac'])
    val_idx += idx[:n].tolist(); tr_idx += idx[n:].tolist()
if a.limit:
    rng.shuffle(tr_idx); tr_idx = tr_idx[:a.limit]
    vr = [i for i in val_idx if y[i] == 1][:max(30, a.limit // 20)]; vf = [i for i in val_idx if y[i] == 0][:max(30, a.limit // 20)]
    val_idx = vr + vf

def rd(fid):
    x, sr = sf.read(f"{a.root}/train/{fid}.wav", dtype='int16', always_2d=True); assert sr == 16000
    return x[:, 0].copy() if x.shape[1] == 1 else x.mean(1).astype(np.int16)
rd2 = rd
wv = {i: rd(rows[i]['file_id']) for i in sorted(set(tr_idx) | set(val_idx))}

def peq(x, f0, g, Q):
    A = 10 ** (g / 40); w0 = 2 * np.pi * f0 / 16000; al = np.sin(w0) / (2 * Q)
    b = np.array([1 + al * A, -2 * np.cos(w0), 1 - al * A]); d = np.array([1 + al / A, -2 * np.cos(w0), 1 - al / A])
    return signal.lfilter(b / d[0], d / d[0], x)

class AugWavs:      # TrainSet 앞단: (선택) 같은 클래스 이어붙이기, 잔향, EQ, 양자화를 에폭마다 새로 뽑음 (잡음은 TrainSet이 처리)
    def __init__(self, ws, seed, labs=None):
        self.w, self.seed, self.epoch = ws, seed, 0
        self.labs = np.asarray(labs if labs is not None else [0] * len(ws))
        self.pool = {c: np.where(self.labs == c)[0] for c in (0, 1)}      # 학습 클립만 사용 (val 섞이지 않음)
    def __len__(self): return len(self.w)
    @staticmethod
    def _rms(z): return float(np.sqrt(np.mean(z ** 2))) + 1e-8
    def _cat(self, i, r):          # 같은 라벨의 학습 클립을 크로스페이드로 이어붙여 목표 길이까지 늘림
        n_t = int(r.uniform(a.concat_min, a.concat_max) * 16000)
        z = self.w[i].astype(np.float32) / 32768.0
        if len(z) >= n_t: return z
        ref = self._rms(z); pool = self.pool[int(self.labs[i])]
        while len(z) < n_t:
            y = self.w[int(pool[int(r.integers(len(pool)))])].astype(np.float32) / 32768.0
            y = y * (ref / self._rms(y))
            k = min(int(r.uniform(0.02, 0.1) * 16000), len(z), len(y)); wt = np.linspace(0, 1, k, dtype=np.float32)
            z = np.concatenate([z[:-k], z[-k:] * (1 - wt) + y[:k] * wt, y[k:]])
        return z[:n_t]
    def __getitem__(self, i):
        x = self.w[i]
        if a.reverb_p <= 0 and a.quant_p <= 0 and a.mid_eq_p <= 0 and a.concat_p <= 0: return x
        r = np.random.default_rng((self.seed, 7, self.epoch, i))
        z = self._cat(i, r) if (a.concat_p > 0 and r.random() < a.concat_p) else x.astype(np.float32) / 32768.0
        if r.random() < a.reverb_p: z, _ = AC.op_reverb(z, 16000, r)
        if r.random() < a.mid_eq_p: z = peq(z, r.uniform(100, 1000), r.uniform(-6, 6), r.uniform(0.5, 1.0))
        if r.random() < a.quant_p:
            q = 2.0 ** (int(r.integers(8, 15)) - 1); z = np.round(z * q) / q
        return np.clip(np.round(z * 32768), -32768, 32767).astype(np.int16)

aug = AugWavs([wv[i] for i in tr_idx], a.seed, y[tr_idx])
tr = DD.TrainSet(aug, y[tr_idx].tolist(), cfg['data'], cfg.get('train_aug'), cfg.get('test_preproc'), a.seed)
vs = DD.FixedEvalSet([wv[i] for i in val_idx], y[val_idx].tolist(), cfg); yv = y[val_idx]

model = AASIST(**cfg['model']).to(dev); o = cfg['optim']
opt = torch.optim.AdamW(model.parameters(), lr=o['lr'], betas=tuple(o['betas']), weight_decay=o['weight_decay'])   # 종류는 추정
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=(a.tmax or a.epochs), eta_min=o['lr_min'])                         # 추정
lossf = nn.CrossEntropyLoss(weight=torch.tensor(o['class_weights'], dtype=torch.float32, device=dev))

C = None                                              # real 다중 중심(SAMO 근사): 학습되는 중심 K개, 임베딩 코사인 기준
if a.samo_lam > 0:
    with torch.no_grad():
        model.eval(); emb0, _lg0 = model(torch.zeros(2, cfg['data']['crop_len'], device=dev)); dim = emb0.shape[-1]
    C = nn.Parameter(torch.randn(a.samo_k, dim, device=dev)); opt.add_param_group({'params': [C], 'lr': o['lr'], 'weight_decay': 0.0})
    print('SAMO 중심:', tuple(C.shape), flush=True)

def total_loss(xb, yb):
    emb, lg = model(xb); loss = lossf(lg, yb)
    if C is not None:
        sim = torch.nn.functional.normalize(emb.float(), dim=-1) @ torch.nn.functional.normalize(C, dim=-1).T
        ms = sim.max(dim=1).values                   # 가장 가까운 중심과의 코사인
        real = (yb == 1).float()
        l = real * torch.nn.functional.softplus(a.samo_alpha * (a.samo_mr - ms)) + (1 - real) * torch.nn.functional.softplus(a.samo_alpha * (ms - a.samo_ms))
        loss = loss + a.samo_lam * l.mean()
    return loss

def step(xb, yb):
    opt.zero_grad(set_to_none=True)
    loss = total_loss(xb, yb); loss.backward()
    if a.sam > 0:                                    # SAM: 가중치를 기울기 방향으로 살짝 밀고 다시 기울기 계산
        ps = [p for p in model.parameters() if p.grad is not None]
        gn = torch.norm(torch.stack([p.grad.norm(2) for p in ps]), 2) + 1e-12; eps = []
        with torch.no_grad():
            for p in ps: e = a.sam * p.grad / gn; p.add_(e); eps.append(e)
        opt.zero_grad(set_to_none=True); total_loss(xb, yb).backward()
        with torch.no_grad():
            for p, e in zip(ps, eps): p.sub_(e)
    opt.step(); return float(loss.detach())

def eer_thr(sc, yy):
    fpr, tpr, thr = roc_curve(yy, sc); fnr = 1 - tpr; k = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[k] + fnr[k]) / 2), float(thr[k])

@torch.no_grad()
def val_eval():
    model.eval(); sc, ce = [], []
    for xb, yb in DataLoader(vs, batch_size=16):
        _, lg = model(xb.to(dev)); sc += (lg[:, 1] - lg[:, 0]).float().cpu().tolist(); ce.append(float(lossf(lg, yb.to(dev).long())))
    return round(eer_thr(np.array(sc), yv)[0], 4), float(np.mean(ce))

out = Path(a.out); out.mkdir(parents=True, exist_ok=True); last = out / 'last.pt'
start, best, bad, best_ep = 0, (9.0, 9e9), 0, 0
if last.exists():                                    # 끊겨도 같은 명령을 다시 실행하면 이어서 학습
    c = torch.load(last, map_location='cpu', weights_only=False)
    model.load_state_dict(c['model']); opt.load_state_dict(c['opt']); sched.load_state_dict(c['sched'])
    if C is not None and c.get('C') is not None: C.data.copy_(c['C'].to(dev))
    start, best, bad, best_ep = c['epoch'] + 1, tuple(c['best']), c['bad'], c['best_ep']; print('이어서 시작: epoch', start, flush=True)

for ep in range(start, a.epochs):
    t0 = time.time(); tr.epoch = ep; aug.epoch = ep; model.train(); tl = []
    dl = DataLoader(tr, batch_size=o['batch_size'], shuffle=True, num_workers=a.workers, drop_last=True,
                    generator=torch.Generator().manual_seed(a.seed + ep))
    for xb, yb in dl: tl.append(step(xb.to(dev), yb.to(dev).long()))
    sched.step(); torch.cuda.empty_cache(); eer, vl = val_eval(); torch.cuda.empty_cache()
    if (eer, vl) < best: best, bad, best_ep = (eer, vl), 0, ep; torch.save(model.state_dict(), out / 'best.pt')
    else: bad += 1
    torch.save(dict(C=(C.detach().cpu() if C is not None else None), model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(), epoch=ep, best=list(best), bad=bad, best_ep=best_ep), last)
    print(f'epoch {ep} loss {np.mean(tl):.4f} val_eer {eer} val_loss {vl:.4f} {time.time()-t0:.0f}s (best ep {best_ep})', flush=True)
    if bad >= a.patience: print('early stop'); break

model.load_state_dict(torch.load(out / 'best.pt', map_location=dev)); model.eval()   # 임계값: val의 multi-crop EER 지점
sc = np.array([score_one(model, wv[i].astype(np.float32) / 32768.0, cfg, 'multi', 5, dev) for i in val_idx])
eer, thr = eer_thr(sc, yv)
torch.save({'id': a.name, 'run': a.name, 'model': {k: v.cpu() for k, v in model.state_dict().items()},
            'cfg': cfg, 'threshold': thr, 'mode': 'multi', 'train_epoch': int(best_ep)}, out / 'model.pt')
if ho:
    from sklearn.metrics import roc_auc_score
    hs = np.array([score_one(model, rd2(r['file_id']).astype(np.float32) / 32768.0, cfg, 'multi', 5, dev) for r in ho])
    hy = np.array([1 if r['label'] == 'real' else 0 for r in ho]); pr = hs > thr
    res = dict(hold=a.hold, n_fake=int((hy == 0).sum()), n_real=int(hy.sum()), auc=round(float(roc_auc_score(hy, hs)), 4),
               real_recall=round(float(pr[hy == 1].mean()), 3), fake_recall=round(float((~pr[hy == 0]).mean()), 3))
    print('홀드아웃 결과', res, flush=True); (out / 'holdout.json').write_text(json.dumps(res))
print(f'완료: val EER(multi) {eer:.4f}, threshold {thr:.4f}, best epoch {best_ep}, 저장: {out / "model.pt"}')

