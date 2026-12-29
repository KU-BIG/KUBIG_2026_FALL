#!/usr/bin/env bash
# 학습 실험 명령 모음 (실제로 돌린 순서와 설정). 필요한 것:
#   PKG = 팀 detector_pkg 폴더 (predict.py, data.py, aasist.py, models/D006 포함), data/ = 대회 학습 데이터
#   GPU 1장 (Colab A100급에서 실행). 학습 스케줄은 모든 버전 --tmax 30으로 맞춰 비교함.
set -e
PKG=${PKG:-detector_pkg}
R=${R:-runs}
S=04_detector_training/train_d007.py

# 1) 증강 없는 재학습 기준선
python $S --pkg $PKG --out $R/D007_base --name D007_base --epochs 15 --tmax 30

# 2) B: 센 잡음(SNR -5까지) + 잔향 + 양자화 + 100~1000 Hz EQ
python $S --pkg $PKG --out $R/D007_B --name D007_B --epochs 12 --tmax 30 \
  --snr_lo -5 --reverb_p 0.3 --quant_p 0.2 --mid_eq_p 0.3

# 3) B + 짧은 클립 패딩을 잡음으로 (0 패딩 지름길 제거), 시드 0/1
python $S --pkg $PKG --out $R/D007_B_pad --name D007_B_pad --epochs 15 --tmax 30 \
  --snr_lo -5 --reverb_p 0.3 --quant_p 0.2 --mid_eq_p 0.3 --pad_mode noise
python $S --pkg $PKG --out $R/D007_B_pad_s1 --name D007_B_pad_s1 --epochs 15 --tmax 30 \
  --snr_lo -5 --reverb_p 0.3 --quant_p 0.2 --mid_eq_p 0.3 --pad_mode noise --seed 1

# 4) L6: 6초 crop 추가 / C6: 같은 클래스 이어붙이기까지
python $S --pkg $PKG --out $R --name L6 \
  --snr_lo -5 --reverb_p 0.3 --quant_p 0.2 --mid_eq_p 0.3 --pad_mode noise --crop_sec 6 --tmax 30
python $S --pkg $PKG --out $R/D007_C6 --name C6 \
  --snr_lo -5 --reverb_p 0.3 --quant_p 0.2 --mid_eq_p 0.3 --pad_mode noise \
  --crop_sec 6 --concat_p 0.5 --concat_min 6 --concat_max 15 --tmax 30 --epochs 20 --patience 8

# 5) SAM / SAMO (샤프니스를 줄이는 최적화) — B_pad 설정에 얹음
python $S --pkg $PKG --out $R/D007_B_sam --name B_sam \
  --snr_lo -5 --reverb_p 0.3 --quant_p 0.2 --mid_eq_p 0.3 --pad_mode noise --sam 0.05 --tmax 30 --epochs 20 --patience 8
python 04_detector_training/train_d007_samo.py --pkg $PKG --out $R/D007_B_samo --name B_samo \
  --snr_lo -5 --reverb_p 0.3 --quant_p 0.2 --mid_eq_p 0.3 --pad_mode noise --samo_lam 0.5 --samo_k 4 --tmax 30 --epochs 20 --patience 8

# 6) fake 군집 홀드아웃: fake를 KMeans로 묶어 한 군집을 학습에서 빼고, 처음 보는 fake 군집에서의 recall을 봄
python 04_detector_training/fake_cluster_holdout.py --emb emb/D006_train_emb.npz --out data/fake_clusters.json
python $S --pkg $PKG --out $R/H0 --name H0 --epochs 15 --tmax 30 --pad_mode noise --clusters data/fake_clusters.json --hold 0
