# 01 개발용 증강 평가셋

판정기가 99.9%인 dev에서 '진짜로 튼튼한지'를 보려고 만든 평가셋이에요 (학습에는 쓰지 않음).

1. `make_dev_aug_gaussian.py`: 가우시안 잡음, SNR 20/10/5 dB 무작위, 시드 2026
2. `make_dev_codec_variants.py`: MP3 64k, Opus 24k, 전화 대역(300-3400 Hz). ffmpeg 필요, 중간에 끊겨도 이어서 만듦
3. `eval_dev_variants.py`: 변형 dev별 real/fake recall

```bash
python prepare_data.py --zip <공식 zip> --out data --parts dev labels
python 01_dev_augmentation/make_dev_aug_gaussian.py --data-root data --out data/dev_aug
python 01_dev_augmentation/make_dev_codec_variants.py --data-root data
```
