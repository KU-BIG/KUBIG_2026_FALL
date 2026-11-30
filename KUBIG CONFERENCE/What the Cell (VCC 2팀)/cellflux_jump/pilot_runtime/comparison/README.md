# Pilot image comparison

Fixed grayscale 0-255: each sample PNG has control/generated/treated rows and channels 0-4. overview_channel0.png shows all 10 cases for channel 0 only. channel_statistics.csv contains 150 channel-level rows. The control rows repeat two unique controls; do not treat them as ten independent controls. Raw clipping and exact-copy checks are in comparison_summary.json. No quality pass threshold or biological performance claim is made.

Reproduce: use the model environment with matplotlib==3.10.8 and run scripts/compare_pilot.py from any directory. This uses CPU only.
