#!/bin/bash
# Overnight pipeline, resume-safe: code from GitHub, checkpoints + logs on Google Drive.
# Re-running this after a dropped runtime continues from runs/v1/latest.pt.
set -e
cd /content
[ -d hide-seek-ppo ] || git clone -q https://github.com/Eeman1113/hide-seek-ppo
cd hide-seek-ppo && git pull -q
pip -q install imageio imageio-ffmpeg
D=/content/drive/MyDrive/hide-seek-ppo
mkdir -p "$D/runs"
[ -L runs ] || ln -s "$D/runs" runs
python -u -m hideseek.train --iters 5300 --n-envs 1024 --minibatch 8192 --save-every 50 \
  --out runs/v1 --resume 2>&1 | tee -a "$D/train.log"
PYTHONPATH=. python -u colab/post.py 2>&1 | tee -a "$D/post.log"
python -u -m hideseek.reel --run runs/v1 --out runs/v1/reel_a.mp4 --seed 0
python -u -m hideseek.reel --run runs/v1 --out runs/v1/reel_b.mp4 --seed 1
ls -lh runs/v1/*.mp4
echo PIPELINE_DONE
