#!/bin/bash
# Overnight pipeline: train -> evaluate -> GIFs -> reels -> zip.
cd /content
cp /content/train.py /content/model.py /content/reel.py hideseek/
rm -rf runs/v1 train.log
python -u -m hideseek.train --minutes 330 --iters 100000 --n-envs 1024 --minibatch 8192 \
  --save-every 25 --out runs/v1 2>&1 | tee -a train.log
python -u /content/post.py
python -u -m hideseek.reel --run runs/v1 --out runs/v1/reel_a.mp4 --seed 0
python -u -m hideseek.reel --run runs/v1 --out runs/v1/reel_b.mp4 --seed 1
zip -qr results.zip runs/v1/metrics.csv runs/v1/curves.png runs/v1/gifs runs/v1/reel_a.mp4 \
  runs/v1/reel_b.mp4 runs/v1/latest.pt train.log
ls -lh results.zip runs/v1/*.mp4
echo PIPELINE_DONE
