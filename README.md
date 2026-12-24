# Hide & Seek Arena (PPO self-play)

**Results, reels and the trained model:** https://eeman1113.github.io/hide-seek-ppo/results/

Two neural nets, a hider and a seeker, learn hide-and-seek by playing each
other millions of times on 15×15 grid arenas. They train on a mix of
procedural maps and hand-made ones, with random rotations and flips, so they
can play maps they have never seen, including ones you draw in the editor.

## Pieces
- `hideseek/env.py`: batched torch environment (thousands of arenas at once on GPU).
  Seeker has a 120° vision cone and is blindfolded for a 25-step head start;
  hider sees 360°. Reward is ±1 per step for seen / not seen (zero-sum).
- `hideseek/train.py`: PPO for both agents, with an opponent pool (30% of arenas
  play a past version of the rival), bf16 + channels_last, time budget (`--minutes`).
- `hideseek/render.py`: GIFs, curves, `eval_on_map`.
- `hideseek/reel.py`: 1080×1920 MP4 reel; picks the most dramatic episodes.
- `editor/index.html`: map editor, live at https://eeman1113.github.io/hide-seek-ppo/editor/. Save its text output
  as `maps/train/<name>.txt` to train on it or `maps/eval/<name>.txt` to test.
- `hide_and_seek_colab.ipynb`: self-contained Colab notebook (built by `make_notebook.py`).
- `colab/`: the scripts used to drive the overnight Colab run (`run.sh` is the pipeline).

## Run your own map with a trained model
```
python -m hideseek.render --ckpt runs/v1/latest.pt --map maps/eval/spiral.txt --out spiral.gif
```
