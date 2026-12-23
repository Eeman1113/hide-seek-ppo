"""Build hide_and_seek_colab.ipynb with the package source embedded via %%writefile."""
import json

def code(src): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}
def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src}

cells = [md("# Hide and Seek Arena: PPO self-play\nA hider and a seeker, each a separate PPO policy, trained against each other in 2D grid arenas with random walls.\nRuntime: GPU.")]
cells.append(code("!nvidia-smi --query-gpu=name,memory.total --format=csv"))
cells.append(code("!pip -q install imageio imageio-ffmpeg"))
for f in ["__init__.py", "env.py", "model.py", "train.py", "render.py", "reel.py"]:
    src = open(f"hideseek/{f}").read()
    cells.append(code(f"%%writefile hideseek/{f}\n{src}" if f != "__init__.py" else "!mkdir -p hideseek\n!touch hideseek/__init__.py"))
import glob as _g
map_src = "!mkdir -p maps/train maps/eval\n"
cells.append(code(map_src.strip()))
for mp in sorted(_g.glob("maps/*/*.txt")):
    cells.append(code(f"%%writefile {mp}\n" + open(mp).read()))
cells.append(md("## Smoke test"))
cells.append(code("!python -m hideseek.train --iters 2 --n-envs 256 --out runs/smoke --save-every 1"))
cells.append(md("## Train (time-budgeted; resumable with --resume)"))
cells.append(code("!python -u -m hideseek.train --minutes 330 --iters 100000 --n-envs 1024 --minibatch 8192 --save-every 25 --out runs/v1 2>&1 | tee -a train.log"))
cells.append(md("## Watch the arms race"))
cells.append(code('''import glob, os
from IPython.display import Image, display
from hideseek.render import load_agents, play_episode, save_gif, plot_metrics
display(Image(plot_metrics("runs/v1/metrics.csv", "runs/v1/curves.png")))
from hideseek.render import eval_on_map
h, s, a, it = load_agents("runs/v1/latest.pt", "cuda")
for mp in sorted(glob.glob("maps/*/*.txt")):
    print(f"{mp:28s} seen fraction {eval_on_map(h, s, a, mp, device='cuda'):.3f}")
ckpts = sorted(glob.glob("runs/v1/ckpt/iter_*.pt"))
picks = sorted(set([ckpts[0]] + ckpts[len(ckpts)//4::max(1, len(ckpts)//4)] + [ckpts[-1]]))
os.makedirs("runs/v1/gifs", exist_ok=True)
for p in picks:
    h, s, a, it = load_agents(p, "cuda")
    for seed in (0, 1):
        out = save_gif(play_episode(h, s, a, seed=seed, device="cuda"), f"runs/v1/gifs/iter{it:05d}_seed{seed}.gif", title=f"iter {it}")
        print(out); display(Image(out))
# held-out maps the agents never trained on
for mp in sorted(glob.glob("maps/eval/*.txt")):
    name = os.path.basename(mp)[:-4]
    out = save_gif(play_episode(h, s, a, seed=0, device="cuda", map_path=mp), f"runs/v1/gifs/eval_{name}.gif", title=name)
    print(out); display(Image(out))'''))
cells.append(md("## Reels (1080x1920 MP4)"))
cells.append(code("!python -m hideseek.reel --run runs/v1 --out runs/v1/reel_a.mp4 --seed 0\n!python -m hideseek.reel --run runs/v1 --out runs/v1/reel_b.mp4 --seed 1"))
cells.append(code("!zip -qr results.zip runs/v1/metrics.csv runs/v1/curves.png runs/v1/gifs runs/v1/reel_a.mp4 runs/v1/reel_b.mp4 runs/v1/latest.pt train.log && ls -lh results.zip\nfrom google.colab import files\nfiles.download('results.zip')"))

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []},
      "kernelspec": {"display_name": "Python 3", "name": "python3"}}, "nbformat": 4, "nbformat_minor": 0}
json.dump(nb, open("hide_and_seek_colab.ipynb", "w"), indent=1)
print("cells:", len(cells))
