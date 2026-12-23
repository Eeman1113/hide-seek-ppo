"""After training: curves, eval on every map, GIFs at several checkpoints."""
import glob, os
from hideseek.render import load_agents, play_episode, save_gif, plot_metrics, eval_on_map

run = "runs/v1"
print(plot_metrics(f"{run}/metrics.csv", f"{run}/curves.png"))
h, s, a, it = load_agents(f"{run}/latest.pt", "cuda")
print(f"final iter {it}, games played {(it + 1) * a['n_envs']:,}")
for mp in sorted(glob.glob("maps/*/*.txt")):
    print(f"{mp:28s} seen fraction {eval_on_map(h, s, a, mp, device='cuda'):.3f}", flush=True)
ckpts = sorted(glob.glob(f"{run}/ckpt/iter_*.pt"))
first = load_agents(ckpts[0], "cuda")
print(f"iter 0 policies on spiral: seen {eval_on_map(*first[:3], 'maps/eval/spiral.txt', device='cuda'):.3f}")
os.makedirs(f"{run}/gifs", exist_ok=True)
for p in [ckpts[0], ckpts[len(ckpts) // 4], ckpts[len(ckpts) // 2], ckpts[-1]]:
    hh, ss, aa, ii = load_agents(p, "cuda")
    for seed in (0, 1):
        print(save_gif(play_episode(hh, ss, aa, seed=seed, device="cuda"), f"{run}/gifs/iter{ii:05d}_seed{seed}.gif", title=f"iter {ii}"))
for mp in sorted(glob.glob("maps/*/*.txt")):
    name = os.path.basename(mp)[:-4]
    print(save_gif(play_episode(h, s, a, seed=0, device="cuda", map_path=mp), f"{run}/gifs/map_{name}.gif", title=name))
