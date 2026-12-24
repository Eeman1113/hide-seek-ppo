"""Mid-training look: frame strips of the latest checkpoint + held-out map scores."""
import glob, sys
from PIL import Image
from hideseek.render import load_agents, play_episode, draw, eval_on_map
from hideseek.reel import rollout_batch, drama, episode

h, s, a, it = load_agents("runs/v1/latest.pt", "cuda")
print(f"checkpoint iter {it}, games {(it + 1) * a['n_envs']:,}")
for mp in sorted(glob.glob("maps/*/*.txt")):
    print(f"  {mp:26s} seen {eval_on_map(h, s, a, mp, episodes=256, device='cuda'):.3f}")

def strip(frames, path, steps):
    imgs = [draw(frames[t], f"t{t}") for t in steps]
    w, hh = imgs[0].size
    out = Image.new("RGB", (w * 5, hh * ((len(imgs) + 4) // 5)), "white")
    for i, im in enumerate(imgs):
        out.paste(im, ((i % 5) * w, (i // 5) * hh))
    out.save(path)
    print("saved", path)

steps = [0, 20, 26, 32, 40, 50, 60, 70, 85, 100]
for name, mp in (("random", None), ("spiral", "maps/eval/spiral.txt"), ("bunker", "maps/eval/bunker.txt")):
    rec = rollout_batch(h, s, a, n=64, seed=7, map_path=mp, device="cuda")
    i = int(drama(rec).argmax())
    ep = episode(rec, i)
    frames = [{"walls": ep["walls"], "view": ep["view"][t], "hider": ep["hider"][t], "seeker": ep["seeker"][t],
               "facing": ep["facing"][t], "seen": ep["seen"][t], "t": t, "T": ep["T"], "prep": ep["prep"],
               "S": ep["S"]} for t in range(ep["T"] + 1)]
    strip(frames, f"/content/peek_{name}.png", steps)
