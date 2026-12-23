"""Turn checkpoints into GIFs and training curves.

    python -m hideseek.render --ckpt runs/v1/latest.pt --out runs/v1/latest.gif
"""
import argparse
import csv

import torch
from PIL import Image, ImageDraw
from torch.distributions import Categorical

from .env import HideSeekEnv, MOVES, parse_map
from .model import ActorCritic

CELL, HEADER = 30, 34
BG, WALL, VIEW, GRID = (245, 242, 235), (52, 56, 66), (255, 214, 140), (225, 221, 212)
HIDER, SEEKER, SEEN_RING = (52, 120, 246), (230, 64, 64), (255, 40, 40)


def load_agents(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    size = ck["args"]["size"]
    nets = []
    for key in ("hider", "seeker"):
        net = ActorCritic(size).to(device)
        net.load_state_dict(ck[key])
        net.eval()
        nets.append(net)
    return nets[0], nets[1], ck["args"], ck["iter"]


@torch.no_grad()
def eval_on_map(hider, seeker, args, map_path, episodes=256, device="cpu"):
    """Average fraction of play time the hider is seen on one fixed map."""
    fixed = parse_map(open(map_path).read(), args["size"])
    env = HideSeekEnv(episodes, args["size"], args["max_steps"], args["prep_steps"],
                      fixed_map=fixed, device=device, seed=123)
    obs_h, obs_s = env.reset()
    seen = []
    for _ in range(env.T):
        a_h = Categorical(logits=hider(obs_h)[0]).sample()
        a_s = Categorical(logits=seeker(obs_s)[0]).sample()
        obs_h, obs_s, _, _, _, info = env.step(a_h, a_s)
        if info["play"]:
            seen.append(info["seen"].float().mean().item())
    return sum(seen) / len(seen)


@torch.no_grad()
def play_episode(hider, seeker, args, seed=0, greedy=False, device="cpu", map_path=None):
    """map_path: a '#'/'.' text map (e.g. from the editor); default is a random map."""
    fixed = parse_map(open(map_path).read(), args["size"]) if map_path else None
    env = HideSeekEnv(1, args["size"], args["max_steps"], args["prep_steps"],
                      fixed_map=fixed, device=device, seed=seed)
    obs_h, obs_s = env.reset()
    frames = [snapshot(env)]
    for _ in range(env.T):
        acts = []
        for net, obs in ((hider, obs_h), (seeker, obs_s)):
            logits, _ = net(obs)
            acts.append(logits.argmax(-1) if greedy else Categorical(logits=logits).sample())
        obs_h, obs_s, *_ = env.step(*acts)
        frames.append(snapshot(env))
    return frames


def snapshot(env):
    return {"walls": env.walls[0].cpu(), "view": env.view[0].cpu(), "hider": env.hider[0].item(),
            "seeker": env.seeker[0].item(), "facing": env.facing[0].item(),
            "seen": env.seen[0].item(), "t": env.t, "T": env.T, "prep": env.prep, "S": env.S}


def draw(fr, title=""):
    S = fr["S"]
    img = Image.new("RGB", (S * CELL, S * CELL + HEADER), BG)
    d = ImageDraw.Draw(img)
    for i in range(S * S):
        r, c = divmod(i, S)
        x0, y0 = c * CELL, r * CELL + HEADER
        box = [x0, y0, x0 + CELL - 1, y0 + CELL - 1]
        if fr["walls"][i]:
            d.rectangle(box, fill=WALL)
        elif fr["view"][i]:
            d.rectangle(box, fill=VIEW, outline=GRID)
        else:
            d.rectangle(box, outline=GRID)

    def centre(idx):
        r, c = divmod(idx, S)
        return c * CELL + CELL / 2, r * CELL + HEADER + CELL / 2

    pad = 5
    hx, hy = centre(fr["hider"])
    if fr["seen"]:
        d.ellipse([hx - CELL / 2 + 1, hy - CELL / 2 + 1, hx + CELL / 2 - 1, hy + CELL / 2 - 1],
                  outline=SEEN_RING, width=3)
    d.ellipse([hx - CELL / 2 + pad, hy - CELL / 2 + pad, hx + CELL / 2 - pad, hy + CELL / 2 - pad],
              fill=HIDER)
    sx, sy = centre(fr["seeker"])
    d.ellipse([sx - CELL / 2 + pad, sy - CELL / 2 + pad, sx + CELL / 2 - pad, sy + CELL / 2 - pad],
              fill=SEEKER)
    dr, dc = MOVES[fr["facing"]]
    d.line([sx, sy, sx + dc * CELL * 0.45, sy + dr * CELL * 0.45], fill=(255, 255, 255), width=3)

    phase = "PREP (seeker frozen)" if fr["t"] < fr["prep"] else ("SEEN" if fr["seen"] else "hidden")
    d.text((8, 10), f"{title}  step {fr['t']:3d}/{fr['T']}  {phase}", fill=(30, 30, 30))
    return img


def save_gif(frames, path, title="", ms=90):
    imgs = [draw(f, title) for f in frames]
    imgs += [imgs[-1]] * 10  # pause on the last frame
    imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=ms, loop=0)
    return path


def plot_metrics(csv_path, out_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with open(csv_path) as f:
        rows = list(csv.DictReader(f))
    it = [int(r["iter"]) for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(it, [float(r["seen_frac"]) for r in rows], color="#e64040")
    axes[0].set(title="Fraction of play time the hider is seen", xlabel="iteration", ylim=(0, 1))
    axes[1].plot(it, [float(r["h_ent"]) for r in rows], label="hider", color="#3478f6")
    axes[1].plot(it, [float(r["s_ent"]) for r in rows], label="seeker", color="#e64040")
    axes[1].set(title="Policy entropy", xlabel="iteration")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--map", default=None, help="text map from the editor")
    a = p.parse_args()
    hider, seeker, args, it = load_agents(a.ckpt)
    frames = play_episode(hider, seeker, args, seed=a.seed, greedy=a.greedy, map_path=a.map)
    print(save_gif(frames, a.out, title=f"iter {it}"))


if __name__ == "__main__":
    main()
