"""Vertical 1080x1920 MP4 reels of the agents, with smooth motion between steps.

    python -m hideseek.reel --run runs/v1 --out runs/v1/reel.mp4

Picks the most dramatic episode (chases, escapes, close calls) out of a batch
for every checkpoint it shows, so the reel is never a dull episode.
"""
import argparse
import glob
import os

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from torch.distributions import Categorical

from .env import MOVES, HideSeekEnv, parse_map
from .render import load_agents

W, H = 1080, 1920
BOARD = 960
BX, BY = (W - BOARD) // 2, 500
BG, FLOOR, GRID, WALL = (11, 13, 19), (24, 29, 38), (34, 40, 52), (214, 221, 231)
VIEW, SEEK, HIDE = (255, 214, 120), (255, 72, 72), (60, 150, 255)
TEXT, DIM = (242, 244, 248), (130, 140, 156)


def font(size, bold=True):
    import matplotlib
    d = os.path.join(os.path.dirname(matplotlib.__file__), "mpl-data", "fonts", "ttf")
    return ImageFont.truetype(os.path.join(d, "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"), size)


F_TITLE, F_SUB, F_CHIP, F_SMALL, F_HUGE = font(76), font(44), font(40), font(34, False), font(96)


@torch.no_grad()
def rollout_batch(hider, seeker, args, n=64, seed=0, map_path=None, device="cpu"):
    fixed = parse_map(open(map_path).read(), args["size"]) if map_path else None
    env = HideSeekEnv(n, args["size"], args["max_steps"], args["prep_steps"],
                      fixed_map=fixed, device=device, seed=seed)
    obs_h, obs_s = env.reset()
    rec = {k: [] for k in ("hider", "seeker", "facing", "view", "seen")}

    def snap():
        for k in rec:
            rec[k].append(getattr(env, k).cpu())

    snap()
    for _ in range(env.T):
        a_h = Categorical(logits=hider(obs_h)[0]).sample()
        a_s = Categorical(logits=seeker(obs_s)[0]).sample()
        obs_h, obs_s, *_ = env.step(a_h, a_s)
        snap()
    out = {k: torch.stack(v) for k, v in rec.items()}  # [T+1, n, ...]
    out.update(walls=env.walls.cpu(), S=env.S, T=env.T, prep=env.prep)
    return out


def drama(rec):
    """Score each episode: chases and escapes are good, a balanced outcome is good."""
    seen = rec["seen"][rec["prep"]:].float()
    frac = seen.mean(0)
    escapes = ((seen[:-1] == 1) & (seen[1:] == 0)).sum(0).float()
    spots = ((seen[:-1] == 0) & (seen[1:] == 1)).sum(0).float()
    balance = 1 - (frac - 0.45).abs() * 2
    return escapes.clamp(max=4) * 2 + spots.clamp(max=4) + balance * 4


def episode(rec, i):
    return {"walls": rec["walls"][i].numpy(), "hider": rec["hider"][:, i].numpy(),
            "seeker": rec["seeker"][:, i].numpy(), "facing": rec["facing"][:, i].numpy(),
            "view": rec["view"][:, i].numpy(), "seen": rec["seen"][:, i].numpy(),
            "S": rec["S"], "T": rec["T"], "prep": rec["prep"]}


def board_base(ep):
    S, cell = ep["S"], BOARD / ep["S"]
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([BX - 14, BY - 14, BX + BOARD + 14, BY + BOARD + 14], 22, fill=(18, 22, 30))
    for i in range(S * S):
        r, c = divmod(i, S)
        x0, y0 = BX + c * cell, BY + r * cell
        if ep["walls"][i]:
            d.rounded_rectangle([x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1], 6, fill=WALL)
        else:
            d.rectangle([x0, y0, x0 + cell, y0 + cell], fill=FLOOR, outline=GRID)
    return img


def centre(idx, S):
    cell = BOARD / S
    r, c = divmod(int(idx), S)
    return BX + c * cell + cell / 2, BY + r * cell + cell / 2


def ease(a):
    return a * a * (3 - 2 * a)


def draw_frame(base, ep, t, a, title, subtitle, hidden_so_far):
    """Frame between step t and t+1 at fraction a."""
    S, cell = ep["S"], BOARD / ep["S"]
    t1 = min(t + 1, ep["T"])
    img = base.copy()
    over = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    view = ep["view"][t1 if a > 0.5 else t]
    for i in np.flatnonzero(view):
        r, c = divmod(int(i), S)
        x0, y0 = BX + c * cell, BY + r * cell
        d.rectangle([x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1], fill=VIEW + (150,))

    e = ease(a)
    hx0, hy0 = centre(ep["hider"][t], S); hx1, hy1 = centre(ep["hider"][t1], S)
    sx0, sy0 = centre(ep["seeker"][t], S); sx1, sy1 = centre(ep["seeker"][t1], S)
    hx, hy = hx0 + (hx1 - hx0) * e, hy0 + (hy1 - hy0) * e
    sx, sy = sx0 + (sx1 - sx0) * e, sy0 + (sy1 - sy0) * e

    # hider trail
    for k in range(1, 8):
        tk = t - k
        if tk < 0:
            break
        px, py = centre(ep["hider"][tk], S)
        rad = cell * 0.18 * (1 - k / 9)
        d.ellipse([px - rad, py - rad, px + rad, py + rad], fill=HIDE + (int(120 * (1 - k / 8)),))

    seen = bool(ep["seen"][t1 if a > 0.5 else t])
    prep = t < ep["prep"]
    r = cell * 0.36
    for glow, alpha in ((1.9, 40), (1.45, 70)):
        d.ellipse([hx - r * glow, hy - r * glow, hx + r * glow, hy + r * glow],
                  fill=(SEEK if seen else HIDE) + (alpha,))
        d.ellipse([sx - r * glow, sy - r * glow, sx + r * glow, sy + r * glow],
                  fill=SEEK + (alpha // (3 if prep else 1),))
    img.paste(over, (0, 0), over)
    d = ImageDraw.Draw(img)
    d.ellipse([hx - r, hy - r, hx + r, hy + r], fill=HIDE, outline=(255, 255, 255) if seen else None,
              width=5)
    d.ellipse([sx - r, sy - r, sx + r, sy + r], fill=(120, 50, 50) if prep else SEEK)
    dr, dc = MOVES[int(ep["facing"][t1])]
    if dr or dc:  # eye pointing where the seeker looks
        ex, ey = sx + dc * r * 0.45, sy + dr * r * 0.45
        d.ellipse([ex - r * 0.28, ey - r * 0.28, ex + r * 0.28, ey + r * 0.28],
                  fill=(60, 60, 60) if prep else (255, 255, 255))

    # header
    d.text((W / 2, 150), title, font=fit_font(d, title, 76, W - 100), fill=TEXT, anchor="mm")
    d.text((W / 2, 240), subtitle, font=F_SUB, fill=DIM, anchor="mm")
    if prep:
        chip, col = f"SEEKER BLINDFOLDED  {ep['prep'] - t}", (120, 130, 150)
    elif seen:
        chip, col = "SPOTTED!", SEEK
    else:
        chip, col = "HIDDEN", HIDE
    tw = d.textlength(chip, font=F_CHIP)
    d.rounded_rectangle([W / 2 - tw / 2 - 30, 330, W / 2 + tw / 2 + 30, 410], 40, fill=col)
    d.text((W / 2, 370), chip, font=F_CHIP, fill=(255, 255, 255), anchor="mm")

    # footer: legend + hidden meter
    y = BY + BOARD + 80
    d.ellipse([110, y - 18, 146, y + 18], fill=HIDE)
    d.text((162, y), "hider AI", font=F_SMALL, fill=TEXT, anchor="lm")
    d.ellipse([W - 330, y - 18, W - 294, y + 18], fill=SEEK)
    d.text((W - 278, y), "seeker AI", font=F_SMALL, fill=TEXT, anchor="lm")
    y += 90
    d.text((110, y), "time hidden", font=F_SMALL, fill=DIM, anchor="lm")
    d.text((W - 110, y), f"{hidden_so_far * 100:.0f}%", font=F_SUB, fill=TEXT, anchor="rm")
    y += 50
    d.rounded_rectangle([110, y, W - 110, y + 26], 13, fill=(34, 40, 52))
    if hidden_so_far > 0:
        d.rounded_rectangle([110, y, 110 + (W - 220) * hidden_so_far, y + 26], 13, fill=HIDE)
    d.text((W / 2, H - 120), "two neural nets · PPO self-play", font=F_SMALL, fill=DIM, anchor="mm")
    return img


def episode_frames(ep, title, subtitle, fps_step=3, start=0, end=None):
    base = board_base(ep)
    end = ep["T"] if end is None else end
    for t in range(start, end):
        play = ep["seen"][ep["prep"]:t + 1]
        hidden = 1 - play.mean() if t >= ep["prep"] and len(play) else 0.0
        for f in range(fps_step):
            yield draw_frame(base, ep, t, f / fps_step, title, subtitle, hidden)
    for _ in range(20):  # hold the last frame
        yield draw_frame(base, ep, end - 1, 1.0, title, subtitle, hidden)


_fit_cache = {}


def fit_font(d, text, size, max_w):
    """Largest bold font <= size that keeps text within max_w pixels."""
    key = (text, size, max_w)
    if key not in _fit_cache:
        while size > 20 and d.textlength(text, font=font(size)) > max_w:
            size -= 2
        _fit_cache[key] = font(size)
    return _fit_cache[key]


def card(lines, frames=45):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    y = H / 2 - (len(lines) - 1) * 70
    for text, f, col in lines:
        d.text((W / 2, y), text, font=fit_font(d, text, f.size, W - 100), fill=col, anchor="mm")
        y += 140
    for _ in range(frames):
        yield img


def write_mp4(frames, path, fps=30):
    import imageio.v2 as imageio
    w = imageio.get_writer(path, fps=fps, codec="libx264", quality=8, pixelformat="yuv420p",
                           macro_block_size=1)
    n = 0
    for fr in frames:
        w.append_data(np.asarray(fr))
        n += 1
    w.close()
    return path, n


def pick_episode(rec, mode):
    """typical: a median random-looking game. seeker: the seeker dominates but has to hunt.
    hider: the hider gets found and escapes (breaks line of sight) as often as possible."""
    seen = rec["seen"][rec["prep"]:].float()
    frac = seen.mean(0)
    escapes = ((seen[:-1] == 1) & (seen[1:] == 0)).sum(0).float()
    spots = ((seen[:-1] == 0) & (seen[1:] == 1)).sum(0).float()
    if mode == "typical":
        score = -(frac - frac.median()).abs()
    elif mode == "seeker":
        score = frac + 0.05 * spots.clamp(max=3) - 10 * (seen[:10].mean(0) > 0.5).float()
    else:
        score = escapes.clamp(max=4) * 2 + (1 - frac) * 4 - 10 * (escapes == 0).float()
    return int(score.argmax())


def best_episode(ckpt, device, n=128, seed=0, map_path=None, mode="hider"):
    h, s, args, it = load_agents(ckpt, device)
    rec = rollout_batch(h, s, args, n=n, seed=seed, map_path=map_path, device=device)
    return episode(rec, pick_episode(rec, mode)), args, it


def games(it, args):
    g = (it + 1) * args["n_envs"]
    return f"{g / 1e6:.1f}M games" if g >= 1e6 else f"{g / 1e3:.0f}K games"


def smoothed_curve(run, window=60):
    import csv
    with open(os.path.join(run, "metrics.csv")) as f:
        rows = list(csv.DictReader(f))
    it = np.array([int(r["iter"]) for r in rows])
    y = np.array([float(r["seen_frac"]) for r in rows])
    k = np.ones(window) / window
    ys = np.convolve(np.pad(y, (window // 2, window - window // 2 - 1), mode="edge"), k, mode="valid")
    return it, ys


def turning_points(it, ys):
    """Iteration where the seeker peaks, and where the hider has won back half the gap."""
    half = len(ys) // 2
    peak = int(np.argmax(ys[:half]))
    target = (ys[peak] + ys[-1]) / 2
    back = peak + int(np.argmax(ys[peak:] <= target))
    return int(it[peak]), int(it[back])


def chart_card(it, ys, marks, frames=90, hold=45):
    """Animated arms-race curve: how often the seeker finds the hider, over training."""
    x0, x1, y0, y1 = 120, W - 90, 1300, 620
    ymax = 0.6

    def px(i, v):
        return x0 + (x1 - x0) * i / it[-1], y0 - (y0 - y1) * v / ymax

    for f in range(frames + hold):
        n = max(2, int(len(it) * min(1, (f + 1) / frames)))
        img = Image.new("RGB", (W, H), BG)
        d = ImageDraw.Draw(img)
        d.text((W / 2, 300), "THE ARMS RACE", font=F_TITLE, fill=TEXT, anchor="mm")
        d.text((W / 2, 390), "how often the seeker finds the hider", font=F_SUB, fill=DIM, anchor="mm")
        for v in (0, 0.2, 0.4, 0.6):
            _, yy = px(0, v)
            d.line([x0, yy, x1, yy], fill=GRID, width=2)
            d.text((x0 - 20, yy), f"{int(v * 100)}%", font=F_SMALL, fill=DIM, anchor="rm")
        d.text((x0, y0 + 50), "game 1", font=F_SMALL, fill=DIM, anchor="lm")
        d.text((x1, y0 + 50), f"{(it[-1] + 1) * 1024 / 1e6:.1f}M games", font=F_SMALL, fill=DIM, anchor="rm")
        pts = [px(it[i], ys[i]) for i in range(0, n, 4)] + [px(it[n - 1], ys[n - 1])]
        d.line(pts, fill=SEEK, width=8, joint="curve")
        ex, ey = pts[-1]
        d.ellipse([ex - 14, ey - 14, ex + 14, ey + 14], fill=SEEK)
        for m_it, text, col, dy in marks:
            if it[n - 1] >= m_it:
                i = int(np.searchsorted(it, m_it))
                mx, my = px(it[i], ys[i])
                d.line([mx, my - 20, mx, my - 20 + dy], fill=col, width=3)
                half = d.textlength(text, font=F_SMALL) / 2
                tx = min(max(mx, x0 + half), x1 - half)  # keep labels clear of the axis text
                d.text((tx, my - 20 + dy - (25 if dy < 0 else -25)), text, font=F_SMALL, fill=col, anchor="mm")
        yield img


def make_reel(run, out, device="cpu", eval_maps="maps/eval/*.txt", seed=0):
    ckpts = sorted(glob.glob(os.path.join(run, "ckpt", "iter_*.pt")))

    def nearest(target):
        return min(ckpts, key=lambda p: abs(int(os.path.basename(p)[5:10]) - target))

    it, ys = smoothed_curve(run)
    peak_it, back_it = turning_points(it, ys)
    segments = [
        (ckpts[0], "GAME 1", "no idea what they're doing", "typical", 2),
        (nearest(peak_it), "THE SEEKER GETS GOOD", None, "seeker", 2),
        (nearest(back_it), "THE HIDER FIGHTS BACK", None, "hider", 2),
        (ckpts[-1], "FULLY TRAINED", None, "hider", 3),
    ]

    def frames():
        yield from card([("I trained 2 AIs", F_HUGE, TEXT), ("to play hide & seek", F_TITLE, TEXT),
                         ("blue hides · red seeks", F_SUB, DIM)], 60)
        for k, (ck, title, sub, mode, fps_step) in enumerate(segments):
            ep, args, i = best_episode(ck, device, seed=seed, mode=mode)
            yield from episode_frames(ep, title, sub or f"after {games(i, args)}", fps_step=fps_step)
            if k == 2:
                yield from chart_card(it, ys, [
                    (peak_it, "seeker figures it out", SEEK, -120),
                    (back_it, "hider learns to hide", HIDE, 140)])
        maps = sorted(glob.glob(eval_maps))
        if maps:
            mp = maps[seed % len(maps)]
            ep, args, i = best_episode(ckpts[-1], device, seed=seed, map_path=mp, mode="hider")
            yield from card([("New map.", F_HUGE, TEXT), ("Never seen it before.", F_TITLE, DIM)], 40)
            yield from episode_frames(ep, "NEVER-SEEN MAP", os.path.basename(mp)[:-4], fps_step=3)
        yield from card([("Every move was learned.", F_TITLE, TEXT), ("Nothing was scripted.", F_TITLE, DIM)], 60)

    return write_mp4(frames(), out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/v1")
    p.add_argument("--out", default="runs/v1/reel.mp4")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    print(make_reel(a.run, a.out, a.device, seed=a.seed))


if __name__ == "__main__":
    main()
