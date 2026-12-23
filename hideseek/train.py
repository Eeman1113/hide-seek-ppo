"""PPO self-play: a hider and a seeker, each with its own network, trained
simultaneously against each other.

    python -m hideseek.train --iters 2000 --n-envs 1024 --out runs/v1
"""
import argparse
import copy
import csv
import os
import random
import time

import torch
from torch.distributions import Categorical

from .env import OBS_CHANNELS, HideSeekEnv, load_maps
from .model import ActorCritic


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--iters", type=int, default=2000)
    p.add_argument("--minutes", type=float, default=0,
                   help="wall-clock training budget; LR decays over it and training stops at it")
    p.add_argument("--n-envs", type=int, default=1024)
    p.add_argument("--size", type=int, default=15)
    p.add_argument("--max-steps", type=int, default=100)
    p.add_argument("--prep-steps", type=int, default=25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--minibatch", type=int, default=8192)
    p.add_argument("--ent-coef", type=float, default=0.01)
    p.add_argument("--vf-coef", type=float, default=0.5)
    p.add_argument("--reward-scale", type=float, default=0.1)
    p.add_argument("--maps", default="maps/train/*.txt",
                   help="glob of hand-made maps mixed into training (editor exports)")
    p.add_argument("--custom-prob", type=float, default=0.2,
                   help="fraction of arenas that use a hand-made map")
    p.add_argument("--pool-frac", type=float, default=0.3,
                   help="fraction of arenas where one side is a past version of the rival")
    p.add_argument("--pool-every", type=int, default=20, help="snapshot into the pool every N iters")
    p.add_argument("--pool-size", type=int, default=20)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--out", default="runs/v1")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--no-amp", action="store_true", help="disable bf16 autocast on GPU")
    return p.parse_args(argv)


def autocast(device, enabled=True):
    return torch.autocast("cuda", dtype=torch.bfloat16, enabled=enabled and device.type == "cuda")


class Agent:
    def __init__(self, args, device):
        self.amp = not args.no_amp
        self.device = device
        # channels_last + bf16 is ~3x faster than fp32 for these convs on an L4
        self.net = ActorCritic(args.size).to(device, memory_format=torch.channels_last)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=args.lr, eps=1e-5)

    def alloc(self, T, B, obs_shape, device):
        self.obs = torch.zeros((T, B) + obs_shape, dtype=torch.float16, device=device)
        self.act = torch.zeros(T, B, dtype=torch.long, device=device)
        self.logp = torch.zeros(T, B, device=device)
        self.val = torch.zeros(T, B, device=device)
        self.rew = torch.zeros(T, B, device=device)

    @torch.no_grad()
    def act_and_store(self, t, obs):
        with autocast(self.device, self.amp):
            logits, v = self.net(obs)
        logits, v = logits.float(), v.float()
        dist = Categorical(logits=logits)
        a = dist.sample()
        self.obs[t] = obs.half()
        self.act[t], self.logp[t], self.val[t] = a, dist.log_prob(a), v
        return a


def gae(rew, val, gamma, lam):
    """Every arena ends at the same terminal step, so the bootstrap value is 0."""
    T = rew.shape[0]
    adv = torch.zeros_like(rew)
    last = torch.zeros_like(rew[0])
    for t in reversed(range(T)):
        next_v = val[t + 1] if t + 1 < T else torch.zeros_like(val[0])
        delta = rew[t] + gamma * next_v - val[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + val


def ppo_update(agent, adv, ret, mask, args):
    """mask[t, b] selects the samples this agent actually controlled."""
    obs = agent.obs[mask]
    act, old_logp = agent.act[mask], agent.logp[mask]
    adv, ret = adv[mask], ret[mask]
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    n = obs.shape[0]
    stats = {"kl": 0.0, "ent": 0.0, "clipfrac": 0.0, "vloss": 0.0}
    steps = 0
    for _ in range(args.epochs):
        perm = torch.randperm(n, device=obs.device)
        for i in range(0, n, args.minibatch):
            idx = perm[i:i + args.minibatch]
            with autocast(agent.device, agent.amp):
                logits, v = agent.net(obs[idx].float())
            logits, v = logits.float(), v.float()
            dist = Categorical(logits=logits)
            logp = dist.log_prob(act[idx])
            ratio = (logp - old_logp[idx]).exp()
            a = adv[idx]
            pg = -torch.min(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a).mean()
            vloss = (v - ret[idx]).pow(2).mean()
            ent = dist.entropy().mean()
            loss = pg + args.vf_coef * vloss - args.ent_coef * ent
            agent.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(agent.net.parameters(), 0.5)
            agent.opt.step()
            with torch.no_grad():
                stats["kl"] += (old_logp[idx] - logp).mean().item()
                stats["clipfrac"] += ((ratio - 1).abs() > args.clip).float().mean().item()
            stats["ent"] += ent.item()
            stats["vloss"] += vloss.item()
            steps += 1
    return {k: v / steps for k, v in stats.items()}


def save(path, it, hider, seeker, args, pool=None):
    torch.save({"iter": it, "args": vars(args), "pool": pool,
                "hider": hider.net.state_dict(), "seeker": seeker.net.state_dict(),
                "hider_opt": hider.opt.state_dict(), "seeker_opt": seeker.opt.state_dict()},
               path)


def main(argv=None):
    args = get_args(argv)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    os.makedirs(os.path.join(args.out, "ckpt"), exist_ok=True)

    custom, paths = load_maps(args.maps, args.size)
    print(f"hand-made maps in training pool: {len(paths)}", paths)
    env = HideSeekEnv(args.n_envs, args.size, args.max_steps, args.prep_steps,
                      custom_maps=custom, custom_prob=args.custom_prob, device=device, seed=args.seed)
    hider, seeker = Agent(args, device), Agent(args, device)
    T, B = args.max_steps, args.n_envs
    obs_shape = (OBS_CHANNELS, args.size, args.size)
    hider.alloc(T, B, obs_shape, device)
    seeker.alloc(T, B, obs_shape, device)

    # Seeker only learns from steps where it can act (after prep).
    seeker_mask = torch.zeros(T, B, dtype=torch.bool, device=device)
    seeker_mask[args.prep_steps:] = True
    hider_mask = torch.ones(T, B, dtype=torch.bool, device=device)

    # Opponent pool. Arenas [0, kp): current hider vs a past seeker.
    # Arenas [kp, 2kp): current seeker vs a past hider. The rest: current vs current.
    # Each side only learns from arenas where it is the current policy.
    kp = int(B * args.pool_frac / 2)
    seeker_mask[:, :kp] = False
    hider_mask[:, kp:2 * kp] = False
    pool = {"hider": [], "seeker": []}
    old = {"hider": copy.deepcopy(hider.net).eval(), "seeker": copy.deepcopy(seeker.net).eval()}

    start = 0
    latest = os.path.join(args.out, "latest.pt")
    if args.resume and os.path.exists(latest):
        ck = torch.load(latest, map_location=device)
        hider.net.load_state_dict(ck["hider"]); seeker.net.load_state_dict(ck["seeker"])
        hider.opt.load_state_dict(ck["hider_opt"]); seeker.opt.load_state_dict(ck["seeker_opt"])
        start = ck["iter"] + 1
        pool = ck.get("pool", pool)
        print(f"resumed from iter {ck['iter']}")

    log_path = os.path.join(args.out, "metrics.csv")
    fields = ["iter", "seen_frac", "seen_vs_past_seeker", "seen_vs_past_hider", "hider_return", "seeker_return", "h_ent", "s_ent",
              "h_kl", "s_kl", "h_vloss", "s_vloss", "sps", "elapsed"]
    if start == 0:
        with open(log_path, "w", newline="") as f:
            csv.writer(f).writerow(fields)

    t0 = time.time()
    for it in range(start, args.iters):
        ti = time.time()
        progress = it / args.iters
        if args.minutes:
            progress = max(progress, (time.time() - t0) / 60 / args.minutes)
        frac = 1 - progress
        for agent in (hider, seeker):
            for g in agent.opt.param_groups:
                g["lr"] = args.lr * max(frac, 0.1)
        use_pool = bool(kp > 0 and pool["hider"] and pool["seeker"])
        if use_pool:
            old["hider"].load_state_dict(random.choice(pool["hider"]))
            old["seeker"].load_state_dict(random.choice(pool["seeker"]))

        obs_h, obs_s = env.reset()
        seen_sum = torch.zeros(B, device=device)
        for t in range(T):
            a_h = hider.act_and_store(t, obs_h)
            a_s = seeker.act_and_store(t, obs_s)
            if use_pool:
                with torch.no_grad():
                    with autocast(device, not args.no_amp):
                        ls = old["seeker"](obs_s[:kp])[0].float()
                        lh = old["hider"](obs_h[kp:2 * kp])[0].float()
                    a_s[:kp] = Categorical(logits=ls).sample()
                    a_h[kp:2 * kp] = Categorical(logits=lh).sample()
            obs_h, obs_s, r_h, r_s, done, info = env.step(a_h, a_s)
            hider.rew[t] = r_h * args.reward_scale
            seeker.rew[t] = r_s * args.reward_scale
            if info["play"]:
                seen_sum += info["seen"].float()

        t_roll = time.time() - ti
        stats = {}
        for name, agent, mask in (("h", hider, hider_mask), ("s", seeker, seeker_mask)):
            adv, ret = gae(agent.rew, agent.val, args.gamma, args.lam)
            for k, v in ppo_update(agent, adv, ret, mask, args).items():
                stats[f"{name}_{k}"] = v

        if it % args.pool_every == 0:
            for name, agent in (("hider", hider), ("seeker", seeker)):
                pool[name].append({n: v.detach().half().clone() for n, v in agent.net.state_dict().items()})
                pool[name] = pool[name][-args.pool_size:]

        play_steps = T - args.prep_steps
        seen_frac = seen_sum / play_steps
        row = {
            "iter": it,
            "seen_frac": seen_frac[2 * kp:].mean().item(),
            "seen_vs_past_seeker": seen_frac[:kp].mean().item() if use_pool else float("nan"),
            "seen_vs_past_hider": seen_frac[kp:2 * kp].mean().item() if use_pool else float("nan"),
            "hider_return": hider.rew.sum(0).mean().item() / args.reward_scale,
            "seeker_return": seeker.rew.sum(0).mean().item() / args.reward_scale,
            "h_ent": stats["h_ent"], "s_ent": stats["s_ent"],
            "h_kl": stats["h_kl"], "s_kl": stats["s_kl"],
            "h_vloss": stats["h_vloss"], "s_vloss": stats["s_vloss"],
            "sps": T * B / (time.time() - ti),
            "elapsed": time.time() - t0,
        }
        with open(log_path, "a", newline="") as f:
            csv.writer(f).writerow([row[k] for k in fields])
        if it % 10 == 0 or it - start < 5:
            print(f"it {it:5d} | seen {row['seen_frac']:.3f} "
                  f"(vs past S {row['seen_vs_past_seeker']:.3f}, vs past H {row['seen_vs_past_hider']:.3f}) | H {row['hider_return']:+6.1f} "
                  f"S {row['seeker_return']:+6.1f} | ent h {row['h_ent']:.2f} s {row['s_ent']:.2f} "
                  f"| {row['sps']:,.0f} sps (roll {t_roll:.1f}s / total {time.time() - ti:.1f}s) "
                  f"| {row['elapsed'] / 60:.1f} min", flush=True)
        last = it == args.iters - 1 or (args.minutes and (time.time() - t0) / 60 >= args.minutes)
        if it % args.save_every == 0 or last:
            torch.save({"iter": it, "args": vars(args), "hider": hider.net.state_dict(),
                        "seeker": seeker.net.state_dict()},
                       os.path.join(args.out, "ckpt", f"iter_{it:05d}.pt"))
            save(latest, it, hider, seeker, args, pool)
        if last:
            print(f"done at iter {it} after {(time.time() - t0) / 60:.1f} min", flush=True)
            break


if __name__ == "__main__":
    main()
