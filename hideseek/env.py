"""Batched 2D grid hide-and-seek, fully vectorised in torch so thousands of
arenas step in parallel on a GPU.

Rules
- One hider, one seeker. Every episode draws a map from a mix of generators
  (wall segments, rooms with doors, pillar halls, open fields) or from the
  hand-made map pool (`custom_maps`, e.g. from the editor), with random
  rotations/flips. The map is always made connected. Training on this mix is
  what lets the policies play maps they have never seen.
- Prep phase: for the first `prep_steps` steps the seeker is frozen and blind,
  so the hider gets a head start to find cover.
- The seeker sees a cone (`seek_fov` degrees, `seek_radius` cells) in the
  direction it last moved, blocked by walls. Adjacent cells are always seen.
- The hider sees 360 degrees within `hide_radius`, also blocked by walls.
- Every play step: seeker gets +1 if it sees the hider, else -1. Hider gets the
  opposite (zero-sum). Prep steps give 0.
- All arenas run in lockstep: one episode is exactly `max_steps` steps.
"""
import glob
import math

import torch
import torch.nn.functional as F

# action -> (d_row, d_col): stay, up, down, left, right
MOVES = [(0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)]
N_ACTIONS = len(MOVES)
OBS_CHANNELS = 8
MAX_SIZE = 15


def parse_map(text, size=MAX_SIZE):
    """'#' = wall, anything else = floor. Smaller maps are centred and padded
    with walls; returns a [size, size] bool tensor."""
    rows = [r.rstrip("\n") for r in text.strip("\n").splitlines() if r.strip()]
    h, w = len(rows), max(len(r) for r in rows)
    if h > size or w > size:
        raise ValueError(f"map is {h}x{w}, max is {size}x{size}")
    grid = torch.ones(size, size, dtype=torch.bool)
    r0, c0 = (size - h) // 2, (size - w) // 2
    for i, row in enumerate(rows):
        for j in range(w):
            grid[r0 + i, c0 + j] = j < len(row) and row[j] == "#"
    return grid


def load_maps(pattern, size=MAX_SIZE):
    paths = sorted(glob.glob(pattern))
    if not paths:
        return None, []
    return torch.stack([parse_map(open(p).read(), size) for p in paths]), paths


class HideSeekEnv:
    def __init__(self, n_envs=512, size=MAX_SIZE, max_steps=100, prep_steps=25,
                 seek_radius=7.0, seek_fov=120.0, hide_radius=7.0,
                 n_segments=(4, 9), seg_len=(2, 6), custom_maps=None, custom_prob=0.2,
                 fixed_map=None, device="cpu", seed=0):
        self.B, self.S, self.N = n_envs, size, size * size
        self.T, self.prep = max_steps, prep_steps
        self.seek_radius, self.hide_radius = seek_radius, hide_radius
        self.cos_half_fov = math.cos(math.radians(seek_fov / 2))
        self.n_segments, self.seg_len = n_segments, seg_len
        self.device = torch.device(device)
        self.custom_maps = None if custom_maps is None else custom_maps.to(self.device).view(-1, size, size)
        self.custom_prob = custom_prob if custom_maps is not None else 0.0
        # fixed_map: play every episode on exactly this map (evaluation / demos).
        self.fixed_map = None if fixed_map is None else fixed_map.to(self.device).view(size, size)
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(seed)

        dev = self.device
        self.moves = torch.tensor(MOVES, device=dev)
        rr, cc = torch.meshgrid(torch.arange(size, device=dev),
                                torch.arange(size, device=dev), indexing="ij")
        self.rc = torch.stack([rr.flatten(), cc.flatten()], 1)  # [N, 2]

        # Pairwise geometry between all cells, indexed [from, to].
        d = (self.rc[None, :, :] - self.rc[:, None, :]).float()  # [N, N, 2]
        self.dist = d.norm(dim=-1)
        self.unit = d / self.dist.clamp(min=1e-6)[..., None]
        # Cells along the line of sight from -> to, sampled densely.
        k = 2 * size + 1
        t = torch.linspace(0, 1, k, device=dev)
        pts = self.rc[:, None, None, :].float() + t[None, None, :, None] * d[:, :, None, :]
        pts = (pts + 1e-4).round().long()  # tiny offset breaks .5 ties consistently
        self.lines = pts[..., 0] * size + pts[..., 1]  # [N, N, K]

        kernel = torch.tensor([[0., 1., 0.], [1., 1., 1.], [0., 1., 0.]], device=dev)
        self.flood_kernel = kernel.view(1, 1, 3, 3)
        self.bidx = torch.arange(n_envs, device=dev)

    # ------------------------------------------------------------------ utils
    def _randint(self, lo, hi, shape):
        return torch.randint(lo, hi, shape, generator=self.gen, device=self.device)

    def _segments(self, walls, n_seg, len_lo, len_hi, active_mask=None):
        """Draw up to max(n_seg) random straight wall segments into walls[B,S,S]."""
        B, S = self.B, self.S
        for k in range(int(n_seg.max().item())):
            active = k < n_seg
            if active_mask is not None:
                active = active & active_mask
            r0, c0 = self._randint(0, S, (B,)), self._randint(0, S, (B,))
            horiz = self._randint(0, 2, (B,)).bool()
            length = self._randint(len_lo, len_hi + 1, (B,))
            for j in range(len_hi):
                r = r0 + (~horiz).long() * j
                c = c0 + horiz.long() * j
                ok = active & (j < length) & (r < S) & (c < S)
                walls[self.bidx[ok], r[ok], c[ok]] = True

    def _gen_segments(self):
        walls = torch.zeros(self.B, self.S, self.S, dtype=torch.bool, device=self.device)
        lo, hi = self.n_segments
        self._segments(walls, self._randint(lo, hi + 1, (self.B,)), *self.seg_len)
        return walls

    def _gen_rooms(self):
        """A full-length horizontal and/or vertical wall with 1-2 doors each,
        plus a little clutter."""
        B, S = self.B, self.S
        walls = torch.zeros(B, S, S, dtype=torch.bool, device=self.device)
        ar = torch.arange(S, device=self.device)
        for axis in (0, 1):
            on = torch.rand(B, generator=self.gen, device=self.device) < 0.8
            pos = self._randint(3, S - 3, (B,))
            line = on[:, None].expand(B, S).clone()
            for _ in range(2):
                door = self._randint(0, S, (B,))
                width = self._randint(1, 3, (B,))
                gap = (ar[None] >= door[:, None]) & (ar[None] < door[:, None] + width[:, None])
                line &= ~gap
            # guarantee at least one door
            first = self._randint(0, S, (B,))
            line[self.bidx, first] = False
            if axis == 0:
                walls[self.bidx[:, None], pos[:, None], ar[None]] |= line
            else:
                walls[self.bidx[:, None], ar[None], pos[:, None]] |= line
        self._segments(walls, self._randint(0, 4, (B,)), 2, 3)
        return walls

    def _gen_pillars(self):
        """Scattered 1x1 / 2x2 blocks: lots of small things to hide behind."""
        B, S = self.B, self.S
        walls = torch.zeros(B, S, S, dtype=torch.bool, device=self.device)
        n = self._randint(5, 14, (B,))
        for k in range(13):
            active = k < n
            r, c = self._randint(0, S - 1, (B,)), self._randint(0, S - 1, (B,))
            big = self._randint(0, 2, (B,)).bool()
            for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
                ok = active & (big | ((dr == 0) & (dc == 0)))
                walls[self.bidx[ok], (r + dr)[ok], (c + dc)[ok]] = True
        return walls

    def _gen_open(self):
        walls = torch.zeros(self.B, self.S, self.S, dtype=torch.bool, device=self.device)
        self._segments(walls, self._randint(0, 3, (self.B,)), 2, 4)
        return walls

    def _gen_custom(self):
        """Random map from the pool with a random rotation/flip."""
        B = self.B
        idx = self._randint(0, self.custom_maps.shape[0], (B,))
        maps = self.custom_maps[idx].clone()
        rot = self._randint(0, 4, (B,))
        flip = self._randint(0, 2, (B,)).bool()
        out = maps.clone()
        for k in range(4):
            m = rot == k
            if m.any():
                out[m] = torch.rot90(maps[m], k, dims=(1, 2))
        out[flip] = out[flip].flip(2)
        return out

    def _make_walls(self):
        B, S = self.B, self.S
        if self.fixed_map is not None:
            walls = self.fixed_map[None].expand(B, S, S).clone()
        else:
            gens = [self._gen_segments(), self._gen_rooms(), self._gen_pillars(), self._gen_open()]
            weights = torch.tensor([0.35, 0.3, 0.25, 0.1], device=self.device)
            kind = torch.multinomial(weights, B, replacement=True, generator=self.gen)
            walls = torch.stack(gens, 0)[kind, self.bidx]
            if self.custom_prob > 0:
                use = torch.rand(B, generator=self.gen, device=self.device) < self.custom_prob
                walls = torch.where(use[:, None, None], self._gen_custom(), walls)

        # Keep only the largest reachable region (from 4 random seeds) so the
        # hider can never sit in a sealed-off pocket.
        free = ~walls.view(B, 1, S, S)
        seeds = torch.multinomial(free.view(B, -1).float(), 4, replacement=True,
                                  generator=self.gen)
        reach = torch.zeros(B * 4, self.N, device=self.device)
        reach[torch.arange(B * 4, device=self.device), seeds.flatten()] = 1.0
        reach = reach.view(B * 4, 1, S, S)
        free4 = free.repeat_interleave(4, 0)
        for i in range(self.N):
            new = ((F.conv2d(reach, self.flood_kernel, padding=1) > 0) & free4).float()
            if i % 8 == 7 and torch.equal(new, reach):
                break
            reach = new
        reach = reach.view(B, 4, self.N)
        best = reach.sum(-1).argmax(1)
        reach = reach[self.bidx, best].bool()
        return ~reach  # [B, N]: everything unreachable becomes wall

    def _move(self, pos, act):
        rc = self.rc[pos] + self.moves[act]
        inside = ((rc >= 0) & (rc < self.S)).all(-1)
        rc = rc.clamp(0, self.S - 1)
        new = rc[:, 0] * self.S + rc[:, 1]
        ok = inside & ~self.walls.gather(1, new[:, None]).squeeze(1)
        return torch.where(ok, new, pos)

    def _onehot(self, idx):
        z = torch.zeros(self.B, self.N, device=self.device)
        z[self.bidx, idx] = 1.0
        return z

    # -------------------------------------------------------------- vision
    def _update_vision(self):
        B, N = self.B, self.N
        lines = self.lines[self.seeker]  # [B, N, K]
        blocked = self.walls.gather(1, lines.view(B, -1)).view(B, N, -1).any(-1)
        dist = self.dist[self.seeker]  # [B, N]
        cos = (self.unit[self.seeker] * self.moves[self.facing].float()[:, None, :]).sum(-1)
        view = ~blocked & (dist <= self.seek_radius) & ((cos >= self.cos_half_fov) | (dist <= 1.5))
        if self.t < self.prep:
            view.zero_()  # seeker is blind during prep
        self.view = view
        self.seen = view[self.bidx, self.hider]
        self.hider_sees = ~blocked[self.bidx, self.hider] & (dist[self.bidx, self.hider] <= self.hide_radius)

        h1, s1 = self._onehot(self.hider), self._onehot(self.seeker)
        self.trail_s = torch.maximum(self.trail_s * 0.9, h1 * self.seen[:, None])
        self.trail_h = torch.maximum(self.trail_h * 0.9, s1 * self.hider_sees[:, None])
        # Search memory: where the seeker has looked recently, and where the hider has been.
        self.cov_s = torch.maximum(self.cov_s * 0.97, view.float())
        self.path_h = torch.maximum(self.path_h * 0.95, h1)

    def _obs(self):
        B, S = self.B, self.S
        walls = self.walls.float()
        h1, s1 = self._onehot(self.hider), self._onehot(self.seeker)
        view = self.view.float()
        hs = self.hider_sees.float()[:, None]
        tfrac = torch.full_like(walls, self.t / self.T)
        prep = torch.full_like(walls, float(self.t < self.prep))
        obs_s = torch.stack([walls, s1, h1 * self.seen.float()[:, None], self.trail_s,
                             view, tfrac, prep, self.cov_s], 1)
        # The hider can see the seeker's vision cone only while it sees the seeker.
        obs_h = torch.stack([walls, h1, s1 * hs, self.trail_h, view * hs, tfrac, prep,
                             self.path_h], 1)
        return obs_h.view(B, OBS_CHANNELS, S, S), obs_s.view(B, OBS_CHANNELS, S, S)

    # ----------------------------------------------------------------- API
    def reset(self):
        self.walls = self._make_walls()
        free = (~self.walls).float()
        self.hider = torch.multinomial(free, 1, generator=self.gen).squeeze(1)
        free[self.bidx, self.hider] = 0.0
        self.seeker = torch.multinomial(free, 1, generator=self.gen).squeeze(1)
        self.facing = self._randint(1, N_ACTIONS, (self.B,))
        self.t = 0
        self.trail_s = torch.zeros(self.B, self.N, device=self.device)
        self.trail_h = torch.zeros(self.B, self.N, device=self.device)
        self.cov_s = torch.zeros(self.B, self.N, device=self.device)
        self.path_h = torch.zeros(self.B, self.N, device=self.device)
        self._update_vision()
        return self._obs()

    def step(self, a_hider, a_seeker):
        play = self.t >= self.prep
        self.hider = self._move(self.hider, a_hider)
        if play:
            self.seeker = self._move(self.seeker, a_seeker)
            # Moving (even into a wall) turns the seeker to face that way.
            self.facing = torch.where(a_seeker > 0, a_seeker, self.facing)
        self.t += 1
        self._update_vision()

        if play:
            r_s = self.seen.float() * 2 - 1
        else:
            r_s = torch.zeros(self.B, device=self.device)
        obs_h, obs_s = self._obs()
        done = self.t >= self.T
        return obs_h, obs_s, -r_s, r_s, done, {"play": play, "seen": self.seen}
