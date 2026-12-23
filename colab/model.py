import torch
import torch.nn as nn

from .env import N_ACTIONS, OBS_CHANNELS


class ActorCritic(nn.Module):
    """Small CNN over the arena with a policy head and a value head."""

    def __init__(self, size=15, in_ch=OBS_CHANNELS, n_actions=N_ACTIONS, width=64, hidden=512):
        super().__init__()
        self.torso = nn.Sequential(
            nn.Conv2d(in_ch, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride=2, padding=1), nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat = self.torso(torch.zeros(1, in_ch, size, size)).shape[1]
        self.fc = nn.Sequential(nn.Linear(flat, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, n_actions)
        self.v = nn.Linear(hidden, 1)
        nn.init.orthogonal_(self.pi.weight, 0.01)
        nn.init.zeros_(self.pi.bias)

    def forward(self, obs):
        h = self.fc(self.torso(obs.contiguous(memory_format=torch.channels_last)))
        return self.pi(h), self.v(h).squeeze(-1)
