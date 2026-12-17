"""STS1 public entity relations and grouped features for the reference-size presets.
Inspired by SpireNet's link projections, normalized pooling and additive action head.
Only compacted, visible entities participate in pools. No engine state is queried.
"""

import torch
from torch import nn


def mlp(n, d):
    return nn.Sequential(nn.LayerNorm(n), nn.Linear(n, d), nn.GELU(approximate="tanh"), nn.Linear(d, d))


class Structured(nn.Module):
    def __init__(self, d):
        super().__init__()
        # Global, character, monsters, hand, potions, choices, deck, relics, route, piles.
        roles = torch.arange(10).repeat_interleave(torch.tensor([1, 1, 5, 10, 5, 64, 96, 40, 15, 3]))
        self.register_buffer("members", torch.eye(10)[roles], persistent=False)
        self.build = mlp(3 * d, d)
        self.combat = mlp(3 * d, d)
        self.map_choice = mlp(3 * d, d)
        self.link_own = nn.Linear(d, d, bias=False)
        self.link_rel = nn.Linear(d, d, bias=False)
        self.player = mlp(d, d)
        self.context = mlp(d, d)
        self.in_norm = nn.LayerNorm(d)
        self.cond = mlp(64, 64)
        self.act_ctx = nn.Linear(d, d, bias=False)
        self.act_score = nn.Sequential(
            nn.LayerNorm(d, elementwise_affine=False), nn.Linear(d, d), nn.GELU(approximate="tanh")
        )

    def forward(self, x, ids, active, cond):
        # Square-root pooling retains information about the size of the group.
        w = (self.members[ids] * active[..., None]).transpose(1, 2)
        w = w / w.sum(2, keepdim=True).clamp_min(1).sqrt()
        glob, player, foes, hand, pots, choices, deck, relics, route, piles = (w.to(x.dtype) @ x).unbind(1)
        build = self.build(torch.cat([deck, relics, pots], 1))
        combat = self.combat(torch.cat([foes, hand, piles], 1))
        path = self.map_choice(torch.cat([glob, choices, route], 1))
        own = player + self.player(self.link_own(build) + combat + player)
        world = glob + self.context(self.link_rel(combat) + build + path)
        enriched = torch.cat([world[:, None], own[:, None], x[:, 2:]], 1)
        return self.in_norm(enriched), self.cond(cond)

    def action(self, h, context):
        return self.act_score(h + self.act_ctx(context)[:, None])
