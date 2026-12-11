"""Policy/value network for the search bot, and export to the Rust engine's AZN1 weights format."""

from __future__ import annotations

import struct
from pathlib import Path

import torch
from torch import nn

ACTION_SIZE = 180


class AzulNet(nn.Module):
    """Residual MLP: input -> hidden, `blocks` residual blocks, policy (180 logits), value (tanh) and margin heads.

    Must stay identical to ``azul_fast/src/net.rs``.
    """

    def __init__(self, n_in: int, hidden: int = 256, blocks: int = 3) -> None:
        super().__init__()
        self.n_in, self.hidden, self.n_blocks = n_in, hidden, blocks
        self.inp = nn.Linear(n_in, hidden)
        self.blocks = nn.ModuleList(
            nn.ModuleList([nn.Linear(hidden, hidden), nn.Linear(hidden, hidden)]) for _ in range(blocks)
        )
        self.policy = nn.Linear(hidden, ACTION_SIZE)
        self.value = nn.Linear(hidden, 1)
        self.margin = nn.Linear(hidden, 1)

    def forward(self, x):
        h = torch.relu(self.inp(x))
        for l1, l2 in self.blocks:
            h = torch.relu(h + l2(torch.relu(l1(h))))
        return self.policy(h), torch.tanh(self.value(h)).squeeze(-1), self.margin(h).squeeze(-1)


def export_bytes(model: AzulNet) -> bytes:
    """Serialize to AZN1 (see net.rs): header then all weights as little-endian f32 (row-major [out][in])."""
    parts = [b"AZN1", struct.pack("<4I", model.n_in, model.hidden, model.n_blocks, ACTION_SIZE)]

    def put(t):
        parts.append(t.detach().to("cpu", torch.float32).contiguous().numpy().astype("<f4").tobytes())

    put(model.inp.weight); put(model.inp.bias)
    for l1, l2 in model.blocks:
        put(l1.weight); put(l1.bias); put(l2.weight); put(l2.bias)
    put(model.policy.weight); put(model.policy.bias)
    put(model.value.weight); put(model.value.bias)
    put(model.margin.weight); put(model.margin.bias)
    return b"".join(parts)


def save_azn(model: AzulNet, path) -> None:
    Path(path).write_bytes(export_bytes(model))
