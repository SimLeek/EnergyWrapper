"""EnergyWrapper's BasicRNN and its four sequence tasks, as an ensemble of independent seeds in one batch.

From github.com/SimLeek/EnergyWrapper (MIT), example/basic_rnn.py and example/train_example.py: the model
(RNNCell + Linear), its inits (zero; "seizure": W_hh[:k, :k] = 0.9 I, everything else 0) and the task
generators, copied. Energy: energywrap.scan_energy (the new system) or old_energy.py (automatic.py's, per model).

M models run side by side: parameters are stacked (M, ...) and every model is updated by its own loss
(the losses are summed, Adam is elementwise), so each row trains exactly as it would alone. The hidden
state passes through `self.hidden` (an identity), where ScanEnergy hooks with one batch row per model.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn


ACTS = {"tanh": torch.tanh, "softplus": nn.functional.softplus,
        "leaky_relu": lambda v: nn.functional.leaky_relu(v, 0.01), "relu": torch.relu}


class EnsembleBasicRNN(nn.Module):
    """M copies of BasicRNN: h = act(W_ih x + b_ih + W_hh h + b_hh), out = W_fc h + b_fc. act is tanh as
    BasicRNN, or another of ACTS (energy has to work on unbounded nonlinearities too; rate_shape.py asks
    whether a non-saturating nonlinearity gives lognormal rates on its own)."""

    def __init__(self, m: int, input_size: int, hidden_size: int, output_size: int, act: str = "tanh"):
        super().__init__()
        self.m, self.hidden_size, self.act = m, hidden_size, ACTS[act]
        self.w_ih = nn.Parameter(torch.zeros(m, hidden_size, input_size))
        self.b_ih = nn.Parameter(torch.zeros(m, hidden_size))
        self.w_hh = nn.Parameter(torch.zeros(m, hidden_size, hidden_size))
        self.b_hh = nn.Parameter(torch.zeros(m, hidden_size))
        self.w_fc = nn.Parameter(torch.zeros(m, output_size, hidden_size))
        self.b_fc = nn.Parameter(torch.zeros(m, output_size))
        self.hidden = nn.Identity()  # energy's site: (M, hidden) per step

    def init(self, kind: str, seeds: list[int], k: int = 10) -> None:
        """zero: all parameters 0. seizure: BasicRNN.init_seizure(k). random: torch's default init of
        nn.RNNCell and nn.Linear, model j from seed seeds[j]."""
        with torch.no_grad():
            for p in self.parameters():
                p.zero_()
            if kind == "zero":
                return
            if kind == "seizure":
                self.w_hh[:, :k, :k] = torch.eye(k) * 0.9
                return
            assert kind == "random", kind
            hs, ins, outs = self.hidden_size, self.w_ih.shape[2], self.w_fc.shape[1]
            for j, s in enumerate(seeds):
                torch.manual_seed(s)
                cell, fc = nn.RNNCell(ins, hs), nn.Linear(hs, outs)
                self.w_ih[j].copy_(cell.weight_ih)
                self.b_ih[j].copy_(cell.bias_ih)
                self.w_hh[j].copy_(cell.weight_hh)
                self.b_hh[j].copy_(cell.bias_hh)
                self.w_fc[j].copy_(fc.weight)
                self.b_fc[j].copy_(fc.bias)

    def step(self, x: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        """x: (M, input), h: (M, hidden) -> out (M, output), new h. h is detached first, as BasicRNN
        (one-step backprop: each call trains on its own step)."""
        h = h.detach()
        pre = (torch.bmm(self.w_ih, x[..., None]) + torch.bmm(self.w_hh, h[..., None]))[..., 0] + self.b_ih + self.b_hh
        h = self.hidden(self.act(pre))
        return torch.bmm(self.w_fc, h[..., None])[..., 0] + self.b_fc, h


# --- EnergyWrapper's tasks (example/train_example.py), with a generator per model ---

def sine_seq(T: int, g: torch.Generator) -> Tensor:
    t = torch.arange(T, dtype=torch.float32) * 0.1
    phi = torch.rand(1, generator=g).item() * 2 * math.pi
    return torch.stack([torch.cos(t + phi), torch.sin(t + phi)], dim=1)


def copy_seq(T: int, g: torch.Generator) -> Tensor:
    """A random 15-bit pattern, repeated."""
    bits = torch.randint(0, 2, (15,), generator=g)
    x = torch.zeros(T, 2)
    for t in range(T):
        x[t, bits[t % 15]] = 1
    return x


def char_seq(T: int, g: torch.Generator) -> Tensor:
    """Random digits as even/odd: unpredictable from the past."""
    digits = torch.randint(0, 10, (T,), generator=g)
    x = torch.zeros(T, 2)
    for t in range(T):
        x[t, digits[t] % 2] = 1
    return x


def rare_seq(T: int, g: torch.Generator) -> Tensor:
    """1s at geometrically shrinking gaps from a random start, 0s elsewhere."""
    x = torch.zeros(T, 2)
    k = torch.randint(0, T // 2 + 1, (1,), generator=g).item()
    idx, cur, gap = [k], k, k // 2
    while cur + gap + 1 < T and gap > 0:
        cur += gap + 1
        idx.append(cur)
        gap //= 2
    for i in idx:
        x[i, 1] = 1
    x[:, 0] = 1 - x[:, 1]
    return x


def latch_seq(T: int, g: torch.Generator, p: float = 0.05) -> Tensor:
    """A bistable latch's inputs: channel 0 a set pulse, channel 1 a reset pulse, each with probability p
    per step (never both). The target (latch_target) is the state the last pulse left."""
    u = torch.rand(T, generator=g)
    x = torch.zeros(T, 2)
    x[u < p, 0] = 1
    x[(u >= p) & (u < 2 * p), 1] = 1
    return x


def latch_target(X: Tensor) -> Tensor:
    """(M, T, 2) latch inputs -> (M, T, 2) one-hot state after each step's pulse, starting reset."""
    state = torch.zeros(X.shape[0], dtype=torch.long, device=X.device)
    ys = []
    for t in range(X.shape[1]):
        state = torch.where(X[:, t, 0] > 0, torch.ones_like(state), torch.where(X[:, t, 1] > 0, torch.zeros_like(state), state))
        ys.append(state)
    return torch.nn.functional.one_hot(torch.stack(ys, 1), 2).float()


TASKS = {"sine": sine_seq, "copy": copy_seq, "char": char_seq, "rare": rare_seq, "latch": latch_seq}
OUTPUT_SIZES = {"sine": 1, "copy": 2, "char": 2, "rare": 2, "latch": 2}


def task_batch(task: str, T: int, seeds: list[int]) -> Tensor:
    """(M, T, 2): one sequence per model."""
    return torch.stack([TASKS[task](T, torch.Generator().manual_seed(s)) for s in seeds])
