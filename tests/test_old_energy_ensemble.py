"""example/ensemble's old-energy arm is automatic.py's EnergyWrapper, row for row."""

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "example" / "ensemble"))

from ensemble_rnn import EnsembleBasicRNN  # noqa: E402
from old_energy import OldEnergyEnsemble  # noqa: E402

from energywrap.automatic import wrap_energy_dynamics  # noqa: E402
from example.basic_rnn import BasicRNN  # noqa: E402


def _ensemble_from(rnn: BasicRNN) -> EnsembleBasicRNN:
    ens = EnsembleBasicRNN(1, 2, rnn.hidden_size, 2)
    with torch.no_grad():
        ens.w_ih[0].copy_(rnn.rnn_cell.weight_ih)
        ens.b_ih[0].copy_(rnn.rnn_cell.bias_ih)
        ens.w_hh[0].copy_(rnn.rnn_cell.weight_hh)
        ens.b_hh[0].copy_(rnn.rnn_cell.bias_hh)
        ens.w_fc[0].copy_(rnn.fc.weight)
        ens.b_fc[0].copy_(rnn.fc.bias)
    return ens


def test_one_row_trains_exactly_as_the_wrapper():
    torch.manual_seed(0)
    H, steps = 16, 300
    rnn = BasicRNN(2, H, 2)
    ens = _ensemble_from(rnn)
    with torch.no_grad():  # a strong input drive so energy both fires and shuts neurons off
        rnn.rnn_cell.weight_ih.mul_(8)
        ens.w_ih.mul_(8)
    xs = F.one_hot(torch.randint(0, 2, (steps,)), 2).float()

    wrapped = wrap_energy_dynamics(rnn, output_layers=[rnn.fc])
    opt_a = torch.optim.Adam(wrapped.parameters(), lr=1e-3)
    torch.manual_seed(1)
    h = torch.zeros(1, H)
    outs_a = []
    for t in range(steps):
        opt_a.zero_grad()
        out, h = wrapped(xs[t:t + 1][None], h)
        loss = F.cross_entropy(out[0], xs[t:t + 1].argmax(-1)) + wrapped.aux_loss
        loss.backward()
        opt_a.step()
        outs_a.append(out.detach()[0, 0])

    old = OldEnergyEnsemble(ens)
    opt_b = torch.optim.Adam(ens.parameters(), lr=1e-3)
    torch.manual_seed(1)
    h = torch.zeros(1, H)
    outs_b = []
    for t in range(steps):
        old.reset()
        opt_b.zero_grad()
        out, h = ens.step(xs[t:t + 1], h)
        loss = F.cross_entropy(out, xs[t:t + 1].argmax(-1)) + old.aux_loss
        loss.backward()
        opt_b.step()
        outs_b.append(out.detach()[0])

    torch.testing.assert_close(torch.stack(outs_b), torch.stack(outs_a), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(ens.w_hh[0], rnn.rnn_cell.weight_hh, rtol=1e-4, atol=1e-5)
    assert old.forced_share() > 0  # the comparison covered forced entries
