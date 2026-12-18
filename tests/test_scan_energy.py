import pytest
import torch
from torch import nn

from energywrap.scan_energy import ScanEnergy, ScanSite, energy_scan, energy_scan_reference, set_rates


def _inputs(T=7, M=50, seed=0, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    h = (torch.randn(T, M, generator=g) * 1.5).to(device)
    noise = torch.randn(T, M, generator=g).to(device)
    e = (torch.rand(M, generator=g) * 3.6 - 1.8).to(device)
    dose = torch.tensor([0.4, 0.3, 0.01, 0.001], device=device)
    return h, e, noise, dose


def test_scale_maps_site_to_unit_dose():
    h, e, noise, dose = _inputs()
    g1, c1 = energy_scan_reference(h, e.clone(), noise, dose, scale=1.0)
    g3, c3 = energy_scan_reference(h * 3, e.clone(), noise, dose, scale=3.0)
    torch.testing.assert_close(g1, g3)
    torch.testing.assert_close(c1 * 3, c3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_triton_matches_reference():
    h, e, noise, dose = _inputs(T=33, M=3000, device="cuda")
    e1, e2 = e.clone(), e.clone()
    g1, c1 = energy_scan(h, e1, noise, dose)
    g2, c2 = energy_scan_reference(h, e2, noise, dose)
    torch.testing.assert_close(g1, g2)
    torch.testing.assert_close(c1, c2)
    torch.testing.assert_close(e1, e2)


def test_hook_state_carries_across_calls_like_one_call():
    """With exploration off, a sequence split over two calls (a decision, then the
    next) gives exactly what one call over the whole sequence gives."""
    torch.manual_seed(0)
    h = torch.randn(1, 10, 20) * 4
    outs = []
    for split in (None, 4):
        lin = nn.Identity()
        en = ScanEnergy([ScanSite(lin, mean=1.0, cost=0.5)])
        en.set_dose(noise_scale=0.0)
        outs.append(lin(h) if split is None else torch.cat([lin(h[:, :split]), lin(h[:, split:])], 1))
        en.remove()
    torch.testing.assert_close(outs[0], outs[1])
    assert not torch.equal(outs[0], h)  # energy did act


def test_set_dose_changes_live_dose_and_grad_passes_kept():
    lin = nn.Identity()
    en = ScanEnergy([ScanSite(lin, mean=1.0, cost=0.03)])
    en.reactivity = en.precision = 0.0  # opt out of the default setpoint and KL gradients: plain pass-through
    h = (torch.randn(1, 5, 8) * 0.5).requires_grad_(True)
    lin(h).sum().backward()
    assert h.grad is not None and torch.all((h.grad == 0) | (h.grad == 1))
    en.set_dose(cost_scale=2.0)
    assert abs(float(en.doses[0][1]) - 0.06) < 1e-7


def test_training_step_recompute_gives_same_output():
    lin = nn.Identity()
    en = ScanEnergy([ScanSite(lin, mean=1.0, cost=0.5)])
    h = torch.randn(1, 12, 30) * 4
    en.begin_step(seed=3)
    first = lin(h)
    again = lin(h)  # what a checkpoint recompute does
    en.end_step()
    torch.testing.assert_close(first, again)
    assert not torch.equal(first, h)


def test_setpoint_error_pushes_quiet_neurons_up_and_busy_ones_down():
    """reactivity > 0: the aux term's gradient raises |x| where energy sits above the setpoint
    (too quiet) and lowers it below (too busy), as energy.NeuronEnergy's energy_loss."""
    import torch
    from torch import nn

    from energywrap.scan_energy import ScanEnergy, ScanSite

    torch.manual_seed(0)
    site = nn.Identity()
    en = ScanEnergy([ScanSite(site, mean=1.0, scale=1.0, cost=0.5)], decay_div=40.0)
    en.reactivity = 0.01
    en.begin_step(seed=1, at_rest=True)
    with torch.no_grad():  # first call sets up the state, no aux
        site(torch.zeros(1, 1, 2))
    en.states[0].copy_(torch.tensor([1.8, -1.8]))  # neuron 0 near forced fire (quiet), neuron 1 near shut-off (busy)
    en.snapshots[0] = en.states[0].clone()
    x = torch.tensor([[[0.5, 0.5]]], requires_grad=True)
    y = site(x)
    assert en.aux_loss() is not None  # the value, for logging
    (0.0 * y.sum()).backward()  # any backward through the site adds the setpoint error's gradient
    g = x.grad[0, 0]
    assert g[0] < 0 < g[1]  # gradient descent: |x0| grows (quiet neuron), |x1| shrinks (busy neuron)
    en.remove()


def test_kernel_c_matches_reference():
    """The Triton kernel's c (energy before the activity cost) equals the reference's (GPU only)."""
    import pytest
    import torch

    from energywrap import scan_energy as es

    if es.triton is None or not torch.cuda.is_available():
        pytest.skip("needs CUDA + triton")
    torch.manual_seed(0)
    T, M = 7, 300
    h = torch.randn(T, M, device="cuda")
    noise = torch.randn(T, M, device="cuda")
    dose = torch.tensor([0.3, 0.2, 0.01, 0.001], device="cuda")
    e1 = torch.zeros(M, device="cuda")
    e2 = e1.clone()
    g1, k1, c1 = es.energy_scan(h, e1, noise, dose, 1.0, want_c=True)
    g2, k2, c2 = es.energy_scan_reference(h, e2, noise, dose, 1.0, want_c=True)
    assert torch.allclose(c1, c2, atol=1e-5) and torch.equal(g1, g2) and torch.allclose(e1, e2, atol=1e-5)


def test_setpoint_trace_is_the_mean_distance_from_the_setpoint():
    """trace_mode setpoint: trace[site][t] = mean over neurons of |energy after the token's cost - setpoint|."""
    import torch
    from torch import nn

    from energywrap.scan_energy import ScanEnergy, ScanSite

    site = nn.Identity()
    en = ScanEnergy([ScanSite(site, mean=1.0, scale=1.0, cost=0.5)], decay_div=0.0)
    en.trace_mode, en.trace_sites = "setpoint", {0}
    en.set_dose(cost_scale=1.0, noise_scale=0.0)
    with torch.no_grad():
        site(torch.zeros(1, 1, 3))  # sets up state and dose
        en.states[0].zero_()
        x = torch.tensor([[[1.0, 0.5, 0.0], [1.0, 0.5, 0.0]]])
        site(x)
    # drive = cost * mean = 0.5, decay 0; token 0 from e = 0: e_after = 0.5 - 0.5 * |x|
    e0 = torch.tensor([0.0, 0.25, 0.5])
    expect0 = float((e0 - 1.0).abs().mean())
    assert abs(float(en.trace[0][0]) - expect0) < 1e-5
    en.remove()


def test_effects_off_accumulates_without_changing_outputs():
    """effects False (interoception): the state still moves, the module output is unchanged."""
    import torch
    from torch import nn

    from energywrap.scan_energy import ScanEnergy, ScanSite

    site = nn.Identity()
    en = ScanEnergy([ScanSite(site, mean=1.0, scale=1.0, cost=0.5)], decay_div=40.0)
    en.effects = False
    en.set_dose(cost_scale=50.0, noise_scale=0.0)  # strong enough to force / shut neurons
    x = torch.tensor([[[3.0, 0.0, 1.0]] * 8])
    with torch.no_grad():
        y = site(x)
    assert torch.equal(y, x)
    assert float(en.states[0].abs().sum()) > 0
    d = en.layer_distances(n_layers=1, groups=1)
    assert len(d) == 1 and d[0] > 0
    en.remove()


def test_setpoint_is_on_by_default_and_per_token():
    """reactivity defaults to energy.REACTIVITY_DEFAULT (on), is per token (a 2,700-token window at the
    default is silent; the same setting gives each token 1/T of the summed pull), raises above
    REACTIVITY_MAX; reactivity_limit None turns the check off."""
    import warnings

    import pytest
    import torch
    from torch import nn

    from energywrap.scan_energy import REACTIVITY_DEFAULT, REACTIVITY_MAX
    from energywrap.scan_energy import ScanEnergy, ScanSite

    site = nn.Identity()
    en = ScanEnergy([ScanSite(site, mean=1.0, scale=1.0, cost=0.5)], decay_div=40.0)
    assert en.reactivity == REACTIVITY_DEFAULT
    en.begin_step(seed=1, at_rest=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        site(torch.zeros(1, 2700, 4, requires_grad=True))
    en.reactivity = REACTIVITY_MAX * 1.5
    with pytest.raises(ValueError, match="ScanEnergy"):
        site(torch.zeros(1, 2700, 4, requires_grad=True))
    en.reactivity_limit = None
    with pytest.warns(UserWarning):
        site(torch.zeros(1, 2700, 4, requires_grad=True))
    en.remove()


def test_wake_gradient_teaches_forced_fired_neurons():
    """A forced-fired entry outputs a constant (no task gradient to its neuron); the wake gradient adds
    exactly wake_gradient * a fixed sign there and nothing elsewhere; 0 turns it off."""
    import torch
    from torch import nn

    from energywrap.scan_energy import ScanEnergy, ScanSite

    site = nn.Identity()
    en = ScanEnergy([ScanSite(site, mean=1.0, scale=1.0, cost=0.5)], decay_div=40.0)
    en.begin_step(seed=1, at_rest=True)
    with torch.no_grad():
        site(torch.zeros(1, 1, 4))  # set up the state
    en.states[0].copy_(torch.tensor([1.99, 1.99, 0.0, 0.0]))  # neurons 0, 1 fire on the next token
    en.snapshots[0] = en.states[0].clone()
    x = torch.zeros(1, 1, 4, requires_grad=True)
    y = site(x)
    assert torch.equal(y[0, 0, :2].detach(), torch.tensor([2.0, 2.0]))  # forced to fire: constant 2
    (0.0 * y.sum()).backward()
    g = x.grad[0, 0]
    assert torch.allclose(g[:2].abs(), torch.full((2,), en.wake_gradient)) and torch.equal(g[2:], torch.zeros(2))
    en.wake_gradient = 0.0
    x2 = torch.zeros(1, 1, 4, requires_grad=True)
    en.states[0].copy_(torch.tensor([1.99, 1.99, 0.0, 0.0]))
    en.snapshots[0] = en.states[0].clone()
    (0.0 * site(x2).sum()).backward()
    assert torch.equal(x2.grad, torch.zeros_like(x2))
    en.remove()


def _setpoint_site():
    import torch
    from torch import nn

    from energywrap.scan_energy import ScanEnergy, ScanSite

    site = nn.Identity()
    en = ScanEnergy([ScanSite(site, mean=1.0, scale=1.0, cost=0.5)], decay_div=40.0)
    en.reactivity, en.wake_gradient = 0.01, 0.0
    en.begin_step(seed=1, at_rest=True)
    with torch.no_grad():
        site(torch.zeros(1, 1, 2))
    return site, en


def _setpoint_grad(site, en, upstream):
    """The setpoint gradient added at x when `upstream` flows back (quiet and busy neuron, both kept:
    energy after the token 1.75 and -1.25, inside the gate, so upstream passes unchanged)."""
    import torch

    en.states[0].copy_(torch.tensor([1.5, -1.5]))
    en.snapshots[0] = en.states[0].clone()
    x = torch.tensor([[[0.5, 0.5]]], requires_grad=True)
    site(x).backward(upstream)
    return x.grad - upstream


def test_setpoint_share_is_recorded_per_site_and_step():
    """setpoint_shares(): the setpoint's share |sp| / (|sp| + |g|) of the site's gradient, the setpoint
    gradient itself added in full whatever its share; reset by begin_step."""
    import torch

    site, en = _setpoint_site()
    free = _setpoint_grad(site, en, torch.zeros(1, 1, 2))
    assert abs(en.setpoint_shares()[0] - 1.0) < 1e-6  # nothing else flows back: share 1, still added
    en.begin_step(seed=1, at_rest=False)
    up = free.norm() * torch.ones(1, 1, 2) / 2 ** 0.5  # same norm as the setpoint gradient
    assert torch.allclose(_setpoint_grad(site, en, up), free, rtol=1e-4)
    assert abs(en.setpoint_shares()[0] - 0.5) < 1e-4
    en.begin_step(seed=2, at_rest=True)
    assert en.setpoint_shares() == {}
    en.remove()


def test_inject_off_adds_no_energy_gradient():
    """A second backward over the same graph (the tether's) runs with inject False: energy's
    gradients are added once, not twice."""
    import torch

    site, en = _setpoint_site()
    en.inject = False
    up = torch.ones(1, 1, 2)
    assert torch.equal(_setpoint_grad(site, en, up), torch.zeros(1, 1, 2))
    en.inject = True
    assert _setpoint_grad(site, en, up).abs().sum() > 0
    en.remove()


def _kl_site(n=6, t=50):
    import torch
    from torch import nn

    from energywrap.scan_energy import ScanEnergy, ScanSite

    site = nn.Identity()
    en = ScanEnergy([ScanSite(site, mean=0.5, scale=1.0, cost=1e-6)], decay_div=40.0)  # cost ~0: all kept
    en.reactivity, en.wake_gradient = 0.0, 0.0
    en.begin_step(seed=1, at_rest=True)
    torch.manual_seed(0)
    x = (torch.randn(1, t, n) * 0.3).requires_grad_(True)
    return site, en, x


def test_kl_gradient_is_the_shared_functions_on_the_soft_count():
    """ScanEnergy's KL gradient equals autograd of energy.population_kl + unit_kl on
    soft_active(|x| / (scale * mean)), at the density measured on the first call."""
    import torch

    from energywrap.scan_energy import PRECISION_DEFAULT, population_kl, soft_active, unit_kl
    from energywrap.scan_energy import KL_THRESHOLD, KL_WIDTH

    site, en, x = _kl_site()
    assert en.precision == PRECISION_DEFAULT > 0  # on by default
    site(x).backward(torch.zeros(1, 50, 6))
    d = en.densities[0]
    assert 0.02 <= d <= 0.8
    x2 = x.detach().clone().requires_grad_(True)
    act = soft_active(x2[0].abs() / 0.5, KL_THRESHOLD, KL_WIDTH)
    want = PRECISION_DEFAULT * (population_kl(act, d) + unit_kl(act, d))
    want.backward()
    assert torch.allclose(x.grad, x2.grad, atol=1e-7) and x.grad.abs().sum() > 0
    assert torch.allclose(en.kl_loss(), want.detach())
    en.remove()


def test_kl_inside_a_checkpointed_layer_runs_the_layer_once_per_pass():
    """The trainer checkpoints layers (non-reentrant). The KL's own autograd.grad must not unpack
    through the checkpoint (that recomputes the layer inside its own forward): one forward call plus
    one recompute per step, and the same gradient as without checkpointing."""
    import torch
    from torch import nn
    from torch.utils.checkpoint import checkpoint

    from energywrap.scan_energy import ScanEnergy, ScanSite

    calls = []
    lin = nn.Linear(6, 6)
    lin.register_forward_hook(lambda *_: calls.append(1))
    torch.manual_seed(0)
    x = torch.randn(1, 50, 6) * 0.3
    grads = []
    for ckpt in (False, True):
        en = ScanEnergy([ScanSite(lin, mean=0.5, scale=1.0, cost=1e-6)], decay_div=40.0)
        en.reactivity, en.wake_gradient = 0.0, 0.0
        en.begin_step(seed=1, at_rest=True)
        lin.zero_grad()
        calls.clear()
        y = checkpoint(lin, x, use_reentrant=False) if ckpt else lin(x)
        y.sum().backward()
        assert len(calls) == (2 if ckpt else 1)
        grads.append(lin.weight.grad.clone())
        en.remove()
    assert torch.allclose(grads[0], grads[1], atol=1e-6)


def test_kl_off_adds_nothing():
    import torch

    site, en, x = _kl_site()
    en.precision = 0.0
    site(x).backward(torch.zeros(1, 50, 6))
    assert torch.equal(x.grad, torch.zeros_like(x)) and en.kl_loss() is None
    en.remove()


def test_signed_setpoint_trace_reads_underactive_above_overactive():
    """trace_mode "setpoint" keeps the signed gap mean(energy - setpoint) next to the absolute one:
    a silent site (spends nothing) reads above a strongly active one, and |signed| <= absolute."""
    import torch
    from torch import nn

    from energywrap.scan_energy import ScanEnergy, ScanSite

    site = nn.Identity()
    en = ScanEnergy([ScanSite(site, mean=0.5, scale=1.0, cost=0.03)], decay_div=40.0)
    en.reactivity, en.wake_gradient, en.precision = 0.0, 0.0, 0.0
    en.trace_mode, en.trace_sites = "setpoint", {0}
    out = {}
    for name, x in (("silent", torch.zeros(1, 40, 6)), ("active", torch.full((1, 40, 6), 5.0))):
        en.begin_step(seed=1, at_rest=True)
        with torch.no_grad():
            site(x)
        out[name] = (en.trace_signed[0].clone(), en.trace[0].clone())
    (s_sil, a_sil), (s_act, a_act) = out["silent"], out["active"]
    assert s_sil[-1] > s_act[-1]
    assert (s_sil.abs() <= a_sil + 1e-6).all() and (s_act.abs() <= a_act + 1e-6).all()
    en.remove()


def _rate_run(rates, h, floor=0.01, ceiling=100.0):
    """h (B, T, n) through one site; rates None = one setpoint for the site. Returns the output and the
    share of each neuron's last-half entries energy changed."""

    lin = nn.Identity()
    en = ScanEnergy([ScanSite(lin, mean=1.0, cost=0.5)])
    en.reactivity = en.precision = en.wake_gradient = 0.0
    en.sites[0].decay_div = 5.0
    en.sites[0].drive_mult = 5.0 / 4.0  # one setpoint: a neuron at the site mean sits on it
    if rates is not None:
        set_rates(en, 0, rates, floor, ceiling)
    en.set_dose(noise_scale=0.0)
    out = lin(h)
    en.remove()
    half = h.shape[1] // 2
    return out, (out[:, half:] != h[:, half:]).float().mean((0, 1))


def test_per_neuron_rates_leave_each_neuron_at_its_own_rate_alone():
    """Steady neurons at 5x, 1x and 0.2x the site mean: one site setpoint shuts the busy one off and
    fires the sparse one; per-neuron setpoints at those rates leave all three alone."""
    r = torch.tensor([5.0, 1.0, 0.2])
    h = r.expand(1, 400, 3).clone()
    _, changed_site = _rate_run(None, h)
    _, changed_own = _rate_run(r, h)
    assert changed_site[0] > 0.5 and changed_site[2] > 0.05 and changed_site[1] == 0
    assert torch.all(changed_own == 0)


def test_rate_floor_still_wakes_a_dead_neuron_and_ceiling_holds_a_runaway():
    r = torch.tensor([0.0, 1.0, 50.0])  # a dead neuron, a normal one, a runaway one
    h = r.expand(1, 400, 3).clone()
    out, changed = _rate_run(r, h, floor=0.1, ceiling=10.0)
    assert changed[0] > 0 and out[0, 200:, 0].max() > 0  # the dead neuron is forced to fire
    assert changed[1] == 0
    assert changed[2] > 0  # held to the ceiling: shut off


def test_rate_normalisation_is_scanning_activity_over_its_own_rate():
    """Per-neuron rates equal scanning h / rate with one setpoint and scaling the result back by the
    rate, batch rows included (the state is per batch row and neuron)."""
    torch.manual_seed(1)
    r = torch.tensor([0.5, 2.0, 1.0, 4.0])
    h = torch.rand(2, 60, 4) * r * 2
    out_rate, _ = _rate_run(r, h)
    lin = nn.Identity()
    en = ScanEnergy([ScanSite(lin, mean=1.0, cost=0.5)])
    en.reactivity = en.precision = en.wake_gradient = 0.0
    en.sites[0].decay_div = 5.0
    en.sites[0].drive_mult = 5.0 / 4.0
    en.set_dose(noise_scale=0.0)
    out_ref = lin(h / r) * r
    en.remove()
    torch.testing.assert_close(out_rate, out_ref)


@pytest.mark.parametrize("floor,ceiling", [(0.0, 10.0), (0.1, float("inf")), (1.0, 0.5), (-1.0, 2.0)])
def test_rate_bounds_must_be_positive_finite_and_ordered(floor, ceiling):

    en = ScanEnergy([ScanSite(nn.Identity(), mean=1.0, cost=0.5)])
    with pytest.raises(AssertionError):
        set_rates(en, 0, torch.ones(3), floor, ceiling)
    with pytest.raises(AssertionError):
        set_rates(en, 0, torch.tensor([1.0, float("nan"), 1.0]), 0.1, 10.0)


def test_wake_scales_the_noise_with_the_rest_of_the_dose():
    """wake scales a site's dose like the dose itself: cost, drive and decay, and the noise too (a slow
    tonic wake with the noise left at the dose file's level forced entries by noise alone)."""
    en = ScanEnergy([ScanSite(nn.Identity(), mean=1.0, cost=0.5)])
    en.set_dose(cost_scale=10.0, noise_scale=10.0)
    full = en._dose_values(en.sites[0])
    en.sites[0].wake = 0.002
    low = en._dose_values(en.sites[0])
    for f, l_ in zip(full, low):
        assert abs(l_ - 0.002 * f) < 1e-12 * max(1.0, abs(f))


def test_forced_share_counts_forced_entries_over_entries_seen():
    lin = nn.Identity()
    en = ScanEnergy([ScanSite(lin, mean=1.0, cost=0.5)])
    en.reactivity = en.precision = en.wake_gradient = 0.0
    en.set_dose(noise_scale=0.0)
    lin(torch.zeros(1, 200, 4))  # silent: energy rises until every neuron is forced to fire, again and again
    share = en.forced_share()
    assert 0.0 < share < 1.0 and en.forced_share() == 0.0  # reset by the call
    en.remove()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_per_neuron_rates_run_under_cuda_graph_capture():
    """The actor captures its decode step in a CUDA graph: the per-neuron rates must not be copied from the
    host inside the capture (ENP3_smoke died on it). The first eager call moves them to the device."""

    lin = nn.Identity()
    en = ScanEnergy([ScanSite(lin, mean=1.0, cost=0.5)])
    en.reactivity = en.precision = en.wake_gradient = 0.0
    set_rates(en, 0, torch.tensor([0.5, 1.0, 2.0, 4.0]), 0.1, 10.0)
    en.set_dose(noise_scale=0.0)
    h = torch.rand(1, 1, 4, device="cuda")
    out_eager = lin(h)  # eager warm-up (as the actor's prefill)
    torch.cuda.synchronize()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        lin(h)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = lin(h)
    g.replay()
    torch.cuda.synchronize()
    assert out.shape == out_eager.shape and torch.isfinite(out).all()
    en.remove()


def _rows_run(x, rate, rows_independent):
    mod = nn.Identity()
    site = ScanSite(mod, mean=0.5, density=0.3, rate=rate)
    en = ScanEnergy([site])
    en.rows_independent = rows_independent
    en.wake_gradient = 0.0  # its signs are drawn per (b * n): a batch and a lone row draw differently
    en.set_dose(cost_scale=3.0, noise_scale=0.0)
    x = x.clone().requires_grad_(True)
    out = mod(x)
    (out * torch.linspace(-1, 1, out.shape[-1])).sum().backward()
    return out.detach(), x.grad


def test_independent_rows_get_the_gradient_each_model_gets_alone():
    g = torch.Generator().manual_seed(3)
    B, T, n = 4, 5, 16
    x = torch.randn(B, T, n, generator=g)
    rate = torch.exp(torch.randn(B, n, generator=g) * 0.7)
    out_b, grad_b = _rows_run(x, rate.reshape(-1), rows_independent=True)
    for j in range(B):
        out_1, grad_1 = _rows_run(x[j:j + 1], rate[j], rows_independent=False)
        torch.testing.assert_close(out_b[j:j + 1], out_1)
        torch.testing.assert_close(grad_b[j:j + 1], grad_1)


def test_per_row_rates_must_match_the_batch():
    site = ScanSite(nn.Identity(), mean=0.5, rate=torch.ones(3 * 8))
    en = ScanEnergy([site])
    with pytest.raises(AssertionError):
        site.module(torch.randn(2, 4, 8))


def test_forced_share_before_any_call_is_zero():
    assert ScanEnergy([ScanSite(nn.Identity(), mean=0.5)]).forced_share() == 0.0
