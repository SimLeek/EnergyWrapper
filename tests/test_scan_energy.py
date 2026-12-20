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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _self_run(levels, steps, tau=50.0, floor=0.1, ceiling=10.0, rows_independent=False, b=1):
    """Steady activity at `levels` x the site mean, one token per call (an RNN), with self-set setpoints."""
    site = ScanSite(nn.Identity(), mean=1.0, rate_tau=tau, rate_floor=floor, rate_ceiling=ceiling)
    en = ScanEnergy([site])
    en.rows_independent = rows_independent
    h = torch.tensor(levels).expand(b, 1, len(levels)).clone()
    outs = [site.module(h) for _ in range(steps)]
    return site, en, torch.cat(outs, 1)


def test_self_set_setpoints_start_at_the_site_setpoint_and_settle_at_each_neurons_rate():
    """Neurons steady at 3x, 1x and 0.3x the site mean: the setpoints start at 1 and settle near each
    neuron's own rate, so energy then leaves all three alone (as per-neuron setpoints copied from a
    reference do, test_per_neuron_rates_leave_each_neuron_at_its_own_rate_alone)."""
    site, _, out = _self_run([3.0, 1.0, 0.3], steps=1500)
    assert site.rate.shape == (3,)
    torch.testing.assert_close(site.rate, torch.tensor([3.0, 1.0, 0.3]), rtol=0.1, atol=0.0)
    h = torch.tensor([3.0, 1.0, 0.3])
    assert torch.all(out[0, -200:] == h)  # settled: no neuron forced or shut off


def test_self_set_setpoints_hold_their_bounds_for_dead_and_runaway_neurons():
    site, _, out = _self_run([0.0, 1.0, 100.0], steps=1500)
    assert site.rate[0] >= 0.1 and site.rate[2] <= 10.0
    assert out[0, -300:, 0].abs().max() > 0  # a dead neuron is still forced to fire at the floor
    assert out[0, -300:, 2].min() < 100.0  # a runaway one is still shut off at the ceiling


def test_self_set_setpoints_are_per_row_for_independent_models_and_frozen_when_not_adapting():
    site, en, _ = _self_run([2.0, 0.5], steps=10, rows_independent=True, b=3)
    assert site.rate.shape == (6,)
    before = site.rate.clone()
    en.adapt_rates = False
    site.module(torch.full((3, 4, 2), 2.0))
    torch.testing.assert_close(site.rate, before)


def test_self_set_setpoints_train_without_autograd_errors():
    site = ScanSite(nn.Linear(4, 6), mean=0.5, rate_tau=20.0)
    en = ScanEnergy([site])
    x = torch.randn(2, 5, 4)
    for _ in range(3):
        site.module(x).pow(2).sum().backward()
    assert site.rate.shape == (6,) and bool(torch.isfinite(site.rate).all())


def test_self_set_bounds_must_hold_the_start():
    site = ScanSite(nn.Identity(), mean=1.0, rate_tau=10.0, rate_floor=1.5)
    ScanEnergy([site])
    with pytest.raises(AssertionError):
        site.module(torch.ones(1, 2, 3))


def _level_run(h, level, seed=0):
    site = ScanSite(nn.Identity(), mean=1.0, level=level)
    en = ScanEnergy([site])
    en.rows_independent = True
    torch.manual_seed(seed)
    return torch.cat([site.module(h) for _ in range(200)], 1)


def test_level_scales_the_setpoints_not_the_dose():
    """Activity L x as large at level L gives exactly L x the output of level 1 (same noise): the level
    moves where the setpoints sit, energy's decisions are unchanged."""
    h = torch.tensor([[[0.2, 1.0, 4.0]], [[0.5, 0.5, 0.5]]])  # (b=2, 1, 3)
    lv = torch.tensor([3.0, 0.01])
    out1 = _level_run(h, None)
    outl = _level_run(h * lv.view(2, 1, 1), lv)
    torch.testing.assert_close(outl, out1 * lv.view(2, 1, 1))


def test_level_near_zero_shuts_ordinary_activity_off():
    """At level 1e-4 ordinary activity is far above every setpoint: energy shuts it off (the near-0 start
    an outer controller has to climb out of)."""
    h = torch.full((1, 1, 8), 0.5)
    out = _level_run(h, torch.tensor([1e-4]))
    assert out[:, -50:].abs().max() < 1e-3


def test_level_per_row_with_self_set_setpoints_settles_relative_to_the_level():
    """Self-set setpoints are relative to the level: a row at level 2 with activity 2 x mean settles at 1."""
    site = ScanSite(nn.Identity(), mean=1.0, rate_tau=50.0, level=torch.tensor([2.0, 1.0]))
    en = ScanEnergy([site])
    en.rows_independent = True
    h = torch.tensor([[[2.0, 2.0]], [[1.0, 1.0]]])
    for _ in range(1500):
        site.module(h)
    torch.testing.assert_close(site.rate, torch.ones(4), rtol=0.1, atol=0.0)


def _col_dose(M, seed=1, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    m = torch.rand(M, generator=g) * 2
    return torch.tensor([0.4, 0.3, 0.01, 0.001])[:, None] * m[None, :], m


def test_reference_dose_per_column_matches_scalar_dose_column_by_column():
    h, e, noise, _ = _inputs(M=6)
    dose, _ = _col_dose(6)
    g, c = energy_scan_reference(h, e.clone(), noise, dose)
    for j in range(6):
        gj, cj = energy_scan_reference(h[:, j:j + 1], e[j:j + 1].clone(), noise[:, j:j + 1], dose[:, j])
        torch.testing.assert_close(g[:, j:j + 1], gj)
        torch.testing.assert_close(c[:, j:j + 1], cj)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_triton_dose_per_column_matches_reference():
    h, e, noise, _ = _inputs(T=33, M=3000, device="cuda")
    dose, _ = _col_dose(3000, device="cuda")
    dose = dose.cuda()
    e1, e2 = e.clone(), e.clone()
    g1, k1, c1 = energy_scan(h, e1, noise, dose, want_c=True)
    g2, k2, c2 = energy_scan_reference(h, e2, noise, dose, want_c=True)
    torch.testing.assert_close(g1, g2)
    torch.testing.assert_close(k1, k2)
    torch.testing.assert_close(c1, c2)
    torch.testing.assert_close(e1, e2)


def _dose_run(h, dose_mult=None, set_dose=1.0, reactivity=None, steps=100):
    site = ScanSite(nn.Identity(), mean=1.0, dose_mult=dose_mult)
    en = ScanEnergy([site])
    en.rows_independent = True
    en.set_dose(set_dose, set_dose)
    if reactivity is not None:
        en.reactivity = reactivity
    torch.manual_seed(0)
    x = h.clone().requires_grad_(True)
    outs = [site.module(x) for _ in range(steps)]
    out = torch.cat(outs, 1)
    out.sum().backward()
    return out.detach(), x.grad


def test_dose_mult_equals_set_dose_and_per_row_equals_shared():
    """dose_mult m (one value, or m for every row) is set_dose(m, m): same outputs, same setpoint gradient."""
    h = torch.tensor([[[0.2, 1.0, 4.0]], [[0.5, 0.0, 0.9]]])  # (b=2, 1, 3)
    o_set, g_set = _dose_run(h, set_dose=0.3)
    o_one, g_one = _dose_run(h, dose_mult=torch.tensor(0.3))
    o_row, g_row = _dose_run(h, dose_mult=torch.tensor([0.3, 0.3]))
    torch.testing.assert_close(o_one, o_set)
    torch.testing.assert_close(g_one, g_set)
    torch.testing.assert_close(o_row, o_set)
    torch.testing.assert_close(g_row, g_set)


def test_dose_mult_per_row_changes_only_its_row():
    """Row 0 at dose 0.3, row 1 at 1: row 1 is what dose 1 gives it, row 0 differs (rows are separate models)."""
    h = torch.tensor([[[0.2, 1.0, 4.0]], [[0.5, 0.0, 0.9]]])
    o_mix, _ = _dose_run(h, dose_mult=torch.tensor([0.3, 1.0]))
    o_1, _ = _dose_run(h)
    o_03, _ = _dose_run(h, set_dose=0.3)
    torch.testing.assert_close(o_mix[1], o_1[1])
    torch.testing.assert_close(o_mix[0], o_03[0])
    assert not torch.equal(o_03[0], o_1[0])


def _knob_run(h, mean=1.0, mean_mult=None, precision_mult=None, parts=None, inject=True, upstream=1.0,
              steps=100):
    """Like _dose_run, with the per-model mean and KL weight, and the backward limited to some of energy's
    gradients (parts) or to none (inject False); upstream 0 leaves energy's gradients alone."""
    site = ScanSite(nn.Identity(), mean=mean, mean_mult=mean_mult, density=0.5)  # not measured: rows differ
    en = ScanEnergy([site])
    en.rows_independent = True
    en.precision_mult = precision_mult
    torch.manual_seed(0)
    x = h.clone().requires_grad_(True)
    out = torch.cat([site.module(x) for _ in range(steps)], 1)
    en.inject, en.inject_parts = inject, parts
    (out.sum() * upstream).backward()
    return out.detach(), x.grad


_H2 = torch.tensor([[[0.2, 1.0, 4.0]], [[0.5, 0.0, 0.9]]])  # (b=2, 1, 3)


def test_mean_mult_equals_the_site_mean_per_row():
    """mean_mult m is the site mean x m for that row: drive, decay and the KL's threshold (exploration is
    capped at 0.001 either way here), outputs and gradients."""
    o2, g2 = _knob_run(_H2, mean=2.0)
    o1, g1 = _knob_run(_H2, mean=1.0)
    o_all, g_all = _knob_run(_H2, mean_mult=torch.tensor([2.0, 2.0]))
    o_mix, g_mix = _knob_run(_H2, mean_mult=torch.tensor([2.0, 1.0]))
    torch.testing.assert_close(o_all, o2)
    torch.testing.assert_close(g_all, g2)
    torch.testing.assert_close(o_mix[0], o2[0])
    torch.testing.assert_close(g_mix[0], g2[0])
    torch.testing.assert_close(o_mix[1], o1[1])
    torch.testing.assert_close(g_mix[1], g1[1])
    assert not torch.equal(o2[0], o1[0])


def test_energy_gradient_parts_add_up_and_precision_mult_scales_only_the_kl_per_row():
    _, full = _knob_run(_H2)
    _, task = _knob_run(_H2, inject=False)
    _, kl = _knob_run(_H2, parts={"kl"}, upstream=0.0)
    _, rest = _knob_run(_H2, parts={"sp", "wake"}, upstream=0.0)
    torch.testing.assert_close(task + kl + rest, full)
    assert kl.abs().sum() > 0
    _, kl_pm = _knob_run(_H2, precision_mult=torch.tensor([3.0, 1.0]), parts={"kl"}, upstream=0.0)
    torch.testing.assert_close(kl_pm, kl * torch.tensor([3.0, 1.0])[:, None, None])
    _, rest_pm = _knob_run(_H2, precision_mult=torch.tensor([3.0, 1.0]), parts={"sp", "wake"}, upstream=0.0)
    torch.testing.assert_close(rest_pm, rest)


def _source_run(source):
    site = ScanSite(nn.Identity(), mean=1.0, cost=0.5)
    en = ScanEnergy([site])
    site.rate_tau, site.rate_floor, site.rate_source = 10.0, 0.1, source
    en.set_dose(cost_scale=30.0, noise_scale=0.0)
    with torch.no_grad():
        site.module(torch.zeros(1, 1, 4))  # creates the setpoints
        site.rate = torch.full((4,), 0.1)  # a setpoint at its floor (after a quiet task)
        for _ in range(40):
            y = site.module(torch.ones(1, 5, 4))
    en.remove()
    return site.rate, y


def test_rate_source_in_lets_a_shut_off_neuron_raise_its_setpoint():
    r_out, y_out = _source_run("out")
    assert float(y_out.abs().max()) < 0.5  # shut off: activity reads 10x its floor setpoint
    assert float(r_out.max()) < 0.2  # its own silence holds the setpoint at the floor
    r_in, _ = _source_run("in")
    assert float(r_in.min()) > 0.8  # follows the neuron's own activity (1) instead
    r_mix, _ = _source_run("mixed")
    assert float(r_mix.min()) > 0.8  # a shut-off counts the neuron's own activity


def _fire_run(source):
    site = ScanSite(nn.Identity(), mean=1.0, cost=0.5)
    en = ScanEnergy([site])
    site.rate_tau, site.rate_floor, site.rate_source = 10.0, 0.1, source
    en.set_dose(drive_scale=30.0, noise_scale=0.0)
    with torch.no_grad():
        site.module(torch.zeros(1, 1, 4))
        site.rate = torch.full((4,), 0.1)
        for _ in range(40):
            y = site.module(torch.full((1, 5, 4), 0.01))  # a quiet neuron, forced to fire
    en.remove()
    return site.rate, y


def test_rate_source_mixed_counts_forced_firing():
    r_out, y = _fire_run("out")
    assert float(y.min()) > 0.1  # forced to fire: 2 x its setpoint, far above its own 0.01
    r_mix, _ = _fire_run("mixed")
    assert torch.allclose(r_mix, r_out)  # the forced firing counts, as with "out"
    r_in, _ = _fire_run("in")
    assert float(r_in.max()) < float(r_out.min())  # "in" sees only the quiet neuron


def test_rate_source_blend_runs_from_out_to_mixed():
    r_out, _ = _source_run("out")
    r_mix, _ = _source_run("mixed")
    for w, ref in ((0.0, r_out), (1.0, r_mix)):
        site = ScanSite(nn.Identity(), mean=1.0, cost=0.5)
        en = ScanEnergy([site])
        site.rate_tau, site.rate_floor, site.rate_source, site.rate_blend = 10.0, 0.1, "blend", w
        en.set_dose(cost_scale=30.0, noise_scale=0.0)
        with torch.no_grad():
            site.module(torch.zeros(1, 1, 4))
            site.rate = torch.full((4,), 0.1)
            for _ in range(40):
                site.module(torch.ones(1, 5, 4))
        en.remove()
        assert torch.allclose(site.rate, ref)
