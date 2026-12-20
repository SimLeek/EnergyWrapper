"""The energy system from sili_quartz (sili_quartz/energy/energy_scan.py, ScanEnergy), self-contained.
Synced with sili_quartz 75c3ec2.

Each neuron of a site (a module's output, (B, T, n) or (B, n) per step) keeps an energy e per batch row:

    e <- (1 - decay) e + drive + exploration * noise - cost * |x|

At e >= 2 the neuron is forced to fire (outputs the constant 2, with no task gradient through it); at
e <= -2 it is shut off. Otherwise it passes through unchanged (output = h * gate + const, so gradients
pass through kept neurons). On top, three gradients added in the backward, with no extra graph:
- the setpoint error, reactivity / 2 * (e - setpoint)^2 per token: raises |x| of a neuron whose energy
  sits above the setpoint (too quiet), lowers it below (too busy);
- the wake gradient: a fixed random sign at a fired entry, so firing teaches the fired neuron something;
- two KLs on a soft active count scaled to the site's mean activity: per token over units (population,
  against duplicate neurons that co-fire) and per unit over tokens.

Compared with EnergyWrapper's first version (automatic.py): state per batch row, not shared over the
batch; activity costs in both signs (|x|), not relu(x); one dose sets drive, cost, decay and noise
together, so the dose is the integration time (about 1 / decay steps); the setpoint is a gradient, not a
penalty on |e| > 1; no L1 on the weights.

Setpoints (ScanSite): `mean` is the site's ordinary mean |h| (from a healthy network: `measure_sites`);
a neuron of mean activity r x mean settles at energy decay_div * (1 - r / drive_mult). With `rate` set
(per-neuron setpoints, `set_rates`), activity is read relative to each neuron's own long-run rate, so a
neuron at its own rate sits on the setpoint whatever its rate: a few busy neurons and many quiet ones are
allowed, and only a neuron's own deviations move its energy. Rates are clipped to a floor and ceiling (a
0 setpoint would let a neuron stay off, an infinite one let it stay on).

Self-set setpoints (ScanSite.rate_tau): no reference network. Each neuron's setpoint starts at the site's
and follows its own activity as a running average over rate_tau tokens, clipped to [rate_floor,
rate_ceiling]. The site mean can then be the activation's own E|act(z)|, z ~ N(0, 1) (tanh 0.556).
What the average reads (ScanSite.rate_source, default "mixed"): energy's output, except that on a
shut-off it counts the neuron's own activity. Reading the output alone traps a neuron after a quiet
stretch (a low setpoint shuts it off, the shut-off reads as silence and holds the setpoint at its floor);
reading the input alone copies the neuron, so energy almost never intervenes. RNN results:
docs/results/2026-12-19-energy-mixed-setpoints.md and 2026-12-20-energy-final-verify.md.

Per-model knobs, for an ensemble of models in the batch (rows_independent): ScanSite.level (setpoints),
ScanSite.dose_mult (dose), ScanSite.mean_mult (activation mean) and ScanEnergy.precision_mult (KL weight),
each () or (b,). ScanEnergy.inject_parts picks which of the added gradients ("sp", "wake", "kl") the
backward adds (the KL weight's hypergradient, example/ensemble/self_tune.py, needs them apart).

Activations: the site's activation must have a gradient below zero (tanh, leaky ReLU, softplus, GELU,
SiLU). Plain ReLU is not supported: energy's own gradients reach the weights through the activation, and
a dead ReLU neuron passes none, so forcing it never teaches it to fire.

The dynamics run as a Triton kernel on GPUs where it launches, and as `energy_scan_reference` (plain
torch) elsewhere; they are tested equal.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn

# Shared pieces from sili_quartz/energy/energy.py (constants measured in sili_quartz's sims; the
# docs/results files named below are in github.com/SimLeek/sili_quartz, branch research/energy-controller).
import warnings

# setpoint error weight, per token (mean over the call's tokens).
REACTIVITY_DEFAULT = 0.03
REACTIVITY_WARN = 0.1
REACTIVITY_MAX = 1.0
# population and per-unit KL weight where a caller does not choose: the setting the duplicates sim
# (2026-12-06-kl-duplicates-sim.md), the capacity sim and the setpoint-lr sim were measured at; both
# KLs at it removed planted duplicates. Not measured on the pretrained model.
PRECISION_DEFAULT = 0.05
# forced firing outputs a constant, so without this it teaches the fired neuron nothing; the gradient
# is exactly WAKE_GRADIENT * a fixed random sign at each kept-fired entry (sili energy.rst,
# fire_wake_gradient). Sim (docs/results/2026-12-08-capacity.md, section 4, SiLU): 1e-2 made full energy
# the most stable arm at lr 1e-1 (fvu 0.224, sd 0.010, vs 0.513, sd 0.269 without); +-0.002 fvu at the
# normal lr; 1e-3 was worse than either.
WAKE_GRADIENT = 1e-2


def check_reactivity(reactivity: float, limit: float | None = REACTIVITY_MAX, where: str = "energy",
                     warn: bool = True) -> float:
    """Warns above REACTIVITY_WARN (when warn), raises ValueError above limit (None = no limit, for
    deliberate ablations). Returns the reactivity."""
    r = float(reactivity)
    if limit is not None and r > limit:
        raise ValueError(
            f"{where}: reactivity {r:g} > {limit:g}. The setpoint error collapsed the code above ~0.3 in "
            f"the duplicates sim at every window length (docs/results/2026-12-08-setpoint-vs-kl.md); good "
            f"codes at ~{REACTIVITY_DEFAULT}. Lower it, or pass limit None for an ablation.")
    if warn and r > REACTIVITY_WARN:
        warnings.warn(f"{where}: reactivity {r:.3g} (> {REACTIVITY_WARN}): in the duplicates sim the code "
                      f"degraded from ~0.03 and collapsed between 0.2 and 1.0 "
                      f"(docs/results/2026-12-08-setpoint-vs-kl.md)", stacklevel=3)
    return r

# -- sparsity priors (shared with tools/sims/kl_duplicates.py, whose results they reproduce) -------


def kl_bernoulli(r: Tensor, d: float) -> Tensor:
    """KL(Bernoulli(r) || Bernoulli(d)) elementwise, r clamped to (1e-5, 1 - 1e-5)."""
    r = r.clamp(1e-5, 1 - 1e-5)
    return r * torch.log(r / d) + (1 - r) * torch.log((1 - r) / (1 - d))


def soft_active(x: Tensor, threshold: float = 0.1, width: float = 0.05) -> Tensor:
    """Differentiable 'is active': sigmoid((x - threshold) / width). The sim passes the
    pre-activation (negative when off); energy passes |h|, where a silent unit sits at 0, so it uses
    width = threshold / 5 (a silent unit counts 0.007)."""
    return torch.sigmoid((x - threshold) / width)


def _masked_mean(act: Tensor, mask: Tensor | None, dim: int) -> tuple[Tensor, Tensor]:
    if mask is None:
        return act.mean(dim), torch.ones(act.shape[1 - dim], dtype=torch.bool, device=act.device)
    m = mask.to(act.dtype)
    cnt = m.sum(dim)
    return (act * m).sum(dim) / cnt.clamp_min(1), cnt > 0


def population_kl(act: Tensor, density: float, mask: Tensor | None = None) -> Tensor:
    """act: (rows = tokens, units). Per token, the share of active units vs density; mean over
    tokens. mask (same shape, bool): units that count (energy's stale units); rows with none skip."""
    share, ok = _masked_mean(act, mask, 1)
    return kl_bernoulli(share[ok], density).mean() if bool(ok.any()) else act.sum() * 0


def unit_rates(act: Tensor, mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """Per unit, its firing rate over the rows (tokens) of this call; (rates, units with any row)."""
    return _masked_mean(act, mask, 0)


def unit_kl(act: Tensor, density: float, mask: Tensor | None = None) -> Tensor:
    """Per unit, its firing rate over the tokens vs density; mean over units."""
    rate, ok = unit_rates(act, mask)
    return kl_bernoulli(rate[ok], density).mean() if bool(ok.any()) else act.sum() * 0




try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only test machines
    triton = None


ACTIVATION_THRESHOLD = 1e-4
# KL soft count: a kept entry is active when |x| is above KL_THRESHOLD x its site's mean activity (each
# site's own scale, so one setting fits every site), width KL_THRESHOLD / 5 (soft_active above)
KL_THRESHOLD, KL_WIDTH = 0.1, 0.02
DENSITY_RANGE = (0.02, 0.8)  # a measured KL density is clamped here (<= 0.8 p, p = 1)


def energy_scan_reference(h: Tensor, e: Tensor, noise: Tensor, dose: Tensor, scale: float = 1.0,
                          want_c: bool = False):
    """h, noise: (T, M); e: (M,) state, updated in place; dose: [drive, cost, decay, exploration], (4,)
    or (4, M) (a dose per column, e.g. per model: ScanSite.dose_mult).
    Returns gate (T, M) in h's dtype and const (T, M) in h's dtype; with want_c also
    c (T, M) float32 = e * (1 - decay) + drive + noise, the energy before the token's activity cost."""
    if dose.dim() == 2:
        drive, cost, decay, expl = (v.float() for v in dose)
    else:
        drive, cost, decay, expl = (float(v) for v in dose)
    gates, consts, cs = [], [], []
    for t in range(h.shape[0]):
        x = h[t].float() / scale
        alive = x.abs() > ACTIVATION_THRESHOLD
        c = e * (1 - decay) + drive + expl * noise[t]
        cs.append(c.clone())
        ne = c - cost * torch.where(alive, x, 0.0).abs()
        fire, shut = ne >= 2.0, ne <= -2.0
        shut_v = torch.where(shut, e + 2.0, 0.0)
        ne = torch.where(fire, 0.0, torch.where(shut, -2.0, ne))
        gates.append((~fire & ~shut & alive).to(h.dtype))
        consts.append((torch.where(fire, 2.0, shut_v) * scale).to(h.dtype))
        e.copy_(ne)
    if want_c:
        return torch.stack(gates), torch.stack(consts), torch.stack(cs)
    return torch.stack(gates), torch.stack(consts)


if triton is not None:
    @triton.jit
    def _energy_scan_kernel(h_ptr, noise_ptr, e_ptr, gate_ptr, const_ptr, dose_ptr, c_ptr, T, M, scale, DR, DS,
                            BLOCK: tl.constexpr, STORE_C: tl.constexpr):
        # dose[k] at dose_ptr + k * DR + column * DS: (4,) is DR 1, DS 0; (4, M) is DR M, DS 1
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < M
        dcol = tl.where(mask, offs, 0) * DS
        drive = tl.load(dose_ptr + 0 * DR + dcol)
        cost = tl.load(dose_ptr + 1 * DR + dcol)
        decay = tl.load(dose_ptr + 2 * DR + dcol)
        expl = tl.load(dose_ptr + 3 * DR + dcol)
        e = tl.load(e_ptr + offs, mask=mask, other=0.0)
        for t in range(T):
            x = tl.load(h_ptr + t * M + offs, mask=mask, other=0.0).to(tl.float32) / scale
            nz = tl.load(noise_ptr + t * M + offs, mask=mask, other=0.0)
            alive = tl.abs(x) > 1e-4
            c = e * (1.0 - decay) + drive + expl * nz
            if STORE_C:
                tl.store(c_ptr + t * M + offs, c, mask=mask)
            ne = c - cost * tl.abs(tl.where(alive, x, 0.0))
            fire = ne >= 2.0
            shut = ne <= -2.0
            shut_v = tl.where(shut, e + 2.0, 0.0)
            ne = tl.where(fire, 0.0, tl.where(shut, -2.0, ne))
            keep = (fire == 0) & (shut == 0) & alive
            tl.store(gate_ptr + t * M + offs, keep.to(tl.float32).to(gate_ptr.dtype.element_ty), mask=mask)
            tl.store(const_ptr + t * M + offs,
                     (tl.where(fire, 2.0, shut_v) * scale).to(const_ptr.dtype.element_ty), mask=mask)
            e = ne
        tl.store(e_ptr + offs, e, mask=mask)


_TRITON_OK: dict[int, bool] = {}


def _triton_runs(device: torch.device) -> bool:
    """Whether the kernel launches on this GPU (a Triton build may ship no image for an old arch, e.g.
    sm_61 on some machines); tried once per device, the reference loop is used where it does not."""
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _TRITON_OK:
        try:
            with torch.cuda.device(idx):  # Triton launches on the current device
                z = torch.zeros(1, 1, device=device)
                _energy_scan_kernel[(1,)](z, z, torch.zeros(1, device=device), torch.empty_like(z), torch.empty_like(z),
                                          torch.zeros(4, device=device), z, 1, 1, 1.0, 1, 0, BLOCK=256,
                                          STORE_C=False)
                torch.cuda.synchronize(device)
            _TRITON_OK[idx] = True
        except (RuntimeError, ValueError) as err:
            import warnings
            warnings.warn(f"energy_scan: Triton kernel does not run on {device} ({err}); using the torch loop")
            _TRITON_OK[idx] = False
    return _TRITON_OK[idx]


def energy_scan(h: Tensor, e: Tensor, noise: Tensor, dose: Tensor, scale: float = 1.0, want_c: bool = False):
    """Same contract as energy_scan_reference; Triton on CUDA where it runs, the loop elsewhere."""
    if triton is None or not h.is_cuda or not _triton_runs(h.device):
        return energy_scan_reference(h, e, noise, dose, scale, want_c)
    h = h.contiguous()
    T, M = h.shape
    dose = dose.contiguous()
    assert dose.shape in ((4,), (4, M)), f"dose {tuple(dose.shape)}: expected (4,) or (4, {M})"
    dr, ds = (M, 1) if dose.dim() == 2 else (1, 0)
    gate = torch.empty_like(h)
    const = torch.empty_like(h)
    c = torch.empty((T, M), device=h.device, dtype=torch.float32) if want_c else gate
    block = 256
    with torch.cuda.device(h.device):  # Triton launches on the current device
        _energy_scan_kernel[(triton.cdiv(M, block),)](h, noise, e, gate, const, dose, c, T, M, float(scale),
                                                     dr, ds, BLOCK=block, STORE_C=want_c)
    return (gate, const, c) if want_c else (gate, const)


class _AddGrad(torch.autograd.Function):
    """Identity forward; backward adds energy's precomputed gradients to whatever flows back: the
    setpoint error's (its share |sp| / (|sp| + |g|) of the site's gradient recorded in
    owner.share_stats), the wake gradient and the KLs'. Skipped while owner.inject is False (a second backward over the same graph, e.g. the tether's, must not add them again).
    Inside a checkpointed layer it is recomputed with the forward, so nothing is kept across the step."""

    @staticmethod
    def forward(ctx, x, sp, wake, kl, owner, i):
        ctx.save_for_backward(sp, wake, kl)
        ctx.owner, ctx.i = owner, i
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        sp, wake, kl = ctx.saved_tensors
        owner = ctx.owner
        if not owner.inject:
            return g, None, None, None, None, None
        parts = owner.inject_parts
        if parts is not None:  # only some of energy's gradients (e.g. the KL's alone, for a hypergradient)
            sp = sp if "sp" in parts else sp[:0]
            wake = wake if "wake" in parts else wake[:0]
            kl = kl if "kl" in parts else kl[:0]
        extra = wake.to(g.dtype) if wake.numel() else torch.zeros_like(g)
        if kl.numel():
            extra = extra + kl.to(g.dtype)
        if sp.numel():
            ns, ng = sp.float().norm(), g.float().norm()
            owner.share_stats.setdefault(ctx.i, []).append(ns / (ns + ng + 1e-30))
            extra = extra + sp.to(g.dtype)
        return g + extra, None, None, None, None, None


@dataclass
class ScanSite:
    module: nn.Module
    mean: float  # mean |h / scale| on ordinary input
    scale: float = 1.0
    cost: float = 0.03
    flat_tokens: bool = False  # the module outputs (tokens, n), e.g. the vision merger
    density: float | None = None  # the KL's target active share; None = measured on the first call
    # per-site calibration (energy_calibrate.py; 1.0 / None = the shared dose): a neuron of mean
    # activity r x mean settles at energy decay_div * (1 - r / drive_mult), so drive_mult centres the
    # site's median neuron on the setpoint and decay_div sets the calm band's width (+-2 / decay_div)
    drive_mult: float = 1.0
    decay_div: float | None = None  # None = the energy's own decay_div
    cost_mult: float = 1.0
    wake: float = 1.0  # arousal: scales this site's dose like the dose itself (--wake-from-prediction)
    # per-neuron setpoints: each neuron's own long-run activity over the site mean (n,), clipped to a floor
    # and ceiling (actor_objective.apply_rates). Activity is read relative to it, so a neuron at its own
    # rate sits at the setpoint and only its own deviations move its energy (heterogeneous rates allowed:
    # a few busy neurons, most sparse); a fired or shut-off output is scaled back to the neuron's units.
    # None = one setpoint per site. (b * n,) instead: one vector per batch row, batch-major (an ensemble of
    # independent models in the batch, ScanEnergy.rows_independent).
    rate: Tensor | None = None
    # self-set per-neuron setpoints (no reference network): with rate_tau set, each neuron's setpoint follows
    # its own output activity (after energy, so forced firing counts; over the site mean) as a running
    # average with a time constant of rate_tau tokens, clipped to [rate_floor, rate_ceiling]. It starts at
    # the site setpoint (rate 1) and replaces `rate`. rate_tau should be far longer than the dose's
    # integration time, so energy still resists fast swings while each neuron settles at its own rate.
    # Updates only while ScanEnergy.adapt_rates is True, never on a checkpoint recompute. Not CUDA-graph
    # safe (a new tensor per call).
    rate_tau: float | None = None
    # what the self-set setpoint averages: "out" energy's output (forced firing counts, a shut-off counts as
    # silence), "in" energy's input (the neuron's own activity, so a shut-off cannot hold its own setpoint down),
    # "mixed" the output, except that an entry energy lowered (a shut-off) counts the neuron's own activity:
    # forced firing still counts, and a shut-off cannot hold its own setpoint down;
    # "blend" out + rate_blend x (mixed - out)
    rate_source: str = "mixed"
    # weight on "mixed" for rate_source "blend": a float, or (b,) one per batch row (rows_independent)
    rate_blend: float | Tensor = 0.0
    rate_floor: float = 0.1
    rate_ceiling: float = 10.0
    # layer level: a multiplier on the whole site's setpoints, () or (b,) (one per batch row when rows are
    # independent models), e.g. set by an outer controller on task loss. Scales the activity the setpoints
    # ask for (and a forced output), not the dose: drive stays cost x mean. None = 1. Must stay > 0.
    level: Tensor | None = None
    # dose multiplier per model (batch row), () or (b,): scales drive, cost, decay and exploration together
    # on top of ScanEnergy.set_dose, as set_dose(m, m) would for that row alone. None = 1. Must stay >= 0.
    dose_mult: Tensor | None = None
    # activation mean multiplier per model (batch row), () or (b,): that row's site mean is mean x mean_mult,
    # so it scales the drive and decay (the activity energy balances at), the KL's soft activity threshold and
    # the self-set setpoints' normalisation. Exploration noise stays as is (capped at 0.001 at any usual
    # dose). None = 1. Must stay > 0.
    mean_mult: Tensor | None = None


class ScanEnergy:
    """Energy on module outputs (B, T, n), stepped over T, state per (batch row, neuron).

    The parts, their defaults and trade-offs are in sili_quartz's energy/energy.py module docstring. Here: forced
    fire and shut-off, the setpoint error (`reactivity`, checked by `check_reactivity`), and the wake
    gradient (`wake_gradient`, default energy.WAKE_GRADIENT) and both KLs (`precision`,
    `unit_precision`, default energy.PRECISION_DEFAULT), all added in the backward. No top-p ceiling (p = 1).

    The dose at multiplier m: cost = base*m_cost, drive = cost*mean*m_drive,
    exploration = min(0.001, base*mean/4)*m_noise, decay = drive/decay_div,
    as in NeuronEnergy. `set_dose` writes the per-site dose tensors in place.
    """

    def __init__(self, sites: list[ScanSite], decay_div: float = 40.0, batch: int = 1, col: int = 0):
        """col > 1: column-averaged energy. Each neuron keeps its own energy state and
        decision, but the change energy makes to its output (fired/shut value minus
        its own value) is averaged over its column of `col` contiguous neurons, so
        one silenced or forced neuron moves the column by 1/col. Sites whose width
        is not a multiple of col are left per-neuron."""
        self.sites, self.decay_div, self.batch, self.col = sites, decay_div, batch, col
        self.enabled = True
        # rows_independent: each batch row is a separate model (an ensemble of seeds run as one batch). The
        # unit KL takes each row's rates over the call's tokens instead of over tokens x rows, and the
        # setpoint error and both KLs are summed over rows instead of averaged, so every row gets the
        # gradient it would get alone. False: rows are samples of one model (the default).
        self.rows_independent = False
        self.adapt_rates = True  # self-set setpoints (ScanSite.rate_tau) follow activity while True
        self.seen_entries = 0  # entries seen since the last forced_share()
        # setpoint error (as energy.EnergyDynamics): with reactivity > 0 and grad enabled, each call adds
        # reactivity / 2 * sum over units of (c - cost * |x| - setpoint)^2, averaged over the call's
        # tokens (reactivity is per token: one setting at any window length), c = the energy before the
        # token's activity cost (detached); its gradient raises |x| of a neuron whose energy sits above
        # the setpoint (too quiet) and lowers it below (too busy). Read with aux_loss() after the forward.
        # On by default at energy.REACTIVITY_DEFAULT; 0 = off.
        self.reactivity, self.setpoint = REACTIVITY_DEFAULT, 1.0
        # energy.check_reactivity: warns above REACTIVITY_WARN, raises above this (None = no limit, for ablations)
        self.reactivity_limit: float | None = REACTIVITY_MAX
        self._reactivity_warned = False
        # wake gradient (energy.WAKE_GRADIENT): a forced-fired entry outputs a constant, so its neuron gets
        # no gradient from the task; this adds exactly wake_gradient * a fixed random sign there in the
        # backward (0 = off). Signs are per (site, neuron), fixed by wake_seed.
        self.wake_gradient = WAKE_GRADIENT
        self.wake_seed = 0
        self.wake_signs: list[Tensor | None] = [None] * len(sites)
        self.aux_terms: list[Tensor] = []
        # share_stats[site]: the setpoint's share |sp| / (|sp| + |g|) of the gradient at the site in this
        # step's backwards, g = everything else arriving there (setpoint_shares() reads them). Under Adam
        # the share, not r, decides a step's direction; a layer nothing else trains has share ~1 and is
        # moved by the setpoint alone (as intended: energy-driven exploration), at Adam's full step size
        self.share_stats: dict[int, list[Tensor]] = {}
        self.inject = True  # False: the backward adds no energy gradients (a second backward, _AddGrad)
        # a subset of {"sp", "wake", "kl"}: the backward adds only those of energy's gradients; None = all
        self.inject_parts: set[str] | None = None
        # KL weight per model (batch row, rows_independent), (b,): multiplies both KLs' gradient for that row
        # on top of precision (each row's KL terms touch only its own entries). None = 1. Must stay >= 0.
        self.precision_mult: Tensor | None = None
        # both KLs (population_kl and unit_kl above), on a soft count: a kept
        # entry counts soft_active(|x| / (scale * mean)), a fired or held shut-off entry counts 1 with no
        # gradient (its output is a constant). Rows = tokens x batch rows, units = the site's neurons.
        # Gradient computed per call on the detached input and added in the backward. density: the site's
        # own active share on its first call (sili_quartz energy.py's guide: match the data's real activity), clamped
        # to DENSITY_RANGE, unless ScanSite.density sets it. 0 = off.
        self.precision = PRECISION_DEFAULT
        self.unit_precision: float | None = None  # None = precision (both KLs, as EnergyDynamics)
        self.densities: list[float | None] = [s.density for s in sites]
        self.kl_terms: list[Tensor] = []
        # trace_mode "share": trace[site] = share of each position's neurons forced or shut off;
        # "setpoint": mean over the position's neurons of |energy - setpoint| (energy after the
        # token's activity cost), the setpoint distance used as the energy reward
        self.trace_mode = "share"
        # effects False: energy still accumulates (states, traces, setpoint distances) but leaves the
        # module outputs unchanged, e.g. an actor that reads its energy (interoception) without the dose
        self.effects = True
        self.states: list[Tensor | None] = [None] * len(sites)
        self.doses: list[Tensor | None] = [None] * len(sites)
        self.fired: list[Tensor | None] = [None] * len(sites)  # running device counters
        self.intervened: list[Tensor | None] = [None] * len(sites)  # forced to fire or shut off
        self.mult = (1.0, 1.0, 1.0)
        # trace_sites: record, per call, the share of each position's neurons that energy
        # forced to fire or shut off (batch 1), in trace[site] (T,); None = off
        self.trace_sites: set[int] | None = None
        self.trace: dict[int, Tensor] = {}
        # trace_mode "setpoint" also keeps the signed gap, mean(energy - setpoint) per position: above 0 =
        # the site's neurons spend less than they charge (underactive, "groggy"), below 0 = overactive
        self.trace_signed: dict[int, Tensor] = {}
        # training mode (begin_step): each call restarts from the step's saved
        # state with the step's noise, so a checkpointed layer's recompute in
        # backward gives exactly the forward's output
        self.step_seed: int | None = None
        self.snapshots: list[Tensor | None] = [None] * len(sites)
        self.handles = [s.module.register_forward_hook(self._hook(i)) for i, s in enumerate(sites)]

    def _dose_values(self, site: ScanSite) -> list[float]:
        mc, mn, md = self.mult
        cost = site.cost * site.cost_mult * site.wake * mc
        drive = cost * site.mean * site.drive_mult * md
        expl = min(0.001, site.cost * site.mean / 4) * mn * site.wake  # wake scales the whole dose, noise too
        div = site.decay_div if site.decay_div is not None else self.decay_div
        decay = drive / div if div else 0.0
        return [drive, cost, decay, expl]

    def set_dose(self, cost_scale: float = 1.0, noise_scale: float = 1.0, drive_scale: float = 1.0) -> None:
        self.mult = (cost_scale, noise_scale, drive_scale)
        for i, site in enumerate(self.sites):
            if self.doses[i] is not None:
                self.doses[i].copy_(torch.tensor(self._dose_values(site)))

    def layer_distances(self, n_layers: int, groups: int = 8) -> list[float]:
        """Interoception: mean |energy - setpoint| over each group of layers' MLP (site l) and
        attention (site n_layers + l) neurons, from the current states (after the last token)."""
        per = n_layers // groups
        out = []
        for g in range(groups):
            vals = [float((self.states[i] - self.setpoint).abs().mean())
                    for l in range(g * per, (g + 1) * per) for i in (l, n_layers + l)
                    if i < len(self.states) and self.states[i] is not None]
            out.append(sum(vals) / len(vals) if vals else float(self.setpoint))
        return out

    def aux_loss(self) -> Tensor | None:
        """The setpoint error's value in this step's forward, for logging (None if off or empty).
        Its gradient is already added in the backward of every site the backward reaches."""
        return torch.stack(self.aux_terms).sum() if self.aux_terms else None

    def kl_loss(self) -> Tensor | None:
        """Both KLs' value in this step's forward, for logging (their gradient is added in the backward)."""
        return torch.stack(self.kl_terms).sum() if self.kl_terms else None

    def setpoint_shares(self) -> dict[int, float]:
        """Site -> the setpoint's share of the site's gradient, mean over this step's backwards
        (empty when the setpoint is off). Syncs."""
        return {i: float(torch.stack(v).mean()) for i, v in self.share_stats.items() if v}

    def begin_step(self, seed: int, at_rest: bool = True) -> None:
        """Training: start a step (one replayed window). at_rest: energy starts at 0."""
        self.aux_terms = []  # also drops terms a checkpointed recompute added during the last backward
        self.kl_terms = []
        self.share_stats = {}
        self.step_seed = seed
        self.snapshots = [None] * len(self.sites)
        if at_rest:
            self.reset()

    def end_step(self) -> None:
        self.step_seed = None
        self.snapshots = [None] * len(self.sites)

    def reset(self) -> None:
        for st in self.states:
            if st is not None:
                st.zero_()

    def apply(self, i: int, h: Tensor) -> Tensor:
        """Energy of site i on h: (B, T, n), or (B, n) for one decode step."""
        site = self.sites[i]
        one_step = h.dim() == 2
        if one_step:
            h = h[:, None]
        b, t, n = h.shape
        if self.states[i] is None or self.states[i].numel() != b * n:
            self.states[i] = torch.zeros(b * n, device=h.device, dtype=torch.float32)  # at rest
            self.doses[i] = torch.tensor(self._dose_values(site), device=h.device, dtype=torch.float32)
            self.fired[i] = torch.zeros((), device=h.device, dtype=torch.float32)
            self.intervened[i] = torch.zeros((), device=h.device, dtype=torch.float32)
        x = h.transpose(0, 1).reshape(t, b * n)
        self.seen_entries += t * b * n
        rate = None
        if site.rate_tau is not None:
            assert 0.0 < site.rate_floor <= 1.0 <= site.rate_ceiling < float("inf"), \
                f"site {i}: self-set rate bounds must hold the start (1): {site.rate_floor}, {site.rate_ceiling}"
            k = b * n if self.rows_independent else n
            if site.rate is None or site.rate.numel() != k:
                site.rate = torch.ones(k, device=h.device, dtype=torch.float32)  # start at the site setpoint
        if site.rate is not None:
            if site.rate.device != x.device:  # once, on the first (eager) call: no host copy under CUDA graph capture
                site.rate = site.rate.to(x.device)
            rate = site.rate.to(dtype=x.dtype)
            if rate.numel() != b * n:
                assert rate.numel() == n, f"site {i}: rate has {rate.numel()} entries, expected {n} or {b * n}"
                rate = rate.repeat(b)  # (b * n,), rows are batch-major
        lvl = None
        if site.level is not None:
            lvl = site.level.to(device=x.device, dtype=x.dtype).reshape(-1)
            assert lvl.numel() in (1, b), f"site {i}: level has {lvl.numel()} entries, expected 1 or {b}"
            lvl = lvl.repeat_interleave(n) if lvl.numel() == b else lvl.expand(b * n)
            rate = lvl if rate is None else rate * lvl
        if rate is not None:
            x = x / rate
        dose = self.doses[i]
        if site.dose_mult is not None:
            dm = site.dose_mult.to(device=x.device, dtype=torch.float32).reshape(-1)
            assert dm.numel() in (1, b), f"site {i}: dose_mult has {dm.numel()} entries, expected 1 or {b}"
            dm = dm.repeat_interleave(n) if dm.numel() == b else dm.expand(b * n)
            dose = dose[:, None] * dm[None, :]  # (4, b * n)
        mm = None
        if site.mean_mult is not None:
            mm = site.mean_mult.to(device=x.device, dtype=torch.float32).reshape(-1)
            assert mm.numel() in (1, b), f"site {i}: mean_mult has {mm.numel()} entries, expected 1 or {b}"
            mm = mm.repeat_interleave(n) if mm.numel() == b else mm.expand(b * n)
            on = torch.tensor([1.0, 0.0, 1.0, 0.0], device=x.device)[:, None]  # drive and decay only
            dose = (dose if dose.dim() == 2 else dose[:, None]) * (1 + on * (mm[None, :] - 1))
        recompute = False
        if self.step_seed is None:
            noise = torch.randn(t, b * n, device=h.device, dtype=torch.float32)
        else:
            if self.snapshots[i] is None:
                self.snapshots[i] = self.states[i].clone()
            else:
                self.states[i].copy_(self.snapshots[i])
                recompute = True
            gen = torch.Generator(device=h.device).manual_seed(self.step_seed * 1000 + i)
            noise = torch.randn(t, b * n, device=h.device, dtype=torch.float32, generator=gen)
        tracing = self.trace_sites is not None and i in self.trace_sites and b == 1 and not one_step
        grad_on = torch.is_grad_enabled() and x.requires_grad
        want_aux = self.reactivity > 0 and grad_on
        want_wake = self.wake_gradient > 0 and grad_on and self.effects
        u_prec = self.precision if self.unit_precision is None else self.unit_precision
        want_kl = (self.precision > 0 or u_prec > 0) and grad_on and self.effects
        if want_aux:
            check_reactivity(self.reactivity, self.reactivity_limit, f"ScanEnergy site {i}", warn=not self._reactivity_warned)
            self._reactivity_warned = self._reactivity_warned or self.reactivity > REACTIVITY_WARN
        want_c = want_aux or want_wake or (tracing and self.trace_mode == "setpoint")
        c = None
        if want_c:
            gate, const, c = energy_scan(x.detach(), self.states[i], noise, dose, site.scale, want_c=True)
            cost = dose[1]
            sp_g = wake_g = x.new_zeros(0, dtype=torch.float32)
            if want_aux:
                # energy's setpoint error reactivity/2 * (c - cost*|x| - setpoint)^2: its gradient wrt x,
                # added in the backward (no graph kept); the value is kept for logging only
                dev = c - cost * (x.detach().float() / site.scale).abs() - self.setpoint
                # per token: the sum over tokens becomes a mean (per row when rows are separate models)
                r_tok = self.reactivity / (t if self.rows_independent else t * b)
                self.aux_terms.append((r_tok / 2 * dev.pow(2).sum()).detach())
                sp_g = r_tok * dev * (-cost * torch.sign(x.detach().float()) / site.scale)
            if want_wake:
                xs = (x.detach().float() / site.scale).abs()
                fired = (c - cost * torch.where(xs > ACTIVATION_THRESHOLD, xs, torch.zeros_like(xs))) >= 2.0
                if self.wake_signs[i] is None or self.wake_signs[i].numel() != b * n:
                    gen = torch.Generator().manual_seed(self.wake_seed * 1_000_003 + i)
                    self.wake_signs[i] = (torch.randint(0, 2, (b * n,), generator=gen) * 2 - 1).float().to(x.device)
                wake_g = self.wake_gradient * fired.float() * self.wake_signs[i]
            if sp_g.numel() or wake_g.numel():
                x = _AddGrad.apply(x, sp_g, wake_g, x.new_zeros(0, dtype=torch.float32), self, i)
        else:
            gate, const = energy_scan(x.detach(), self.states[i], noise, dose, site.scale)
        if want_kl:
            kl_g = self._kl_grad(i, x.detach(), gate, const, t, b, n, mm)
            x = _AddGrad.apply(x, x.new_zeros(0, dtype=torch.float32), x.new_zeros(0, dtype=torch.float32), kl_g,
                               self, i)
        if not self.effects:
            out = x
        elif self.col > 1 and n % self.col == 0:
            delta = x * (gate - 1) + const  # energy's change to each neuron's output
            out = x + delta.reshape(t, b * n // self.col, self.col).mean(-1, keepdim=True).expand(
                t, b * n // self.col, self.col).reshape(t, b * n)
        else:
            out = x * gate + const
        if rate is not None:
            out = out * rate  # back to the neuron's own units
        if site.rate_tau is not None and self.adapt_rates and not recompute:
            # running average of each neuron's output activity over the site mean, t tokens at once; a new
            # tensor (the old one is saved for this call's backward)
            assert site.rate_source in ("out", "in", "mixed", "blend"), site.rate_source
            own = x if rate is None else x * rate
            src = own if site.rate_source == "in" else out
            act = (src.detach().float() / site.scale).abs()
            if site.rate_source in ("mixed", "blend"):
                own_a = (own.detach().float() / site.scale).abs()
                mixed = torch.where(gate == 0, torch.maximum(act, own_a), act)
                if site.rate_source == "mixed":
                    act = mixed
                else:
                    w = site.rate_blend
                    if isinstance(w, Tensor) and w.numel() > 1:
                        assert w.numel() == b, (w.shape, b)
                        w = w.to(act.device, torch.float32).repeat_interleave(n)
                    act = act + w * (mixed - act)
            if lvl is not None:
                act = act / lvl.float()  # the setpoints are relative to the level
            act = act.mean(0) / site.mean
            if mm is not None:
                act = act / mm
            if site.rate.numel() == n and b > 1:
                act = act.view(b, n).mean(0)
            alpha = 1.0 - (1.0 - 1.0 / site.rate_tau) ** t
            site.rate = (site.rate * (1.0 - alpha) + alpha * act).clamp(site.rate_floor, site.rate_ceiling)
        self.fired[i].add_((gate == 0).sum())
        # forced to fire (const 2) or shut off while active; a held shut-off has const 0, so the
        # gate and the activity tell it apart from the dead zone
        hit = (const != 0) | ((gate == 0) & (x.detach().abs() / site.scale > ACTIVATION_THRESHOLD))
        self.intervened[i].add_(hit.sum())
        if tracing:
            if self.trace_mode == "setpoint":
                # energy after the token's activity cost, before the fire / shut-off reset
                e_after = c - dose[1] * (x.detach().float() / site.scale).abs()
                self.trace[i] = (e_after - self.setpoint).abs().mean(-1)
                self.trace_signed[i] = (e_after - self.setpoint).mean(-1)
            else:
                self.trace[i] = hit.float().mean(-1).detach()
        out = out.reshape(t, b, n).transpose(0, 1)
        return out[:, 0] if one_step else out

    def _kl_grad(self, i: int, x: Tensor, gate: Tensor, const: Tensor, t: int, b: int, n: int,
                 mm: Tensor | None = None) -> Tensor:
        """Both KLs on this call's soft count, their value kept in kl_terms; returns d KL / d x."""
        site = self.sites[i]
        u_prec = self.precision if self.unit_precision is None else self.unit_precision
        # its own small graph, with plain saved tensors: inside a non-reentrant checkpointed layer the
        # checkpoint's saved-tensor hooks would otherwise pack this graph too, and autograd.grad here
        # would recompute the whole layer (OOM on the trainer's first trained step)
        with torch.enable_grad(), torch.autograd.graph.saved_tensors_hooks(lambda v: v, lambda v: v):
            xs = x.float().requires_grad_(True)
            mean = site.mean if mm is None else site.mean * mm.to(xs.dtype)  # (b * n,) per row
            soft = soft_active(xs.abs() / (site.scale * mean), KL_THRESHOLD, KL_WIDTH)
            act = (soft * gate.float() + (const != 0).float()).reshape(t, b, n).reshape(t * b, n)
            if self.densities[i] is None:
                lo, hi = DENSITY_RANGE
                self.densities[i] = min(max(float(act.detach().mean()), lo), hi)
            d = self.densities[i]
            kl = act.sum() * 0
            if self.rows_independent:  # per model, summed over models
                if self.precision > 0:
                    kl = kl + self.precision * b * population_kl(act, d)  # mean over t * b rows, times b
                if u_prec > 0:
                    rates = act.reshape(t, b, n).mean(0)  # (b, n): each model's units over its tokens
                    kl = kl + u_prec * kl_bernoulli(rates, d).mean(-1).sum()
            else:
                if self.precision > 0:
                    kl = kl + self.precision * population_kl(act, d)
                if u_prec > 0:
                    kl = kl + u_prec * unit_kl(act, d)
            (g,) = torch.autograd.grad(kl, xs)
        self.kl_terms.append(kl.detach())
        if self.precision_mult is not None:
            pm = self.precision_mult.to(device=g.device, dtype=g.dtype).reshape(-1)
            assert pm.numel() in (1, b), f"precision_mult has {pm.numel()} entries, expected 1 or {b}"
            g = g * (pm.repeat_interleave(n) if pm.numel() == b else pm)
        return g

    def _hook(self, i: int):
        def hook(_module, _args, output):
            if not self.enabled:
                return None
            h = output[0] if isinstance(output, tuple) else output
            if self.sites[i].flat_tokens and h.dim() == 2:
                out = self.apply(i, h[None])[0]
            else:
                out = self.apply(i, h)
            return (out, *output[1:]) if isinstance(output, tuple) else out

        return hook

    def site_index(self, module: nn.Module) -> int | None:
        for i, s in enumerate(self.sites):
            if s.module is module:
                return i
        return None

    def load_states(self, states: list, device) -> None:
        """Start from saved states (e.g. the actor's, `snapshot_states`) instead of
        rest; entries that are None or of the wrong size are left as they are."""
        for i, st in enumerate(states):
            if st is None:
                continue
            self.states[i] = st.to(device=device, dtype=torch.float32).clone()
            self.doses[i] = torch.tensor(self._dose_values(self.sites[i]), device=device, dtype=torch.float32)
            self.fired[i] = torch.zeros((), device=device, dtype=torch.float32)
            self.intervened[i] = torch.zeros((), device=device, dtype=torch.float32)

    def snapshot_states(self) -> list:
        """The current states on the CPU, for load_states."""
        return [None if st is None else st.detach().cpu().clone() for st in self.states]

    def forced_share(self) -> float:
        """Share of the entries seen since the last call that energy forced to fire or shut off. Syncs."""
        total = sum(float(f) for f in self.intervened if f is not None)
        for f in self.intervened:
            if f is not None:
                f.zero_()
        seen, self.seen_entries = self.seen_entries, 0
        return total / seen if seen else 0.0

    def intervened_count(self) -> float:
        """Entries forced to fire or shut off since the last call. Syncs."""
        total = sum(float(f) for f in self.intervened if f is not None)
        for f in self.intervened:
            if f is not None:
                f.zero_()
        return total

    def changed_count(self) -> float:
        """Entries changed (fired, shut off or dead-zoned) since the last call. Syncs."""
        total = sum(float(f) for f in self.fired if f is not None)
        for f in self.fired:
            if f is not None:
                f.zero_()
        return total

    def remove(self) -> None:
        for hd in self.handles:
            hd.remove()


# -- helpers for wrapping a model --------------------------------------------------------------------


def measure_sites(model: nn.Module, modules: list[nn.Module], run) -> list[dict]:
    """Per module: its mean |h| ("mean") and each neuron's mean |h| over that ("rate", (n,)), while
    `run()` feeds ordinary input through `model` (energy off). Measure a healthy network: a zero-init one
    has no activity to measure."""
    sums: list[Tensor | None] = [None] * len(modules)
    counts = [0] * len(modules)

    def grab(i):
        def f(_m, _inp, out):
            h = (out[0] if isinstance(out, tuple) else out).detach().float().abs()
            h = h.reshape(-1, h.shape[-1])
            sums[i] = h.sum(0) if sums[i] is None else sums[i] + h.sum(0)
            counts[i] += h.shape[0]
        return f

    hs = [m.register_forward_hook(grab(i)) for i, m in enumerate(modules)]
    try:
        with torch.no_grad():
            run()
    finally:
        for h in hs:
            h.remove()
    out = []
    for s_, c in zip(sums, counts):
        assert s_ is not None and c > 0, "a module saw no input during run()"
        per = s_ / c
        mean = float(per.mean())
        out.append({"mean": mean, "rate": per / max(mean, 1e-12)})
    return out


def set_rates(energy: ScanEnergy, site: int, rate: Tensor, floor: float, ceiling: float) -> float:
    """Per-neuron setpoints for one site: `rate` (n,) or (batch * n,) is each neuron's activity over the
    site mean, clipped to [floor, ceiling] (0 < floor < ceiling < inf). drive_mult = div / (div - 1)
    puts a neuron at its own rate on the setpoint. Returns the share of neurons clipped."""
    assert 0.0 < floor < ceiling < float("inf"), \
        f"rate floor and ceiling must satisfy 0 < floor < ceiling < inf (got {floor}, {ceiling})"
    r = rate.float()
    assert bool(torch.isfinite(r).all()), "non-finite rates"
    s = energy.sites[site]
    s.rate = r.clamp(floor, ceiling)
    div = s.decay_div if s.decay_div is not None else energy.decay_div
    s.drive_mult = div / (div - 1)
    return float(((r < floor) | (r > ceiling)).float().mean())


def wrap_scan_energy(modules: list[nn.Module], means: list[float], dose: float = 0.33,
                     densities: list[float] | None = None) -> ScanEnergy:
    """ScanEnergy on each module's output at `dose` (cost and noise; drive follows cost). means: each
    module's ordinary mean |h| (measure_sites). densities: the KL's target active share per module (None:
    measured on the first call, which a zero-init model would set to the floor; pass a healthy one's).
    A neuron at the site mean sits on the setpoint (drive_mult = div / (div - 1))."""
    sites = [ScanSite(m, mean=mu, density=None if densities is None else densities[i])
             for i, (m, mu) in enumerate(zip(modules, means))]
    energy = ScanEnergy(sites)
    for s in sites:
        s.drive_mult = energy.decay_div / (energy.decay_div - 1)
    energy.set_dose(cost_scale=dose, noise_scale=dose)
    return energy
