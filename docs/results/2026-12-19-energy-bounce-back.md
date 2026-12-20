# Bouncing back after a quiet task: actor-critic limits and setpoint source (RNN, 2026-12-19)

Toy RNN (`example/ensemble`), tanh, hidden 64, self-set setpoints (`rate_tau` 1e3), dose 0.33, 32 seeds
per arm, random init. Code: EnergyWrapper ba653c9. Data: Bee `~/results_data/energy_rnn/bounce_ba653c9`
(summary script `bounce_summary.py` one level up). Follows
[2026-12-19-energy-self-tuning.md](2026-12-19-energy-self-tuning.md): there the actor-critic on the
activation mean (`ac_mean`) was the only tuner kept, and after a quiet task the self-set setpoints sat at
their 0.1 floor.

Arms (one change each from `base`):

| arm | what it is |
|---|---|
| base | actor-critic on the activation mean, as in tune_75c3ec2 (σ floor 0.05) |
| reset | + restart the actor-critic's exploration (σ back to 0.3) and critic when a 100-step window's loss rises 4x above its running average; the knob value is kept |
| floor | + exploration σ never below 0.2 |
| leak | + knob pulled 1% per window back toward its start |
| in | actor-critic, setpoints average energy's input (the neuron's own activity) instead of its output |
| in_fixed | setpoints from the input, no actor-critic |
| fixed | no actor-critic, setpoints from the output (switch only) |
| none | no energy (switch only) |

Task switch: 200 quiet epochs (loss = mean h²), then delay for 2000 epochs (was 1000).
k = delays passed + 1; setpoint = per-model median setpoint, log10 of the multiple of the site mean
(floor −1.00, ceiling +1.00), median [q10, q90] over models; knob = log10 activation-mean multiplier.

## Task switch

| arm | delay k (max), se | delay forced | k at delay 100 / 200 / 500 / 1990 |
|---|---|---|---|
| none | 2.19 (3), .08 | 0 | 2.19 / 2.19 / 2.19 / 2.19 |
| fixed | 2.62 (3), .09 | .42 | 2.16 / 2.41 / 2.59 / 2.62 |
| base | 3.06 (4), .08 | .58 | 2.75 / 2.91 / 3.06 / 3.06 |
| reset | 3.31 (6), .11 | .56 | 2.94 / 3.22 / 3.31 / 3.31 |
| floor | 3.44 (5), .10 | .61 | 2.88 / 3.28 / 3.44 / 3.44 |
| leak | 2.91 (4), .09 | .42 | 2.34 / 2.69 / 2.88 / 2.91 |
| in | 3.09 (4), .10 | .002 | 3.00 / 3.09 / 3.09 / 3.09 |
| in_fixed | 3.38 (5), .12 | .002 | 3.19 / 3.38 / 3.38 / 3.38 |

tune_75c3ec2 (1000 delay epochs): ac_mean 3.25, fixed 2.69, none 2.19. Without the quiet phase:
fixed 5.12, none 4.50.

Setpoint, median [q10, q90] over models:

| arm | quiet 100 | delay 0 | delay 100 | delay 500 | delay 1990 |
|---|---|---|---|---|---|
| fixed | −1.00 [−1.00, −0.98] | −0.91 | −1.00 | −1.00 | −1.00 [−1.00, −1.00] |
| base | −0.95 | −0.89 | −1.00 [−1.00, −0.07] | −1.00 [−1.00, +0.25] | −1.00 [−1.00, −1.00] |
| reset | −0.96 | −0.89 | −1.00 [−1.00, +0.10] | −1.00 [−1.00, +0.18] | −1.00 [−1.00, −1.00] |
| floor | −0.95 | −0.90 | −1.00 [−1.00, −0.02] | −1.00 [−1.00, +0.27] | −1.00 [−1.00, −1.00] |
| leak | −0.98 | −0.92 | −1.00 | −1.00 | −1.00 [−1.00, −0.05] |
| in | −0.96 | −0.89 | −0.17 [−0.37, +0.16] | +0.16 [−0.01, +0.50] | +0.39 [+0.08, +0.96] |
| in_fixed | −1.00 | −0.91 | −0.23 [−0.42, −0.16] | +0.07 [+0.05, +0.10] | +0.19 [+0.18, +0.19] |

Actor-critic state (median σ; median critic weight; resets summed over the 32 models; knob median [q10, q90]):

| arm | quiet 0 | delay 0 | delay 100 | delay 500 | delay 1990 |
|---|---|---|---|---|---|
| base | σ .30, w 0 | σ .20, w −7.2; −0.05 | σ .15, w −7.1; −0.15 | σ .12, w −6.2; −0.38 | σ .13, w −5.1; −0.52 [−0.87, −0.21] |
| reset | σ .30, w 0 | σ .30, w 0, 36 resets; −0.05 | σ .25, w −1.5, 60; −0.29 | σ .19, w −2.2, 68; −0.53 | σ .16, w −1.9, 68; −0.71 [−0.89, −0.39] |
| floor | σ .30, w 0 | σ .22, w −7.2; −0.06 | σ .22, w −7.1; −0.18 | σ .23, w −6.0; −0.56 | σ .32, w −5.2; −0.74 [−0.98, −0.37] |
| leak | σ .30, w 0 | σ .17, w −7.2; −0.01 | σ .14, w −7.2; −0.06 | σ .08, w −5.9; −0.03 | σ .10, w −4.7; −0.00 [−0.09, +0.06] |
| in | σ .30, w 0 | σ .20, w −7.2; −0.08 | σ .15, w −7.1; −0.03 | σ .13, w −6.1; −0.06 | σ .13, w −4.6; −0.19 [−0.75, +0.11] |

Reset fired 4 times during the quiet phase, 32 more at the switch (about one per model), and 32 more in
the first ~200 delay epochs; none after that. Quiet phase in every energy arm: mean |h| .07-.08 → .05-.06,
forced ≤ .0003.

## Latch alone and delay without the switch (checks)

Latch: acc (one-class seeds/32, forced, dead); knob at end.

| arm | h1 | h64 |
|---|---|---|
| base | .830 (3, 0, 0); −0.07 | .940 (0, .07, 0); −0.04 |
| reset | .831 (3, 0, 0); −0.04 | .940 (0, .09, .03); −0.17 |
| floor | .834 (3, 0, 0); −0.09 | .967 (0, .06, .01); −0.07 |
| leak | .825 (3, 0, 0); −0.03 | .956 (0, .08, .01); −0.02 |
| in | .835 (3, 0, 0); −0.03 | .947 (0, 0, 0); −0.12 |
| in_fixed | .792 (2, 0, 0) | .959 (0, .01, 0) |

tune_75c3ec2: fixed .730 / .779, no energy .978 / .974.

Delay 1000 epochs, no quiet phase: k (max), se; forced; knob; setpoint and σ at the end.

| arm | k | forced | knob | setpoint | σ |
|---|---|---|---|---|---|
| base | 4.69 (6), .12 | .029 | −0.27 | +0.43 [+0.06, +0.99] | .13 |
| reset | 4.72 (7), .13 | .030 | −0.33 | +0.48 | .17 (31 resets) |
| floor | 4.66 (6), .11 | .022 | −0.61 | +0.82 | .33 |
| leak | 4.75 (6), .15 | .009 | −0.01 | +0.16 | .15 |
| in | 4.69 (6), .11 | .000 | −0.23 | +0.38 | .19 |
| in_fixed | 4.88 (7), .16 | .000 | - | +0.14 [+0.14, +0.15] | - |

tune_75c3ec2: fixed 5.12 (se .12), no energy 4.50.

## Observations

- No arm bounces back late. Every arm, no energy included, reaches its final k by delay ~500 and stays
  flat for the remaining 1500 epochs. The best arms after the switch (floor 3.44, in_fixed 3.38, reset
  3.31) stay well below delay without the quiet phase (4.7-5.1).
- With setpoints from energy's output, the setpoint trap holds in every actor-critic variant: median
  setpoint at the floor from delay 100 to the end; the q90 model rises partway (to +0.25 … +0.74) and
  falls back to the floor by delay 1990. Forcing stays .42-.61.
- Setpoints from energy's input leave the floor within 100 delay epochs (in: −0.17, then +0.39 by the
  end; in_fixed +0.19), and forcing drops to .002. Without the actor-critic this lifts delay k from 2.62
  (fixed) to 3.38; with it, 3.06 → 3.09. Input-sourced setpoints also make energy nearly silent on delay
  without the switch (forced .000) and on latch h64 (.00-.01).
- Actor-critic limits: reset (3.31) and floor (3.44) are above base (3.06) by ~2 and ~3 standard errors of
  the difference. Reset restores σ and zeroes the critic at the switch as designed. Floor holds σ at .2-.3.
  Both push the activation-mean knob further down (−0.7 vs −0.5 decades), without freeing the
  setpoints. Leak holds the knob at its start and is lowest of the actor-critic arms (2.91).
- The old σ at the switch was not tiny: base entered delay with σ .20 (from .30), shrinking to .12-.13. The
  critic weight sat at −7 at the switch in every arm without a reset; only the reset arm changed it.
- Checks hold: latch h64 .94-.97 for all arms (floor .967), h1 .79-.84; delay without the switch
  4.66-4.88, all within ~1.5 se of base.
- No energy also loses ~2.3 delay steps to the quiet phase (4.50 → 2.19) with no forcing at all, so part
  of the loss is the network itself (the quiet task trains it toward silence), not energy.

## Decision (user, 2026-12-19)

- Keep the actor-critic on the activation mean with an exploration floor of 0.2 (now the default in
  `self_tune.py` and `train.py --ac-sigma-floor`).
- The network's own loss of plasticity after the quiet task is what sleep annealing already handles in
  sili__new; no separate optimizer-reset work here.
