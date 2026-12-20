# Setpoints from output, with a shut-off counting the neuron's own activity ("mixed", RNN, 2026-12-19)

Toy RNN (`example/ensemble`), tanh, hidden 64, self-set setpoints (`rate_tau` 1e3), dose 0.33, 32 seeds,
random init. Code: EnergyWrapper 3018137 (`--rate-source mixed`). Data: Bee
`~/results_data/energy_rnn/mixed_3018137` (summary `mixed_summary.py` one level up). Follows
[2026-12-19-energy-bounce-back.md](2026-12-19-energy-bounce-back.md), where output-sourced setpoints stayed
at their floor after a quiet task and input-sourced ones freed them but left energy almost never intervening.

"mixed": the setpoint averages energy's output, except that an entry energy lowered (a shut-off) counts the
neuron's own activity. Forced firing counts as with "out"; a shut-off cannot hold its own setpoint down.

Arms: `mixed` = actor-critic on the activation mean (σ floor 0.2) + mixed setpoints; `mixed_fixed` = mixed
setpoints, no tuner. References from bounce_ba653c9: `floor` (same actor-critic, output setpoints),
`fixed`, `in`, `in_fixed`.

## Task switch (200 quiet epochs, then delay 2000)

| arm | delay k (max), se | delay forced | setpoint at delay 100 / 500 / 1990 | knob at 1990 |
|---|---|---|---|---|
| fixed (out) | 2.62 (3), .09 | .42 | −1.00 / −1.00 / −1.00 | - |
| floor (out + AC) | 3.44 (5), .10 | .61 | −1.00 / −1.00 / −1.00 | −0.74 |
| in_fixed | 3.38 (5), .12 | .002 | −0.23 / +0.07 / +0.19 | - |
| in (AC, σ floor .05) | 3.09 (4), .10 | .002 | −0.17 / +0.16 / +0.39 | −0.19 |
| mixed_fixed | 3.31 (5), .11 | .003 | −0.25 / +0.07 / +0.19 [+0.18, +0.19] | - |
| mixed (AC) | 2.91 (4), .07 | .004 | −0.09 / +0.37 / +0.96 [+0.46, +1.00] | −0.77 [−0.93, −0.29] |

k reached by delay 100-200 in both mixed arms, flat after (mixed 2.88 → 2.91; mixed_fixed 3.06 → 3.31 by
200). No energy 2.19; without the quiet phase fixed 5.12, no energy 4.50.

## Checks: latch alone, delay without the switch

| arm | latch h1 | latch h64 | delay k (max), se | delay forced | setpoint at end |
|---|---|---|---|---|---|
| mixed (AC) | .835 (3 one-class, forced 0) | .979 (forced 0) | 4.44 (6), .14 | .000 | +0.65 [+0.11, +0.99] |
| mixed_fixed | .794 (2, 0) | .948 (.01) | 5.31 (7), .16 | .000 | +0.14 [+0.14, +0.15] |
| floor (out + AC) | .834 | .967 (.06) | 4.66 (6), .11 | .022 | +0.82 |
| in_fixed | .792 | .959 (.01) | 4.88 (7), .16 | .000 | +0.14 |

No energy: latch .978 / .974, delay 4.50. Fixed (out): latch .730 / .779, delay 5.12 (se .12).

## Observations

- Mixed setpoints leave the floor after the switch within 100 delay epochs, like input-sourced ones; mixed
  and input setpoints track each other closely (no tuner: +0.19 at the end in both).
- Forcing with mixed setpoints is as near zero as with input setpoints: .003-.004 after the switch, .000 on
  delay without it, 0-.01 on latch. Counting forced firing changed nothing measurable; in these runs energy
  almost never fires, and with output-sourced setpoints most of the intervention was shut-offs.
- With the actor-critic, mixed setpoints climb to the ceiling (+0.96) while the actor-critic lowers the
  activation mean (−0.77 decades), and delay after the switch is the lowest of the energy arms here (2.91).
- Without a tuner, mixed is the best delay seen without the switch (5.31 vs fixed 5.12, ~1 se) and after
  the switch is level with in_fixed (3.31 vs 3.38).
- Latch h64 with mixed + actor-critic is .979, level with no energy (.974).
- Open: with intervention near zero on these tasks, whether mixed setpoints still rescue the zero and
  seizure inits (where energy took delay from 1.00 to 3.3-3.8) is untested.
