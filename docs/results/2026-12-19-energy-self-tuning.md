# Energy self-tuning by task loss: meta-gradient and actor-critic (RNN, 2026-12-19)

Toy RNN (`example/ensemble`), tanh, self-set setpoints (`rate_tau` 1e3), dose 0.33, 32 seeds per arm.
Code: sili_quartz 75c3ec2 (`examples/energy_rnn`, since moved here). Data: Bee
`~/results_data/energy_rnn/tune_75c3ec2` (summary script `tune_summary.py` there). Baselines: fixed dose 0.33
and no energy from `level_5c58f20` (random init) and `dose_5c58f20` (zero, seizure).
Methods and sources: [../self-tuning-sources.md](../self-tuning-sources.md).

Arms (each knob per model, from the task loss only, starting at 1x):

| arm | what moves | how |
|---|---|---|
| meta_kl | KL weight | one-step hypergradient (Baydin 2018), Adam on log weight |
| meta_kl_trace | KL weight | the same with a decaying trace, 0.99 per step (Xu 2018) |
| ac_dose | dose | actor-critic, one action per 100 steps, bounds 0.01-10 |
| ac_mean | activation mean | actor-critic, bounds x0.1-x10 |
| ac_dose_mean | dose and mean | one actor-critic, both knobs |
| ac_kl | KL weight | actor-critic, bounds x1e-3-x1e2 |

Knob values below: log10 of the multiplier, median [q10, q90] over the 32 models, at the end.

## Latch alone

acc (one-class seeds/32, forced share, dead share); knob.

| arm | h1 | h4 | h64 |
|---|---|---|---|
| no energy | .978 (0, 0, 0) | .991 (0, 0, 0) | .974 (0, 0, 0) |
| fixed 0.33 | .730 (5, .07, 0) | .959 (1, .24, .03) | .779 (0, .23, .01) |
| meta_kl | .764 (5, .06, .06); −0.22 [−0.80, +0.38] | .954 (0, .21, .03); −0.13 | .762 (0, .24, 0); −0.09 |
| meta_kl_trace | .777 (5, .07, .03); −0.32 [−0.56, +1.21] | .976 (0, .19, 0); −0.25 | .801 (0, .21, 0); −0.39 |
| ac_dose | .696 (7, .13, .09); +0.01 [−0.21, +0.27] | .960 (1, .22, .02); −0.02 | .771 (0, .23, 0); −0.03 |
| ac_mean | **.830** (3, 0, 0); −0.07 [−0.48, +0.12] | .971 (0, .11, .02); −0.06 | **.940** (0, .07, 0); −0.04 [−0.47, +0.29] |
| ac_dose_mean | .781 (6, .07, .06); dose +0.01, mean −0.06 | .968 (0, .17, .09); dose −0.02, mean −0.18 | **.922** (0, .10, .04); dose −0.06, mean −0.14 |
| ac_kl | .736 (7, .08, .06); +0.00 [−0.35, +0.34] | .925 (2, .24, .05); −0.03 | .822 (0, .22, .01); −0.07 |

Standard errors: h1 ~.04-.05, h4 ~.02, h64 fixed .041, ac_mean .024, ac_dose_mean .024.

## Curriculum (sine → copy → char → rare → latch, hidden 64)

acc per task; latch forced; latch dead.

| arm | random | zero | seizure |
|---|---|---|---|
| no energy | .78/1.0/1.0/1.0/.97; 0; 0 | .06/.50/.50/0/.51; 0; 1.0 | .06/.50/.50/0/.51; 0; 1.0 |
| fixed 0.33 | .79/1.0/1.0/1.0/.81; .34; .02 | .77/1.0/1.0/1.0/.80; .35; .01 | .75/1.0/1.0/.98/.81; .41; 0 |
| meta_kl | .77/1.0/1.0/1.0/.76; .40; .01 | .76/1.0/1.0/.99/.80; .42; 0 | .76/1.0/1.0/1.0/.77; .43; .02 |
| meta_kl_trace | .80/1.0/1.0/1.0/.73; .57; .01 | .71/1.0/1.0/1.0/.76; .60; .01 | .73/1.0/1.0/1.0/.69; .60; .01 |
| ac_dose | .85/1.0/1.0/.98/.82; .14; .02 | .76/1.0/1.0/1.0/.77; .20; .02 | .72/1.0/1.0/.99/.80; .21; .03 |
| ac_mean | .70/1.0/1.0/1.0/.77; .09; .07 | .80/1.0/1.0/1.0/.81; .12; .10 | .81/.99/1.0/1.0/.74; .11; .03 |
| ac_dose_mean | .79/1.0/1.0/.99/.85; .10; .08 | .80/1.0/1.0/.98/.77; .12; .07 | .71/1.0/1.0/.97/.84; .12; .10 |
| ac_kl | .78/1.0/1.0/1.0/.78; .37; .02 | .70/1.0/1.0/1.0/.78; .40; .01 | .71/1.0/1.0/1.0/.79; .44; 0 |

Random-init latch standard errors ~.03 (fixed .807, ac_dose_mean .851, meta_kl_trace .733).

Knob at each task end (sine/copy/char/rare/latch, random init; zero and seizure alike):
- meta_kl: −0.03/−0.06/−0.08/−0.06/−0.12 (spread ±0.2).
- meta_kl_trace: −1.33/−1.81/−2.31/−2.38/−2.47 (KL weight falls steadily to ~1/300).
- ac_dose: −0.08/−0.14/−0.08/−0.17/−0.09, q10 ~−1.0, q90 ~+0.5.
- ac_mean: −0.15/−0.22/−0.25/−0.24/−0.26.
- ac_dose_mean: dose −0.11…−0.18, mean −0.25…−0.40.
- ac_kl: −0.19/−0.49/−0.60/−0.70/−0.66.

## Delay (1000 epochs, hidden 64)

Final mean k (max) as in the dose-control doc (k = delays passed + 1); forced share; knob at end.

| arm | random | zero | seizure |
|---|---|---|---|
| no energy | 4.50 (6) | 1.00 (1) | 1.00 (1) |
| fixed 0.33 | 5.12 (6); .04 | 3.31 (5); .34 | 3.81 (5); .29 |
| meta_kl | 5.34 (7); .06; +0.04 | 3.34 (5); .32; −0.00 | 3.56 (5); .29; −0.04 |
| meta_kl_trace | 5.00 (6); .05; +0.07 | 3.47 (5); .29; −0.52 | 3.66 (5); .26; −0.39 |
| ac_dose | 5.09 (7); .06; +0.02 [−0.68, +0.57] | 3.34 (4); .29; −0.01 | 3.59 (5); .26; −0.02 |
| ac_mean | 4.69 (6); .03; −0.27 | 3.28 (5); .23; −0.43 | 3.19 (4); .22; −0.35 |
| ac_dose_mean | 4.62 (7); .04; dose −0.16, mean −0.15 | 3.59 (5); .25; dose −0.24, mean −0.45 | 3.56 (6); .21; dose −0.08, mean −0.30 |
| ac_kl | 5.34 (6); .05; −0.07 | 3.50 (5); .32; −0.14 | 3.50 (5); .28; −0.23 |

Standard error of the random-init fixed arm: 0.12.

## Task switch: 200 quiet epochs (loss = mean h², the hidden state silent), then delay 1000

Random init. Quiet mean |h| (epoch 0 / 10 / 200); forced share in the quiet phase; delay k after it (k = passed + 1, se ~0.08-0.11).

| arm | quiet \|h\| | quiet forced | delay k (max) | delay forced |
|---|---|---|---|---|
| no energy | .014 / .000 / .000 | 0 | 2.19 (3) | 0 |
| fixed 0.01 | .070 / .026 / .051 | 0 | 2.69 (3) | 0 |
| fixed 0.33 | .069 / .035 / .057 | 0 | 2.69 (3) | .40 |
| fixed 1 | .101 / .052 / .067 | .005 → 0 | 3.19 (4) | .09 |
| meta_kl | .069 / .035 / .056 | 0 | 2.84 (3) | .41 |
| meta_kl_trace | .068 / .030 / .055 | 0 | 3.09 (4) | .28 |
| ac_dose | .069 / .038 / .054 | 0 | 2.97 (5) | .33 |
| ac_mean | .078 / .042 / .054 | 0 | 3.25 (4) | .56 |
| ac_dose_mean | .072 / .042 / .054 | 0 | 3.09 (4) | .42 |
| ac_kl | .070 / .037 / .053 | 0 | 2.78 (3) | .35 |

Without the quiet phase the same delay reaches 4.50 (no energy) and 5.12 (fixed 0.33).

Knob trajectory (median, [q10, q90]):
- ac_dose: 0 → −0.19 [−0.56, +0.07] at quiet end → −0.15 (delay 0) → −0.22 (300) → −0.23 (600) → −0.12 [−0.81, +0.22] (990).
- ac_dose_mean: dose −0.13 at quiet end, −0.12…−0.16 through delay; mean −0.08 → −0.38.
- ac_mean: −0.03 at quiet end → −0.14 (100) → −0.33 (300) → −0.48 (990).
- ac_kl: −0.23 at quiet end, −0.22…−0.29 through delay.
- meta_kl: +0.07 at quiet end, +0.04…+0.10 through delay.
- meta_kl_trace: −0.73 at quiet end → −1.04 (990).

Self-set setpoints after the switch (fixed 0.33): median setpoint per model 0.10 (the floor) at the end
of the delay phase, in every model checked; delay without the quiet phase ends at ~1.4.

## Observations

- Actor-critic on the activation mean (alone or with the dose) is the only arm that changes latch alone
  beyond the standard error: h64 .94 / .92 vs .78 fixed, with forcing .07-.10 vs .23; h1 .83 vs .73
  (about 2 se). Its median knob barely moves (−0.04 to −0.14 decades); the spread across models
  (q10 −0.5) is what differs from fixed.
- No arm recovers the no-energy latch (.97) in the curriculum; best is ac_dose_mean .85 (fixed .81).
- One-step meta-gradient barely moves the KL weight (±0.1 decade). With the trace it drives the KL weight
  down steadily (to ~1/300 by curriculum end), and the curriculum latch gets worse (.73) with more forcing
  (.57). On delay zero/seizure it is about even with fixed.
- Delay: no arm clearly beats fixed 0.33 on random init (all within ~0.5 of 5.12, se 0.12); ac_mean and
  ac_dose_mean are lower (4.6-4.7).
- Dose does not separate per task: medians stay within ±0.25 decades of the start everywhere; only the
  spread across models grows.
- Task switch: the quiet task drives no forcing in any energy arm (energy never fights it), and the dose
  only drops ~0.2 decades. The quiet phase costs every arm about 2 delay steps, no energy included. After
  it, energy intervenes (fires or shuts off) on 28-56% of entries during delay at dose 0.33 (vs ~5%
  without the quiet phase), and the self-set setpoints are at their 0.1 floor at the end of delay (~1.4
  without the quiet phase). The dose does not rise again; what stays stuck is the setpoints. Without
  energy the quiet phase leaves the net silent (|h| 0) and delay reaches only 2.19.
