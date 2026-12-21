# Final verifying sweep: fixed dose, mixed setpoints, actor-critic, and the decaying-authority combo (RNN, 2026-12-20)

Toy RNN (`example/ensemble`), tanh, self-set setpoints (`rate_tau` 1e3), dose 0.33, 32 seeds per arm, all on
one code version: EnergyWrapper b6a8136. Data: Bee `~/results_data/energy_rnn/final_b6a8136` (summary
`final_summary.py` one level up). Follows [2026-12-19-energy-mixed-setpoints.md](2026-12-19-energy-mixed-setpoints.md).

| arm | what it is |
|---|---|
| out_fixed | fixed dose, setpoints from energy's output (the old default) |
| mixed_fixed | fixed dose, mixed setpoints (output, with a shut-off counting the neuron's own activity) |
| ac_out | actor-critic on the activation mean (σ floor 0.2), output setpoints, full authority throughout |
| blend_t1e4 | actor-critic authority exp(−steps / 1e4) from the start, setpoints output → mixed as it falls |
| blend_t1e5 | the same with τ 1e5 steps |

The toy has no sleep annealing, so the blend arms' authority only decays: they are the "no annealing" case,
and ac_out stands in for a network that was just annealed. Steps: latch alone ~28k (blend_t1e4 authority .05
at the end, t1e5 .74); curriculum ~140k; delay 150k; switch 30k quiet + 300k delay.

## Latch alone

acc (se); one-class seeds/32; forced; knob (log10) at end.

| arm | h1 | h64 |
|---|---|---|
| out_fixed | .730 (.045); 5; .07 | .779 (.041); 0; .23 |
| mixed_fixed | .794 (.043); 2; 0 | .948 (.021); 0; .01 |
| ac_out | **.834** (.038); 3; 0; −0.09 | **.967** (.014); 0; .06; −0.07 |
| blend_t1e4 | .799 (.042); 3; 0 | .948 (.021); 0; .03 |
| blend_t1e5 | .808 (.042); 3; 0 | .916 (.025); 0; .07 |

No energy (level_5c58f20): .978 / .974.

## Curriculum (sine → copy → char → rare → latch, hidden 64)

acc per task; latch forced; latch dead share; knob at the end.

| arm | random | zero | seizure |
|---|---|---|---|
| out_fixed | .70/1.0/1.0/1.0/.79; .33; 0 | .73/1.0/1.0/.99/.84; .38; .01 | .71/1.0/1.0/1.0/.83; .33; .01 |
| mixed_fixed | .70/1.0/1.0/1.0/.80; 0; 0 | .75/1.0/1.0/1.0/.80; 0; 0 | .77/1.0/1.0/1.0/.78; 0; 0 |
| ac_out | .80/1.0/1.0/.99/**.85**; .15; **.19**; −0.81 | .76/.99/1.0/1.0/**.89**; .20; **.25**; −0.82 | .77/.99/1.0/1.0/**.89**; .22; **.29**; −0.81 |
| blend_t1e4 | .81/1.0/1.0/.98/.78; 0; 0 | .77/1.0/1.0/.98/.83; 0; 0 | .80/1.0/1.0/1.0/.83; 0; 0 |
| blend_t1e5 | .76/1.0/1.0/1.0/.79; 0; 0; −0.59 | .76/1.0/1.0/.99/.83; 0; 0; −0.41 | .72/.99/1.0/1.0/.81; 0; 0; −0.44 |

Latch standard errors .024-.037. No energy: random .78/1.0/1.0/1.0/.97, zero and seizure fail (.06/.50/.50/0/.51).

## Delay (1000 epochs)

k = delays passed + 1, (max), se; forced; setpoint (log10) at end.

| arm | random | zero | seizure |
|---|---|---|---|
| out_fixed | 4.97 (7), .13; .057; +0.14 | **3.44** (5), .13; .32; −1.00 | **3.62** (5), .12; .31; −1.00 |
| mixed_fixed | **5.31** (7), .16; 0; +0.14 | 3.22 (4), .09; .003; +0.14 | 3.31 (5), .13; .002; +0.14 |
| ac_out | 4.50 (6), .12; .021; +0.86 | 3.31 (4), .09; .27; +0.57 | 3.25 (5), .10; .20; +0.72 |
| blend_t1e4 | 4.72 (6), .16; 0; +0.14 | 3.22 (4), .11; .004; +0.14 | 3.25 (4), .11; .003; +0.14 |
| blend_t1e5 | 4.88 (6), .16; .007; +0.23 | 3.41 (5), .12; .087; +0.27 | 3.47 (5), .10; .078; +0.26 |

No energy: random 4.50, zero and seizure 1.00.

## Task switch (200 quiet epochs, then delay 2000)

| arm | k (max), se | forced | k at delay 100 / 500 | setpoint at delay 100 / 1990 | authority at delay 0 / 100 / 500 |
|---|---|---|---|---|---|
| out_fixed | 2.69 (3), .08 | .41 | 2.16 / 2.69 | −1.00 / −1.00 | - |
| mixed_fixed | 3.31 (4), .08 | .002 | 3.09 / 3.31 | −0.29 / +0.19 | - |
| ac_out | **3.44** (5), .10 | .61 | 2.88 / 3.44 | −1.00 / −1.00 | 1 |
| blend_t1e4 | 3.38 (5), .11 | .003 | 3.22 / 3.38 | −0.23 / +0.19 | .05 / .01 / 0 |
| blend_t1e5 | 2.94 (4), .08 | .048 | 2.62 / 2.94 | −0.65 / +0.19 | .74 / .64 / .35 |

No energy: 2.19.

## Observations

- These numbers repeat the earlier sweeps closely (same arms, now on one code version): e.g. mixed_fixed
  delay 5.31, switch 3.31; ac_out latch .834 / .967, switch 3.44; out_fixed latch .730 / .779.
- Best per task: actor-critic with full authority on latch alone (.834 / .967), curriculum latch (.85-.89) and
  the switch (3.44); mixed fixed dose on delay from random init (5.31); the old default on delay from zero and
  seizure (3.44 / 3.62).
- ac_out costs delay from random init (4.50 vs 5.31) and leaves 19-29% of neurons dead at the end of the
  curriculum, with the activation mean lowered 0.8 decades (no other arm has dead neurons there).
- blend_t1e4 (actor-critic gone by ~30k steps) ends close to mixed_fixed on most tasks, but delay from random
  init is lower (4.72 vs 5.31, ~2.6 se of the difference); its curriculum sine is higher (.77-.81 vs .70-.77).
- blend_t1e5 sits between ac_out and mixed_fixed on most tasks; it is the lowest blend on the switch (2.94),
  where its authority is still .35-.74 while the setpoints move to mixed.
- Largest gap to the best arm per task: out_fixed −.19 acc (latch h64) and −.75 k (switch); mixed_fixed −.31 k
  (seizure); ac_out −.81 k (delay random); blend_t1e4 −.59 k (delay random); blend_t1e5 −.50 k (switch).
