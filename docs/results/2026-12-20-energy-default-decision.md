# Decision: mixed self-set setpoints as the default (2026-12-20)

**Decision (user, 2026-12-20):** ScanEnergy's default is self-set per-neuron setpoints with
`rate_source="mixed"` at a fixed dose of 0.33. Alternatives for some situations: the actor-critic on the
activation mean (for networks annealed regularly), and its decaying-authority form (untested with real
annealing); see the README's "Defaults and alternatives". KISS: no tuner by default.

"Mixed": each neuron's setpoint is a slow running average (1e3 tokens) of energy's output, except that on
an entry energy shut off it counts the neuron's own activity. Reading the output alone traps a neuron after
a quiet stretch (a low setpoint shuts it off, the shut-off reads as silence, the setpoint stays at its
floor); reading the input alone copies the neuron, so energy almost never acts.

## The versions compared

All on one code version (EnergyWrapper 579c71c), toy ensemble RNN (`example/ensemble`, tanh), 32 seeds.
Data: Bee `~/results_data/energy_rnn/cmp_579c71c` (summary `cmp_summary.py` one level up).

| version | what it is |
|---|---|
| no energy | baseline |
| first EnergyWrapper energy | the original energy system, before sili__new existed (`--energy old`) |
| sili_quartz, reference setpoints | ScanEnergy with per-neuron setpoints taken from a trained reference network (calibration file), dose 0.33: sili_quartz before the oracle-free work |
| sili_quartz, self-set from output | self-set setpoints reading energy's output, dose 0.33: sili_quartz before this set of commits |
| **mixed** | the new default |

## Results

Latch: accuracy. Curriculum (sine → copy → char → rare → latch): latch accuracy at the end, by init.
Delay and switch: k = delays passed + 1. Forced: share of entries energy fired or shut off on delay from
random init (a healthy network).

| task | no energy | first EnergyWrapper | reference setpoints | self-set from output | **mixed** |
|---|---|---|---|---|---|
| latch, 1 hidden | .978 | .466 | .703 | .730 | **.794** |
| latch, 64 hidden | .974 | .521 | **.977** | .779 | .948 |
| curriculum latch, random | .98 | .46 | **.87** | .81 | .80 |
| curriculum latch, zero init | .51 (fails) | .51 (fails) | **.85** | .77 | .81 |
| curriculum latch, seizure init | .51 (fails) | .50 (fails) | **.85** | .76 | .74 |
| delay, random init | 4.56 | 1.00 | 3.41 | 5.12 | **5.31** |
| delay, zero init | 1.00 | 1.00 | 1.34 | **3.56** | 3.47 |
| delay, seizure init | 1.00 | 1.00 | 1.50 | **3.94** | 3.09 |
| task switch (200 quiet epochs, then delay) | 2.19 | 1.00 | 3.19 | 2.62 | **3.31** |
| forced share, delay random | 0 | .60 | .001 | .038 | .000 |
| needs a trained reference network | – | no | **yes** | no | no |

Standard errors: latch .01-.045; delay and switch k .08-.16. Run-to-run spread of the same arm on the same
seeds across sweeps (GPU nondeterminism) is about ±0.2 k: mixed on delay from seizure init gave 3.09 here,
3.31 in final_b6a8136 and 3.44 in rescue_3018137; from zero init 3.47, 3.22, 3.19.

The first EnergyWrapper energy forces nearly every entry (.6-1.0) and fails every task here, as in the
earlier comparison (ew_eac6a62: delay k 1, curriculum .08/.93/.94/.28). Reference setpoints match those
earlier runs too (delay 3.41).

## How much mixed improves

Over the first EnergyWrapper energy: on every task. Latch +.33 / +.43; curriculum latch +.30-.34 and every
curriculum task learned from zero and seizure inits (the old energy fails them); delay +4.3 (random),
+2.5 (zero), +2.1 (seizure); switch +2.3; forcing on a healthy network .60 → 0.

Over sili_quartz with reference setpoints: delay +1.9 (random), +2.1 (zero), +1.6 (seizure); switch +0.1;
latch 1 hidden +.09. It loses latch 64 hidden (−.03) and the curriculum latch (−.06 / −.04 / −.11), and it
needs no reference network.

Over sili_quartz self-set from output (the version just before): latch 1 hidden +.06 and 64 hidden +.17;
delay from random +0.2; switch +0.7 (the setpoints no longer stay at their floor after the quiet task);
forcing on a healthy network .038 → 0. It loses delay from seizure init (−0.85 here, −0.31 in
final_b6a8136, consistently lower) and zero init (−0.1, within the spread); curriculum latch within ±.04.

Over no energy: rescues zero and seizure inits (delay 1.00 → 3.1-3.5; curriculum fails → learned), task
switch +1.1, delay from random +0.75; costs latch 1 hidden (−.18) and the curriculum's latch (−.18 random).

## Not settled

- Every energy version still costs the latch at 1 hidden and the curriculum's latch against no energy.
- Rescue from a seizure is the one place the output-reading setpoints stay ahead.
- Reference setpoints are best on the latch tasks; mixed gets close without the reference.

Earlier results this builds on: [2026-12-19-energy-bounce-back.md](2026-12-19-energy-bounce-back.md),
[2026-12-19-energy-mixed-setpoints.md](2026-12-19-energy-mixed-setpoints.md),
[2026-12-20-energy-final-verify.md](2026-12-20-energy-final-verify.md).
