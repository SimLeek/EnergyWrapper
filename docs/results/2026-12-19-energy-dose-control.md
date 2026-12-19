# Energy dose: fixed sweep, self-adjusting controllers, latch cost (RNN, 2026-12-19)

Toy RNN (`example/ensemble`), tanh, self-set setpoints (`rate_tau` 1e3), 32 seeds per arm.
Data: Bee `~/results_data/energy_rnn/{dose_5c58f20,dctl_2375393}` (baselines also from `level_5c58f20`).
Code: sili_quartz 2375393, `examples/energy_rnn` (since moved here as `example/ensemble`; per-model `ScanSite.dose_mult`, `LevelController` on `dose_mult`, `--precision`).

Tasks: **latch** alone (hidden 1/4/64), **curriculum** (sine → copy → char → rare → latch, hidden 64),
**delay** (k grows while solved, 1000 epochs, hidden 64). Inits: random, zero (all dead), seizure.

## Fixed dose (dose_5c58f20)

Latch alone, acc (one-class seeds/32, forced share):

| dose | h1 | h2 | h4 | h64 |
|---|---|---|---|---|
| none | .978 (0, 0) | .992 (0, 0) | .991 (0, 0) | .974 (0, 0) |
| 0.01 | .774 (4, 0) | .944 (0, 0) | .986 (0, 0) | .972 (0, 0) |
| 0.1 | .781 (3, 0) | .955 (0, 0) | .986 (0, 0) | .932 (0, 0) |
| 0.33 | .730 (5, .07) | .856 (4, .21) | .959 (1, .24) | .779 (0, .23) |
| 1 | .564 (16, .32) | .606 (14, .37) | .709 (5, .34) | .704 (0, .11) |

Curriculum latch (last task): none .97; every dose 0.01–0.33 gives .73–.83, dose 1 .65–.69.
Zero/seizure starts: none stays fully dead; dose 0.01 already revives them (0 forced, 0 dead).

Delay, final mean k (max):

| dose | random | zero | seizure |
|---|---|---|---|
| none | 4.50 (6) | 1.00 (1) | 1.00 (1) |
| 0.01 | 4.47 (6) | 2.91 (4) | 2.97 (4) |
| 0.1 | 4.31 (6) | 3.03 (4) | 3.25 (6) |
| 0.33 | 5.12 (6) | 3.31 (5) | 3.81 (5) |
| 1 | 6.06 (7) | 3.47 (4) | 3.84 (5) |

## What costs the latch (dctl_2375393, fixed dose 0.01, one piece off)

| arm | latch alone h1 | curriculum latch (on / off energy at test) | curriculum latch forced |
|---|---|---|---|
| no energy | .978 | .975 / .975 | 0 |
| dose 0.01, all pieces | .774 | .802 / .802 | 0 |
| KL off (`--precision 0`) | **.978** | .657 / .657 | 0 |
| setpoint gradient off (`--reactivity 0`) | .774 | .781 / .781 | 0 |
| fixed site setpoints (`--energy site`) | .756 | .873 / .534 | .37 |

Mean |h| at each curriculum task end (sine/copy/char/rare/latch): none .45/.69/.71/.70/.83;
dose 0.01 .49/.69/.73/.74/.91; KL off .39/.11/.10/.14/.98; site .50/.73/.57/.25/.31.

## Dose controllers (dctl_2375393)

Dose kept in log space, floor 0.01, 100-step windows on the task loss. Arms: **jitter** (SPSA, σ 0.2)
from 0.1 and from 1; **progress** (up while the loss is stuck, down while it falls ≥2%/window) from 0.1.

Latch alone: acc (one-class/32, forced); dose log10 median [q10, q90] at end:

| arm | h1 | h4 | h64 |
|---|---|---|---|
| jitter from 0.1 | .767 (4, .01); −0.93 [−1.3, −0.1] | .951 (0, .05); −0.84 [−2.0, +0.7] | .916 (1, .04); −0.93 [−1.7, +0.5] |
| jitter from 1 | .579 (12, .28); +0.05 [−0.6, +0.6] | .740 (6, .36); −0.36 [−1.7, +0.8] | .676 (2, .21); −0.18 [−0.9, +0.5] |
| progress from 0.1 | .650 (20, .36); +7.3 [−2.0, +17.4] | .913 (5, .14); −2.0 [−2.0, +2.3] | .923 (4, .08); −2.0 [−2.0, −0.4] |

Curriculum, random init, acc per task (sine/copy/char/rare/latch):

| arm | accuracy | latch forced | dose log10 median at latch end |
|---|---|---|---|
| jitter from 0.1 | .75/1.0/1.0/.94/.79 | .33 | −0.86 |
| jitter from 1 | .71/1.0/1.0/.90/.81 | .26 | −0.43 |
| progress from 0.1 | .71/1.0/.88/.91/.68 | .37 | −1.12 (q90 +8.8) |

Zero and seizure inits: same picture (latch .70–.78; progress loses char/rare to .89–.94 with 7–10% dead;
one zero-init progress seed went NaN at the end).

Delay, final mean k (max):

| arm | random | zero | seizure |
|---|---|---|---|
| jitter from 0.1 | 5.06 (7) | 3.00 (4) | 3.31 (5) |
| jitter from 1 | 5.66 (8) | 3.44 (5) | 3.59 (4) |
| progress from 0.1 | NaN from epoch 430 | NaN from 480 | NaN from 460 |

Progress on delay: the dose climbed to ~10^10.5 by epoch 250 and overflowed to NaN in all 32 seeds.
Jitter doses moved little from where they started (median stays within ~0.5 decade of the start).

## Open

- Progress mode has no ceiling: a stuck or solved task drives the dose without bound.
- Jitter does not separate per-task doses: final doses track the start, not the task.
- Curriculum latch cost at 0 forcing is not any single piece tested (KL off is worse there, site setpoints
  better only while energy forces 37% of entries).
