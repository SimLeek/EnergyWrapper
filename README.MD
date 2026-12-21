# EnergyWrapper

A Python library for wrapping neural networks in an energy system that:
* ensures neurons fire at some point (zero init hidden layers and RL action output layers can learn)
* stops pathalogical attractors from forming and undoes them
* Causes Curiosity RL on every set of neurons or layers it is applied to
* Causes hidden layers to act as input predictors when given no other learning functions

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

# Results

Larger error is worse.

Post training results from a "seizure init" RNN with a pathalogical attractor built in. The pathalogical attractor could not be removed through normal training:
[![RNN plot](plots/rnn_error_plot_seizure_char_control.png)]()
Post training results from the energy wrapped RNN:
[![RNN plot](plots/rnn_error_plot_seizure_char_wrapped.png)]()
copy task that's more repetitive. This time with a zero-init RNN. It was unable to learn:
[![RNN plot](plots/rnn_error_plot_zero_copy_control.png)]()
Post training on a wrapped neural network:
[![RNN plot](plots/rnn_error_plot_zero_copy_wrapped.png)]()
I'm pretty sure they overfit, but they didn't output the same thing over and over again, unlike the other RNNs.

## Supported activations

Energy works on activations that keep a gradient below zero: tanh, leaky ReLU, softplus, GELU, SiLU and
the like. Plain ReLU (and anything else that is flat at zero below zero) is not supported. Energy forces
a neuron's output, but the gradient it sends back (the setpoint error and the wake gradient) still has
to pass through the activation to reach the weights, and a dead ReLU passes none, so a dead neuron stays
dead. In the ensemble RNN test, energy revived zero- and seizure-initialised RNNs with leaky ReLU,
softplus and tanh, but zero-initialised ReLU stayed fully dead with or without it.

## Ensemble RNN tests

`example/ensemble/`: M seeds of BasicRNN trained side by side (one batch row per model), with no energy,
the first energy system (`old`), or ScanEnergy (`energywrap/scan_energy.py`) at several setpoint kinds.
- `train.py`: the train_example.py curriculum (sine, copy, char, rare, latch) from random, zero or seizure inits.
- `delay.py`: delayed recall with a growing delay; `--quiet-epochs` first trains a task that wants a silent
  hidden state (the task switch).
- `level_control.py`, `self_tune.py`: energy's knobs moved per model by the task loss.
- `summarize.py`, `rate_shape.py`: reading the logs.

Results are in `docs/results/`.

## Defaults and alternatives

Default: self-set per-neuron setpoints with `rate_source="mixed"` (energy's output, with a shut-off counting
the neuron's own activity), fixed dose 0.33. It had the smallest worst-case loss across the RNN tests
([docs/results/2026-12-20-energy-final-verify.md](docs/results/2026-12-20-energy-final-verify.md));
the decision and its gains over earlier versions: [docs/results/2026-12-20-energy-default-decision.md](docs/results/2026-12-20-energy-default-decision.md).

Alternatives for some situations:
* **Actor-critic on the activation mean** (`self_tune.ActorCritic`, σ floor 0.2, output setpoints): best on
  latch-like memory tasks and after a quiet task, but costs on delayed recall and left 19-29% of neurons
  dead by the end of a long curriculum. Suited to a network that is annealed (sleep) regularly, where its
  early-regime lock-in is undone; annealing does not revive shut-off neurons.
* **Decaying actor-critic authority** (`authority_tau`, `rate_source="blend"`): the actor-critic since the
  last `anneal()`, fading to the default as time since annealing grows. Untested with real annealing.

## Self-tuning

Energy's dose, activation mean and KL weight set per model from the task loss: methods and
sources in [docs/self-tuning-sources.md](docs/self-tuning-sources.md).

## Possible research

Ideas that came up while testing, not planned work.

* **Energy on the pre-activation.** Energy currently sets a neuron's output directly, like setting its
  firing rate. Pushing the pre-activation is closer to injecting current into a membrane, with the firing
  rate following the activation's transfer function. What would change:
  * forced values pass through the activation, so a saturating one caps them (forcing pre to 2 gives
    tanh 0.96), which limits how hard energy can push against a seizure;
  * exploration noise is damped wherever the activation's slope is small;
  * activity becomes signed, so it has to be read as act(pre) rather than |pre|, and a too-quiet neuron's
    setpoint push has to raise pre rather than |pre|;
  * the layer mean becomes E|z| = 0.80 for every activation;
  * the duplicate KL would compare pre-activations, not outputs, so it can miss neurons that differ before
    the activation but give the same output;
  * a layer-wide level scaling is no longer exact: before a nonlinearity, level x L no longer gives
    output x L.
* **Activations whose resting output isn't 0.** Energy charges for |output|, and shut-off means output 0.
  Softplus rests above 0 (softplus(0) = 0.69, softplus(-3) = 0.05) and sigmoid rests at 0.5, so a quiet
  neuron still pays for activity, and shut-off drives it to a value its activation never naturally reaches.
  Activity could instead be read relative to the activation's resting value. This may explain why energy
  made softplus worse on the RNN delay task (random start: 1.94 steps with energy vs 3.25 without), while
  tanh and leaky ReLU, which rest at 0, were helped.

## Installation

### Local Development (Editable Install)

```bash
# Clone the repository
git clone https://github.com/simleek/energywrapper.git
cd curious-rl

# Install in editable mode
pip install -e .
```

### Direct from GitHub

```bash
# Install latest from main branch
pip install git+https://github.com/simleek/energywrapper.git
```

## License

MIT License - see LICENSE file for details.

manual_qwen3_vl.py is under the apache 2.0 license

## Citation

If you use this library in your research, please cite:

```bibtex
@software{energywrapper,
  author = {SimLeek},
  title = {EnergyWrapper: A Python library for wrapping neural networks in an energy system},
  year = {2026},
  url = {https://github.com/simleek/energywrapper}
}
```
