# Self-tuning energy: sources

Energy has knobs that each task wants set differently: the dose (how fast energy charges and drains:
`delta` and `gamma` scaled together, plus the decay and exploration noise), the activation mean (the
activity energy balances at), and the KL weight (how hard it pushes against co-firing or overly repetitive
neurons). The aim is for each model to set its own knobs from its task loss, with no per-task setup. Energy's
own forcing or reward is never used as the signal.

Tested in sili_quartz `examples/energy_rnn/self_tune.py` (branch `research/energy-controller`, 75c3ec2), on
EnergyWrapper's BasicRNN tasks plus a latch, delayed recall, and a task switch (first keep the hidden state
silent, which wants no energy, then delayed recall, which wants dose ~1).

## KL weight: meta-gradient

The KL acts only as a gradient added in the backward, so its effect on the next step's task loss can be
computed exactly: d L(t+1) / d log lambda = g_task(t+1) . d theta(t+1) / d log lambda.

- Baydin, Cornish, Martinez Rubio, Schmidt, Wood (2018). *Online Learning Rate Adaptation with Hypergradient
  Descent.* ICLR 2018. arXiv:1703.04782. The one-step form (arm `meta_kl`).
- Xu, van Hasselt, Silver (2018). *Meta-Gradient Reinforcement Learning.* NeurIPS 2018.
  https://arxiv.org/abs/1805.09801. Meta-parameters adapted online, with a trace decayed by mu that
  accumulates d theta / d eta over recent steps (arm `meta_kl_trace`, mu = 0.99).
- Xu, van Hasselt, Hessel, Oh, Singh, Silver (2020). *Meta-Gradient Reinforcement Learning with an Objective
  Discovered Online.* https://arxiv.org/abs/2007.08433
- Wu, Ren, Liao, Grosse (2018). *Understanding Short-Horizon Bias in Stochastic Meta-Optimization.* ICLR 2018.
  arXiv:1803.02021. Why greedy one-step hypergradients are biased (the reason for the trace arm).
- Micaelli, Storkey (2020). *Gradient-based Hyperparameter Optimization Over Long Horizons.*
  https://arxiv.org/abs/2007.07869. Greedy (horizon 1) solutions are poor; non-greedy forward-mode instead.
- Lee et al. (2022). *Online Hyperparameter Meta-Learning with Hypergradient Distillation.* ICLR 2022.
  https://arxiv.org/abs/2110.02508. Online, scalable, and less short-horizon bias, at once.
- Donini, Franceschi, Pontil, Majumder, Frasconi (2020). *MARTHE: Scheduling the Learning Rate via Online
  Hypergradients.* IJCAI 2020. https://ijcai.org/proceedings/2020/293

## Dose, activation mean (and KL weight): actor-critic

The dose and the mean act through on/off forcing thresholds (no gradient), and their payoff is delayed:
reviving a neuron only helps later. So the knob is an action. A Gaussian policy over its log value has
2 numbers per knob, and a linear critic on the last window's log loss has 2 numbers. The policy is trained on
the TD advantage of reward = -log loss per window.

- Xu, Qin, Wang, Liu (2017). *Reinforcement Learning for Learning Rate Control.*
  https://arxiv.org/abs/1705.11159. An actor sets SGD's learning rate during training and a critic scores
  it (arms `ac_dose`, `ac_mean`, `ac_dose_mean`, and `ac_kl` against the meta-gradient).
- Sutton, McAllester, Singh, Mansour (2000). *Policy Gradient Methods for Reinforcement Learning with
  Function Approximation.* NeurIPS 1999. The advantage / baseline form.

## Considered, not tested

- Population Based Training (Jaderberg et al. 2017, arXiv:1711.09846): needs a population of models; the
  target (one game agent) has one.
- (1+1)-ES with the 1/5th success rule (Rechenberg 1973): the optimal step size for hill climbing, but
  a noisy loss breaks its success counts.
- Jitter (SPSA, Spall 1992) and a learning-progress rule were tried before (sili_quartz
  docs/results/2026-12-19-energy-dose-control.md): jitter's doses stayed where they started, and the
  progress rule had no upper bound (the dose overflowed).
