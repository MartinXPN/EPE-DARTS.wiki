# Amended hessian computation

## Literature
* [Stabilizing DARTS with Amended Gradient Estimation on Architectural Parameters](https://arxiv.org/abs/1910.11831)
* [Bayesian Active Learning for Classification and Preference Learning](https://arxiv.org/abs/1112.5745)

## Experiments
In all of these experiments, the logging of alpha values is improved and we also log the raw values of the weights.

* Vanilla DARTS with raw alpha values logged: https://wandb.ai/martin97/pruning/runs/2vr0o8an
* Sigmoid DARTS with raw alpha values logged: https://wandb.ai/martin97/pruning/runs/2etek801
* Vanilla DARTS with amended hessian: https://wandb.ai/martin97/pruning/runs/279cpzat
* Sigmoid DARTS with amended hessian: https://wandb.ai/martin97/pruning/runs/1vo9z3st
* Pruning vanilla DARTS with amended hessian: https://wandb.ai/martin97/pruning/runs/3ocer76c
* Pruning sigmoid DARTS with amended hessian: https://wandb.ai/martin97/pruning/runs/1w9ky1vs


## Discussion
* Maybe one-level optimization is actually better than bi-level one and is more stable. There are several papers claiming it (https://arxiv.org/pdf/2012.11337.pdf, https://www.cmu.edu/epp/patents/events/aaai21/aaaicontent/papers/geometry-aware-gradient-algorithms-for-neural-architecture-search.pdf)
* We can try to explicitly penalize the none-connections in the loss function
* [GOLD-NAS: Gradual, One-Level, Differentiable](https://arxiv.org/pdf/2007.03331.pdf) can be used to generate initial architectures which can be evaluated with successive halving (hyperband or hyperjump). 
