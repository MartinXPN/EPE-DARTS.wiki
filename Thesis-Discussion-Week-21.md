# Single-level optimization and bilevel with none-difference-penalty

There are some modifications to the logic of penalty:

"none" connections are penalized with 
```
loss += penalty * SUM[ none - mean(connections) ]
```

Both single-level and bi-level optimizations were implemented. They result in really very different architectures. Single-level ones are dominated by max-pooling and skip-connection operations. Bi-level ones are dominated by "none" connections.

## Experiments
* [Sigmoid] Single-Level seed=1: https://wandb.ai/martin97/pruning/runs/1wbummcp
* [Sigmoid] Single-Level seed=1: https://wandb.ai/martin97/pruning/runs/6l8xbj48
* [Sigmoid] Single-Level seed=1: https://wandb.ai/martin97/pruning/runs/7vs7235v


* [Softmax] Single-Level seed=1: https://wandb.ai/martin97/pruning/runs/2cz2c2i9
* [Softmax] Single-Level seed=1: https://wandb.ai/martin97/pruning/runs/24jmvk5m
* [Softmax] Single-Level seed=1: https://wandb.ai/martin97/pruning/runs/ig4oc0ub

* [Sigmoid] BiLevel penalty=0.1: https://wandb.ai/martin97/pruning/runs/3maid9fq
* [Sigmoid] BiLevel penalty=10:  https://wandb.ai/martin97/pruning/runs/cie1kutb
* [Softmax] BiLevel penalty=0.1: https://wandb.ai/martin97/pruning/runs/2g1eaw2u
* [Softmax] BiLevel penalty=10:  https://wandb.ai/martin97/pruning/runs/95r4zla7

