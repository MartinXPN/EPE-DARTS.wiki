https://wandb.ai/martin97/baselines

https://wandb.ai/martin97/baselines-full-train

# Baseline models with DARTS search space and CIFAR-100 dataset:
```python
seed0 => epoch 42 best 0.57856
Genotype(normal=[[('skip_connect', 0), ('sep_conv_5x5', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('skip_connect', 1)], [('skip_connect', 2), ('max_pool_3x3', 0)], [('skip_connect', 2), ('avg_pool_3x3', 0)], [('skip_connect', 3), ('skip_connect', 2)]], reduce_concat=range(2, 6))
81.810 # https://wandb.ai/martin97/baselines-full-train/runs/23ticoc3


seed1 => epoch 44 best 0.58688
Genotype(normal=[[('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], [('avg_pool_3x3', 0), ('skip_connect', 2)], [('avg_pool_3x3', 0), ('skip_connect', 2)], [('avg_pool_3x3', 0), ('skip_connect', 2)]], reduce_concat=range(2, 6))
80.910 # https://wandb.ai/martin97/baselines-full-train/runs/15jzfxas

seed42 => epoch 49 best 0.59120
Genotype(normal=[[('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 1)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('max_pool_3x3', 1)], [('skip_connect', 2), ('avg_pool_3x3', 0)], [('skip_connect', 2), ('avg_pool_3x3', 0)], [('skip_connect', 2), ('avg_pool_3x3', 0)]], reduce_concat=range(2, 6))
79.830 # https://wandb.ai/martin97/baselines-full-train/runs/3b7q6957
```

# Baseline models with DARTS search space and CIFAR-10 dataset:
```python
seed0 => epoch 47 best 0.86384
Genotype(normal=[[('sep_conv_3x3', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('skip_connect', 1)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('skip_connect', 2)], [('max_pool_3x3', 0), ('skip_connect', 2)], [('skip_connect', 2), ('skip_connect', 3)]], reduce_concat=range(2, 6))
97.130 # https://wandb.ai/martin97/baselines-full-train/runs/txri14qm

seed1 => epoch 49 best 0.86456
Genotype(normal=[[('sep_conv_3x3', 1), ('sep_conv_5x5', 0)], [('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('skip_connect', 2)], [('skip_connect', 2), ('skip_connect', 3)], [('skip_connect', 2), ('max_pool_3x3', 0)]], reduce_concat=range(2, 6))
97.190 # https://wandb.ai/martin97/baselines-full-train/runs/3n5f56zv

seed2 => epoch 49 best 0.86292
Genotype(normal=[[('sep_conv_3x3', 0), ('sep_conv_3x3', 1)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1)], [('skip_connect', 0), ('skip_connect', 2)], [('skip_connect', 0), ('sep_conv_3x3', 1)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('skip_connect', 2)], [('skip_connect', 2), ('skip_connect', 3)], [('skip_connect', 2), ('max_pool_3x3', 0)]], reduce_concat=range(2, 6))
97.400 # https://wandb.ai/martin97/baselines-full-train/runs/1xzpexu5
```


# Baseline models with NAS-Bench-201 search space and CIFAR-10 dataset
```python
seed0 => epoch 49 best 0.85332
Genotype(normal=[[('nor_conv_3x3', 1), ('skip_connect', 0)], [('skip_connect', 0), ('nor_conv_3x3', 1)], [('skip_connect', 0), ('nor_conv_3x3', 3)], [('skip_connect', 0), ('nor_conv_3x3', 1)]], normal_concat=range(2, 6), reduce=[[('skip_connect', 1), ('nor_conv_3x3', 0)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 1)], [('nor_conv_3x3', 3), ('nor_conv_3x3', 1)], [('nor_conv_3x3', 4), ('nor_conv_3x3', 2)]], reduce_concat=range(2, 6))
97.320 # https://wandb.ai/martin97/baselines-full-train/runs/233orp6i

seed1 => epoch 44 best 0.85332
Genotype(normal=[[('nor_conv_3x3', 1), ('nor_conv_3x3', 0)], [('skip_connect', 0), ('nor_conv_3x3', 2)], [('skip_connect', 0), ('nor_conv_3x3', 1)], [('skip_connect', 0), ('skip_connect', 1)]], normal_concat=range(2, 6), reduce=[[('nor_conv_3x3', 1), ('nor_conv_3x3', 0)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 1)], [('nor_conv_3x3', 3), ('nor_conv_3x3', 2)], [('nor_conv_3x3', 4), ('nor_conv_3x3', 1)]], reduce_concat=range(2, 6))
97.420 # https://wandb.ai/martin97/baselines-full-train/runs/20k5eujh

seed2 => epoch 45 best 0.86028
Genotype(normal=[[('skip_connect', 0), ('nor_conv_3x3', 1)], [('skip_connect', 0), ('nor_conv_3x3', 2)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('nor_conv_3x3', 4)]], normal_concat=range(2, 6), reduce=[[('nor_conv_3x3', 0), ('skip_connect', 1)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 0)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 3)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 3)]], reduce_concat=range(2, 6))
97.290 # https://wandb.ai/martin97/baselines-full-train/runs/22rcwwug
```

# Baseline models with NAS-Bench-201 search space and CIFAR-100 dataset
```python
seed0 => epoch 49 best 0.58164
Genotype(normal=[[('skip_connect', 0), ('nor_conv_3x3', 1)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 1)]], normal_concat=range(2, 6), reduce=[[('nor_conv_3x3', 1), ('nor_conv_3x3', 0)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 1)], [('nor_conv_3x3', 3), ('nor_conv_3x3', 2)], [('nor_conv_3x3', 4), ('nor_conv_3x3', 3)]], reduce_concat=range(2, 6))
80.560 # https://wandb.ai/martin97/baselines-full-train/runs/1lekwsf1

seed1 => epoch 47 best 0.58504
Genotype(normal=[[('nor_conv_3x3', 1), ('skip_connect', 0)], [('skip_connect', 0), ('nor_conv_3x3', 2)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 1)]], normal_concat=range(2, 6), reduce=[[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 0)], [('nor_conv_3x3', 3), ('nor_conv_3x3', 2)], [('nor_conv_3x3', 4), ('nor_conv_3x3', 2)]], reduce_concat=range(2, 6))
82.090 # https://wandb.ai/martin97/baselines-full-train/runs/1h2if697

seed2 => epoch 45 best 0.57748
Genotype(normal=[[('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('nor_conv_3x3', 2)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 1)]], normal_concat=range(2, 6), reduce=[[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 0)], [('nor_conv_3x3', 3), ('nor_conv_3x3', 2)], [('nor_conv_3x3', 4), ('nor_conv_3x3', 3)]], reduce_concat=range(2, 6))
80.830 # https://wandb.ai/martin97/baselines-full-train/runs/2rswqefa

seed3 => epoch 45 best 0.58512
Genotype(normal=[[('nor_conv_3x3', 1), ('skip_connect', 0)], [('skip_connect', 0), ('nor_conv_3x3', 2)], [('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 1)]], normal_concat=range(2, 6), reduce=[[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 0)], [('nor_conv_3x3', 3), ('nor_conv_3x3', 0)], [('nor_conv_3x3', 3), ('nor_conv_3x3', 4)]], reduce_concat=range(2, 6))
82.130 # https://wandb.ai/martin97/baselines-full-train/runs/3dwb3r14
```


# Single-level optimization models with DARTS search space and CIFAR-100 dataset
```python
seed0 => epoch 46 best 0.59360
Genotype(normal=[[('max_pool_3x3', 1), ('max_pool_3x3', 0)], [('max_pool_3x3', 2), ('sep_conv_5x5', 0)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)], [('skip_connect', 4), ('max_pool_3x3', 3)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 2), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 3)], [('sep_conv_5x5', 4), ('max_pool_3x3', 3)]], reduce_concat=range(2, 6))
79.680 # https://wandb.ai/martin97/baselines-full-train/runs/20l184z2


seed1 => epoch 46 best 0.60212
Genotype(normal=[[('max_pool_3x3', 1), ('max_pool_3x3', 0)], [('max_pool_3x3', 2), ('sep_conv_5x5', 0)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)], [('skip_connect', 4), ('max_pool_3x3', 3)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 1), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 2), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 3), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 4), ('sep_conv_5x5', 3)]], reduce_concat=range(2, 6))
80.090 # https://wandb.ai/martin97/baselines-full-train/runs/3g49t5k1


seed2 => epoch 48 best 0.60832
Genotype(normal=[[('max_pool_3x3', 1), ('sep_conv_5x5', 0)], [('max_pool_3x3', 2), ('sep_conv_5x5', 0)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)], [('skip_connect', 4), ('max_pool_3x3', 3)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 1), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 3), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 3), ('sep_conv_5x5', 2)]], reduce_concat=range(2, 6))
79.620 # https://wandb.ai/martin97/baselines-full-train/runs/1hasz6xj
```

# Single-level optimization models with DARTS search space and CIFAR-10 dataset
```python
seed0 => epoch 46 best 0.88356
Genotype(normal=[[('max_pool_3x3', 1), ('sep_conv_5x5', 0)], [('max_pool_3x3', 2), ('max_pool_3x3', 1)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 2), ('sep_conv_5x5', 0)], [('max_pool_3x3', 3), ('sep_conv_5x5', 2)], [('max_pool_3x3', 4), ('max_pool_3x3', 3)]], reduce_concat=range(2, 6))
95.980 # https://wandb.ai/martin97/baselines-full-train/runs/230khx3d


seed1 => epoch 46 best 0.88720
Genotype(normal=[[('max_pool_3x3', 1), ('sep_conv_5x5', 0)], [('max_pool_3x3', 2), ('max_pool_3x3', 1)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 1), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 2), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 3), ('sep_conv_5x5', 2)], [('max_pool_3x3', 4), ('max_pool_3x3', 3)]], reduce_concat=range(2, 6))
95.940 # https://wandb.ai/martin97/baselines-full-train/runs/qolojh55


seed2 => epoch 48 best 0.88260
Genotype(normal=[[('max_pool_3x3', 1), ('sep_conv_5x5', 0)], [('max_pool_3x3', 2), ('max_pool_3x3', 1)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 1), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 1), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 2), ('sep_conv_3x3', 3)], [('sep_conv_5x5', 2), ('sep_conv_5x5', 4)]], reduce_concat=range(2, 6))
96.050 # https://wandb.ai/martin97/baselines-full-train/runs/vaoshgb6
```


# Entmax2 + Pruning with DARTS search space and CIFAR-100 dataset
```python
seed0 => epoch 45 best 0.62296
top2: Genotype(normal=[[('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 2), ('skip_connect', 0)], [('skip_connect', 2), ('skip_connect', 0)], [('skip_connect', 0), ('skip_connect', 2)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('avg_pool_3x3', 1)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1)], [('avg_pool_3x3', 0), ('skip_connect', 2)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1)]], reduce_concat=range(2, 6))
best: Genotype(normal=[[], [], [], []], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('avg_pool_3x3', 1)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1), ('skip_connect', 2)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1)]], reduce_concat=range(2, 6))
64.980 # https://wandb.ai/martin97/baselines-full-train/runs/3le5locw


seed1 => epoch 44 best 0.59620
top2: Genotype(normal=[[('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('skip_connect', 2)], [('skip_connect', 2), ('skip_connect', 0)], [('skip_connect', 0), ('max_pool_3x3', 1)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('max_pool_3x3', 1)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1)], [('avg_pool_3x3', 1), ('avg_pool_3x3', 0)]], reduce_concat=range(2, 6))
best: Genotype(normal=[[], [], [], []], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('max_pool_3x3', 1)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1), ('max_pool_3x3', 2)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1)]], reduce_concat=range(2, 6))
74.250 # https://wandb.ai/martin97/baselines-full-train/runs/p0vb8jkv


seed2 => epoch 46 best 0.61900
top2: Genotype(normal=[[('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('skip_connect', 2)], [('skip_connect', 0), ('skip_connect', 2)], [('skip_connect', 0), ('skip_connect', 2)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], [('avg_pool_3x3', 0), ('skip_connect', 2)], [('avg_pool_3x3', 0), ('skip_connect', 3)], [('avg_pool_3x3', 0), ('skip_connect', 2)]], reduce_concat=range(2, 6))
best: Genotype(normal=[[], [], [], []], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0)], [('avg_pool_3x3', 0)], [('avg_pool_3x3', 0)], [('avg_pool_3x3', 0), ('skip_connect', 2)]], reduce_concat=range(2, 6))
79.790 # https://wandb.ai/martin97/baselines-full-train/runs/1cyiqrm0
```

# Entmax3 + Pruning with DARTS search space and CIFAR-100 dataset
`Note: These are actually fake results because none of the top connections have significant weight compared to the "none" weight!`
```python
seed0 => epoch 47 best 0.62772
top2: Genotype(normal=[[('skip_connect', 0), ('max_pool_3x3', 1)], [('sep_conv_3x3', 1), ('sep_conv_3x3', 0)], [('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('sep_conv_5x5', 1)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('skip_connect', 1)], [('skip_connect', 2), ('avg_pool_3x3', 0)], [('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('skip_connect', 2), ('max_pool_3x3', 1)]], reduce_concat=range(2, 6))
best: Genotype(normal=[[('skip_connect', 0)], [], [('skip_connect', 0)], []], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('skip_connect', 1)], [('avg_pool_3x3', 0), ('skip_connect', 2)], [('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('skip_connect', 2)]], reduce_concat=range(2, 6))
83.070 # https://wandb.ai/martin97/baselines-full-train/runs/37ipci5i

seed1 => epoch 45 best 0.62848
top2: Genotype(normal=[[('skip_connect', 1), ('skip_connect', 0)], [('skip_connect', 0), ('max_pool_3x3', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('sep_conv_5x5', 1)], [('skip_connect', 2), ('avg_pool_3x3', 0)], [('avg_pool_3x3', 0), ('skip_connect', 2)], [('skip_connect', 2), ('avg_pool_3x3', 0)]], reduce_concat=range(2, 6))
best: Genotype(normal=[[('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0)], [], []], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0)], [('avg_pool_3x3', 0), ('skip_connect', 2)], [('avg_pool_3x3', 0), ('skip_connect', 2), ('skip_connect', 3)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 1), ('skip_connect', 2), ('skip_connect', 3)]], reduce_concat=range(2, 6))
81.760 # https://wandb.ai/martin97/baselines-full-train/runs/2pyl9dof

seed2 => epoch 46 best 0.61960
top2: Genotype(normal=[[('skip_connect', 0), ('sep_conv_3x3', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)], [('max_pool_3x3', 0), ('dil_conv_3x3', 1)], [('skip_connect', 0), ('sep_conv_3x3', 1)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('avg_pool_3x3', 0), ('dil_conv_3x3', 1)], [('avg_pool_3x3', 0), ('skip_connect', 2)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 4)]], reduce_concat=range(2, 6))
best: Genotype(normal=[[('skip_connect', 0)], [('skip_connect', 0)], [], []], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('avg_pool_3x3', 0), ('dil_conv_3x3', 1), ('skip_connect', 2)], [('avg_pool_3x3', 0), ('skip_connect', 2), ('max_pool_3x3', 3)], [('avg_pool_3x3', 0), ('avg_pool_3x3', 4)]], reduce_concat=range(2, 6))
82.870 # https://wandb.ai/martin97/baselines-full-train/runs/2krexf33
```

# Entmax2 + Pruning + Single-level optimization with DARTS search space and CIFAR-100 dataset
top2 does not apply here as we prune the connections => use all the remaining connections
```python
seed0 => epoch 190 best 0.61384
best: Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0)], [('sep_conv_3x3', 2)], [('max_pool_3x3', 3)], [('max_pool_3x3', 2), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
all: TODO

seed1 => epoch 198 best 0.61408
best: Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2)], [('sep_conv_5x5', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('sep_conv_5x5', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0)], [('dil_conv_5x5', 2)], [('max_pool_3x3', 3)], [('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
all: TODO

seed2 => epoch 197 best 0.60596
best:  Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0)], [('max_pool_3x3', 2)], [('max_pool_3x3', 3)], [('sep_conv_5x5', 0), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
all: TODO
```


# Entmax3 + Pruning + Single-level optimization with DARTS search space and CIFAR-100 dataset
top2 does not apply here as we prune the connections => use all the remaining connections

```python
seed0 => epoch 197 best 0.60224
best: Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('max_pool_3x3', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('skip_connect', 1)], [('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('dil_conv_5x5', 2)], [('skip_connect', 0), ('sep_conv_5x5', 1), ('dil_conv_5x5', 2), ('max_pool_3x3', 3)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
all: Genotype(normal=[[('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('sep_conv_3x3', 0), ('max_pool_3x3', 1), ('sep_conv_5x5', 1), ('sep_conv_3x3', 1), ('max_pool_3x3', 2)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('max_pool_3x3', 1), ('sep_conv_5x5', 1), ('sep_conv_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('skip_connect', 1)], [('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('dil_conv_5x5', 2)], [('skip_connect', 0), ('sep_conv_5x5', 1), ('dil_conv_5x5', 2), ('max_pool_3x3', 3)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))

seed1 => epoch 193 best 0.60660
best: Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('skip_connect', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 2)], [('sep_conv_3x3', 0), ('max_pool_3x3', 2), ('max_pool_3x3', 3)], [('sep_conv_5x5', 0), ('sep_conv_3x3', 2), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
all: Genotype(normal=[[('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('max_pool_3x3', 1), ('sep_conv_5x5', 1), ('sep_conv_3x3', 1), ('max_pool_3x3', 2)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('sep_conv_3x3', 0), ('max_pool_3x3', 1), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('skip_connect', 1)], [('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('dil_conv_5x5', 2)], [('skip_connect', 0), ('sep_conv_5x5', 1), ('dil_conv_5x5', 2), ('max_pool_3x3', 3)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))

seed2 => epoch 196 best 0.61696
best: Genotype(normal=[[('max_pool_3x3', 0)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0), ('sep_conv_3x3', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('dil_conv_5x5', 2)], [('sep_conv_5x5', 0), ('skip_connect', 1)], [('sep_conv_5x5', 0), ('skip_connect', 1), ('sep_conv_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
all: Genotype(normal=[[('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('sep_conv_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('sep_conv_3x3', 0), ('max_pool_3x3', 1), ('sep_conv_5x5', 1), ('max_pool_3x3', 2)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('max_pool_3x3', 1), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('max_pool_3x3', 0), ('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_3x3', 1), ('max_pool_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('skip_connect', 1)], [('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('dil_conv_5x5', 2)], [('skip_connect', 0), ('sep_conv_5x5', 1), ('dil_conv_5x5', 2), ('max_pool_3x3', 3)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
```




# Entmax + Pruning with DARTS search space and CIFAR-10 dataset
# Entmax + Pruning + Single-level optimization with DARTS search space and CIFAR-10 dataset
Are we sure we need the experiments with CIFAR-10? Maybe do only a single run?