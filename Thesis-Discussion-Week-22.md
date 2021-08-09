```shell
# Single-level optimization with different seeds (softmax/sigmoid)
81.070 `# [0] intel14v1 tmux -t 0`  && CUDA_VISIBLE_DEVICES=0 python augment.py --name single_level_softmax --dataset cifar100 --genotype "Genotype(normal=[[('max_pool_3x3', 0), ('sep_conv_5x5', 1)], [('max_pool_3x3', 2), ('sep_conv_5x5', 0)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)], [('skip_connect', 4), ('max_pool_3x3', 3)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 1), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 2), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 2), ('sep_conv_5x5', 3)], [('max_pool_3x3', 4), ('sep_conv_5x5', 1)]], reduce_concat=range(2, 6))" --batch_size 64 --workers 4
`# [1] intel14v1 tmux -t 1`  && CUDA_VISIBLE_DEVICES=1 python augment.py --name single_level_sigmoid --dataset cifar100 --genotype "Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 2), ('max_pool_3x3', 0)], [('skip_connect', 3), ('skip_connect', 2)], [('skip_connect', 4), ('skip_connect', 3)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 4), ('sep_conv_5x5', 0)]], reduce_concat=range(2, 6))" --batch_size 64 --workers 4
80.310 `# [2] intel14v2 tmux -t 0`  && CUDA_VISIBLE_DEVICES=0 python augment.py --name single_level_softmax2 --dataset cifar100 --genotype "Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 2), ('sep_conv_5x5', 0)], [('max_pool_3x3', 3), ('max_pool_3x3', 2)], [('skip_connect', 4), ('max_pool_3x3', 3)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 1), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 2), ('sep_conv_5x5', 1)], [('max_pool_3x3', 3), ('sep_conv_5x5', 2)], [('max_pool_3x3', 4), ('sep_conv_5x5', 2)]], reduce_concat=range(2, 6))" --batch_size 64 --workers 4
78.660 `# [3] intel14v2 tmux -t 1`  && CUDA_VISIBLE_DEVICES=1 python augment.py --name single_level_sigmoid2 --dataset cifar100 --genotype "Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 2), ('max_pool_3x3', 0)], [('skip_connect', 3), ('max_pool_3x3', 2)], [('skip_connect', 4), ('skip_connect', 3)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 3), ('sep_conv_5x5', 0)]], reduce_concat=range(2, 6))" --batch_size 64 --workers 4



# Softmax-Pruning
82.660 `# [4] c9 tmux -t 0`  && CUDA_VISIBLE_DEVICES=0 python augment.py --name single_level_prune_softmax --dataset cifar100 --genotype "Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 2), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 2), ('sep_conv_3x3', 0)], [('sep_conv_5x5', 3), ('sep_conv_5x5', 1)], [('max_pool_3x3', 4), ('sep_conv_5x5', 0)]], reduce_concat=range(2, 6))" --batch_size 64 --workers 4
81.670 `# [5] c9 tmux -t 1`  && CUDA_VISIBLE_DEVICES=1 python augment.py --name single_level_prune_sigmoid --dataset cifar100 --genotype "Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('avg_pool_3x3', 2), ('sep_conv_5x5', 0)], [('skip_connect', 3), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 1), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 1), ('sep_conv_5x5', 0)], [('max_pool_3x3', 2), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 1), ('max_pool_3x3', 3)], [('max_pool_3x3', 3), ('sep_conv_5x5', 0)]], reduce_concat=range(2, 6))" --batch_size 64 --workers 4

```

| Experiment  | Search      | Full train  |
| ----------- | ----------- | ----------- |
| [0]         | https://wandb.ai/martin97/pruning/runs/2cz2c2i9        | https://wandb.ai/martin97/augment-epe-darts/runs/20uz6jwq        |
| [1]         | https://wandb.ai/martin97/pruning/runs/1wbummcp        | https://wandb.ai/martin97/augment-epe-darts/runs/1qcg56dn        |
| [2]         | https://wandb.ai/martin97/pruning/runs/24jmvk5m        | https://wandb.ai/martin97/augment-epe-darts/runs/3roxdsx0        |
| [3]         | https://wandb.ai/martin97/pruning/runs/6l8xbj48        | https://wandb.ai/martin97/augment-epe-darts/runs/2l7uevkc        |
| [4]         | https://wandb.ai/martin97/pruning/runs/2d4grsnw        | https://wandb.ai/martin97/augment-epe-darts/runs/15obdqx0        |
| [5]         | https://wandb.ai/martin97/pruning/runs/1pb74y23        | https://wandb.ai/martin97/augment-epe-darts/runs/372pmj2v        |



## TODO
- [x] Try pruning with Entmax - prune everything with weight 0
- [x] Add parameter (pruning strategy) - prune worst, prune 0s
- [x] Set budget by time in BOHB
- [ ] Get a baseline for BOHB - check how they encode the search space in the NAS-Bench-201 paper
- [ ] Initialize BOHB with DARTS

