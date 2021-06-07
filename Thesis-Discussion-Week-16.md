# Try systematically doing the stage of architecture design

### DARTS + EPE-Architect
```shell
`# [2] intel14v1 tmux -t 0`  && CUDA_VISIBLE_DEVICES=0 python epe_architect.py --darts_model_path experiments/2021-05-11T08\:27\:34_baseline-darts-search-cifar100-seed2/models/model-epoch\=19-valid_top1\=0.59.ckpt --hparams_file experiments/2021-05-11T08\:27\:34_baseline-darts-search-cifar100-seed2/logs/history/version_0/hparams.yaml --dataset CIFAR100 --batch_size 8 --nb_batches 50 --seed 2
`# [3] intel14v1 tmux -t 1`  && CUDA_VISIBLE_DEVICES=1 python epe_architect.py --darts_model_path experiments/2021-05-11T08\:28\:36_baseline-darts-search-cifar100-seed3/models/model-epoch\=18-valid_top1\=0.59.ckpt --hparams_file experiments/2021-05-11T08\:28\:36_baseline-darts-search-cifar100-seed3/logs/history/version_0/hparams.yaml --dataset CIFAR100 --batch_size 8 --nb_batches 50 --seed 3
```


### Found Architectures
```python
[2] Genotype(normal=[[('sep_conv_3x3', 1), ('max_pool_3x3', 0)], [('max_pool_3x3', 2), ('skip_connect', 0)], [('dil_conv_5x5', 3), ('avg_pool_3x3', 2)], [('skip_connect', 3), ('sep_conv_3x3', 0)]], normal_concat=range(2, 6), reduce=[[('sep_conv_3x3', 1), ('max_pool_3x3', 0)], [('max_pool_3x3', 2), ('sep_conv_3x3', 0)], [('sep_conv_5x5', 1), ('dil_conv_3x3', 0)], [('sep_conv_5x5', 3), ('dil_conv_3x3', 1)]], reduce_concat=range(2, 6))
[3] Genotype(normal=[[('dil_conv_3x3', 0), ('sep_conv_3x3', 1)], [('max_pool_3x3', 2), ('sep_conv_3x3', 0)], [('avg_pool_3x3', 3), ('max_pool_3x3', 2)], [('max_pool_3x3', 2), ('sep_conv_3x3', 0)]], normal_concat=range(2, 6), reduce=[[('dil_conv_3x3', 1), ('skip_connect', 0)], [('dil_conv_5x5', 2), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 1), ('dil_conv_3x3', 0)], [('skip_connect', 2), ('dil_conv_5x5', 0)]], reduce_concat=range(2, 6))
```

### Full training (100 epochs)
```shell
`# [2] intel14v1 tmux -t 0`  && CUDA_VISIBLE_DEVICES=0 python augment.py --name epe-darts-cifar100-seed2 --dataset cifar100 --genotype "Genotype(normal=[[('sep_conv_3x3', 1), ('max_pool_3x3', 0)], [('max_pool_3x3', 2), ('skip_connect', 0)], [('dil_conv_5x5', 3), ('avg_pool_3x3', 2)], [('skip_connect', 3), ('sep_conv_3x3', 0)]], normal_concat=range(2, 6), reduce=[[('sep_conv_3x3', 1), ('max_pool_3x3', 0)], [('max_pool_3x3', 2), ('sep_conv_3x3', 0)], [('sep_conv_5x5', 1), ('dil_conv_3x3', 0)], [('sep_conv_5x5', 3), ('dil_conv_3x3', 1)]], reduce_concat=range(2, 6))" --batch_size 64 --lr 0.15 --epochs 100 --workers 4 --seed 2 --project "augment-systematically-epe-darts-small"
`# [3] intel14v1 tmux -t 1`  && CUDA_VISIBLE_DEVICES=1 python augment.py --name epe-darts-cifar100-seed3 --dataset cifar100 --genotype "Genotype(normal=[[('dil_conv_3x3', 0), ('sep_conv_3x3', 1)], [('max_pool_3x3', 2), ('sep_conv_3x3', 0)], [('avg_pool_3x3', 3), ('max_pool_3x3', 2)], [('max_pool_3x3', 2), ('sep_conv_3x3', 0)]], normal_concat=range(2, 6), reduce=[[('dil_conv_3x3', 1), ('skip_connect', 0)], [('dil_conv_5x5', 2), ('sep_conv_5x5', 0)], [('sep_conv_5x5', 1), ('dil_conv_3x3', 0)], [('skip_connect', 2), ('dil_conv_5x5', 0)]], reduce_concat=range(2, 6))" --batch_size 64 --lr 0.15 --epochs 100 --workers 4 --seed 3 --project "augment-systematically-epe-darts-small"
```