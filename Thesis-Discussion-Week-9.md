##### Github repo: https://github.com/MartinXPN/EPE-DARTS

##### Experiment tracking: https://wandb.ai/martin97/epe-darts





##### Visualization of results:

* Alpha Ranking: https://nbviewer.jupyter.org/github/MartinXPN/EPE-DARTS/blob/main/analysis/alpha_ranking.ipynb

* EPE-NAS Scores: https://nbviewer.jupyter.org/github/MartinXPN/EPE-DARTS/blob/main/analysis/review_epe_scores.ipynb



#### Results:

**[EntMax] EPE-NAS initialization -> DARTS train -> [alpha-best selection] -> CIFAR-100 train**

```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name cifar100 --dataset cifar100 --genotype "Genotype(
  normal=[[('skip_connect', 1)],
          [('dil_conv_5x5', 0), ('skip_connect', 1), ('sep_conv_5x5', 2)],
          [('max_pool_3x3', 2), ('sep_conv_3x3', 3)],
          [('max_pool_3x3', 0), ('avg_pool_3x3', 1), ('sep_conv_3x3', 2), ('sep_conv_3x3', 3)]], 
  normal_concat=range(2, 6), 
  reduce=[[('skip_connect', 0), ('sep_conv_3x3', 1)],
          [('avg_pool_3x3', 1), ('dil_conv_3x3', 2)],
          [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('dil_conv_3x3', 2)],
          [('dil_conv_3x3', 1), ('dil_conv_5x5', 2), ('sep_conv_3x3', 3)]], 
  reduce_concat=range(2, 6))" --batch_size 64
---> Final best Prec@1 = 83.5000%    ===>    Error rate 16.5
```

**[EntMax] EPE-NAS initialization -> DARTS train -> [alpha topk=2 selection] -> CIFAR-100 train**

```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name cifar100 --dataset cifar100 --genotype "Genotype(
  normal=[[('skip_connect', 1), ('dil_conv_5x5', 0)],
          [('skip_connect', 1), ('sep_conv_5x5', 2)],
          [('sep_conv_3x3', 3), ('max_pool_3x3', 2)],
          [('sep_conv_3x3', 2), ('avg_pool_3x3', 1)]], 
  normal_concat=range(2, 6), 
  reduce=[[('skip_connect', 0), ('sep_conv_3x3', 1)],
          [('avg_pool_3x3', 1), ('dil_conv_3x3', 2)],
          [('max_pool_3x3', 1), ('dil_conv_3x3', 2)],
          [('dil_conv_3x3', 1), ('sep_conv_3x3', 3)]], 
  reduce_concat=range(2, 6))" --batch_size 64
---> Final best Prec@1 = 82.4200%    ===>    Error rate 17.58
```

**[Softmax] EPE-NAS initialization -> DARTS train -> [alpha topk=2 selection] -> CIFAR-100 train**

```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name cifar100 --dataset cifar100 --genotype "Genotype(
  normal=[[('sep_conv_3x3', 0), ('sep_conv_3x3', 1)],
          [('skip_connect', 0), ('skip_connect', 1)],
          [('dil_conv_3x3', 0), ('dil_conv_5x5', 3)],
          [('max_pool_3x3', 0), ('sep_conv_3x3', 2)]], 
  normal_concat=range(2, 6), 
  reduce=[[('skip_connect', 0), ('skip_connect', 1)],
          [('avg_pool_3x3', 1), ('skip_connect', 2)],
          [('max_pool_3x3', 0), ('skip_connect', 2)],
          [('dil_conv_5x5', 2), ('max_pool_3x3', 0)]], 
  reduce_concat=range(2, 6))" --batch_size 64
---> Final best Prec@1 = 83.7000%    ===>    Error rate 16.3
```



**Error rate on DARTS search space on CIFAR-100**

- *DARTS+*: (with RankingEarlyStopping): 14.87 (but they train for 2000 epochs instead of 200) - their reported DARTS reaches a 17.76 error rate but when doing 2000 epochs, it reaches a 16.97 error rate
- *DARTS-*: 17.16 - their reported DARTS reaches a 20.58+-0.44 error rate.
Both results seem suspicious as their DARTS baseline numbers are different.



##### My Opinion

DARTS gives good results with Softmax on the DARTS search space. Yet, the visualizations demonstrate that EntMax is actually way more robust in terms of the final architecture choice. 

We need to check both softmax and Entmax versions on NAS-Bench 201 search space (There are 5 different search spaces provided in DARTS- code/paper).



The problem with DARTS is that it still propagates signals from all the operations given that Softmax is applied on alphas. That leads to suppressing them with either none (zero-connect) operation or skip-connections. As we're only interested in top-1 connection for each node pair, we need to force the connections to be sparse - so that during training only one (maybe two) connections propagate signal - this way we will avoid having the DARTS collapse issue. From the alpha visualizations, we can see that if we don't pick topk=2 connections for the Softmax version - it only has skip connects and none (zero-connects). I think that demonstrates the issue that DARTS with Softmax actually collapses to having the highest connection types being either none of the skip-connections. 

Both DARTS+ and DARTS- are hotfixes for the DARTS collapse problem - they don't address the main problem.

I think all the DARTS approaches "cheat" in a way that they ignore the none connection when computing the top-1 connection type per each node pair. Because most of the connections converge to being none when trained with Softmax.





##### Next steps

* Most of the code is implemented in PyTorch lightning - so it should be even feasible to run a distributed training on several GPUs. We need to double-check if all the details work properly as in the initial implementation
* Define a set of experiments that needs to be run to demonstrate the effectiveness of each component (ablation study)
* Include Nas-Bench-201 search space (and all the search spaces listed in DARTS- paper) in the experiments
