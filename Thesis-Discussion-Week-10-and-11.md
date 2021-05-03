The experiments below suggest that the approach for selecting a good architecture proposed in [RETHINKING ARCHITECTURE SELECTION IN DIFFERENTIABLE NAS](https://openreview.net/pdf?id=PKubaeJkw3) might be very helpful.

# Experiments

* Search training: https://wandb.ai/martin97/search-epe-darts
* Full training: https://wandb.ai/martin97/augment-epe-darts


```
   2          *          2          *        2            *         2         *              2             *     3
[SearchSpace] x [Softmax vs EntMax] x [use EPE-NAS or no] x [use DARTS or no] x [choose top-2 or all best] x [dataset]

# Experiments (CIFAR-100)
0.0 [DARTS search space]         -> [Softmax] ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2) 0.82830
0.1 [NasBench-201 search space]  -> [Softmax] ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2)  <------- IN PROGRESS (474 epoch: 0.81640)

1.  [DARTS search space]         -> [Softmax] -> [EPE-NAS initialization] -> no DARTS -> [Full-train on CIFAR-100] => (top-2) 0.81730
2.  [DARTS search space]         -> [EntMax]  -> [EPE-NAS initialization] -> no DARTS -> [Full-train on CIFAR-100] => (top-2) 0.81730
3.  [NasBench-201 search space]  -> [Softmax] -> [EPE-NAS initialization] -> no DARTS -> [Full-train on CIFAR-100] => (top-2) 0.83500
4.  [NasBench-201 search space]  -> [EntMax]  -> [EPE-NAS initialization] -> no DARTS -> [Full-train on CIFAR-100] => (top-2) 0.82200

5.  [DARTS search space]         -> [EntMax]  ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2) 0.82840
5.0 [DARTS search space]         -> [EntMax]  ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (best)  0.83230
5.1 [DARTS search space]         -> [Softamx] ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2)  <------- SAME AS 0.0
6.  [NasBench-201 search space]  -> [EntMax]  ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2) 0.82140
6.0 [NasBench-201 search space]  -> [EntMax]  ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (best)  0.82370
6.1 [NasBench-201 search space]  -> [Softmax] ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2)  <------- SAME AS 0.1

7.  [DARTS search space]         -> [EntMax]  -> [EPE-NAS initialization] -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2) 0.82500
7.0 [DARTS search space]         -> [EntMax]  -> [EPE-NAS initialization] -> [DARTS]  -> [Full-train on CIFAR-100] => (best)  0.83540
7.1 [DARTS search space]         -> [Softmax] -> [EPE-NAS initialization] -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2) 0.83700
8.  [NasBench-201 search space]  -> [EntMax]  -> [EPE-NAS initialization] -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2) 0.81760
8.0 [NasBench-201 search space]  -> [EntMax]  -> [EPE-NAS initialization] -> [DARTS]  -> [Full-train on CIFAR-100] => (best)  0.76680
8.1 [NasBench-201 search space]  -> [Softmax] -> [EPE-NAS initialization] -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2) 0.83250


9.  [DARTS search space]         -> [EntMax]  ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (best)  0.81810 // set --alpha_lr 0.005
10.0[NasBench-201 search space]  -> [Softmax] ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (top-2)  => Almost all skip-connects // set --layers 17
10.1[NasBench-201 search space]  -> [EntMax]  ->     no initialization    -> [DARTS]  -> [Full-train on CIFAR-100] => (best)   => Almost all skip-connects // set --layers 17 --alpha_lr 0.005
```


## Experiments running right now

* 0.0 **DONE** `intel14v1 tmux -t 0`
```bash
CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4
```
```python
# Epoch 46 best 0.63500
# Genotype with top-2 connections:
Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('sep_conv_3x3', 0), ('skip_connect', 2)], 
			[('skip_connect', 1), ('skip_connect', 0)], 
			[('skip_connect', 0), ('sep_conv_5x5', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('avg_pool_3x3', 0), ('dil_conv_3x3', 2)], 
			[('max_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('skip_connect', 2), ('max_pool_3x3', 1)]], 
	reduce_concat=range(2, 6))

# Genotype with nonzero connections:
Genotype(
	normal=[[('max_pool_3x3', 0)], [], [], [('skip_connect', 0)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('avg_pool_3x3',0), ('dil_conv_5x5', 1), ('dil_conv_3x3', 2)], 
			[('max_pool_3x3', 0), ('sep_conv_3x3', 1), ('skip_connect', 2)], 
			[('avg_pool_3x3', 0), ('max_pool_3x3', 1), ('skip_connect', 2), ('dil_conv_5x5', 3)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name baseline-darts-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('sep_conv_3x3', 0), ('skip_connect', 2)], 
			[('skip_connect', 1), ('skip_connect', 0)], 
			[('skip_connect', 0), ('sep_conv_5x5', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('avg_pool_3x3', 0), ('dil_conv_3x3', 2)], 
			[('max_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('skip_connect', 2), ('max_pool_3x3', 1)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.82830
```

##### 0.1 `c9 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-nas-bench-search-cifar100 --dataset cifar100 --search_space nas-bench-201 --sparsity 1 --batch_size 42 --workers 4
```
```python
# Epoch 48 best 0.62296
# Genotype with top-2 connections:
Genotype(
	normal=[[('skip_connect', 1), ('skip_connect', 0)], 
			[('skip_connect', 1), ('nor_conv_3x3', 0)], 
			[('nor_conv_1x1', 3), ('nor_conv_1x1', 2)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('nor_conv_3x3', 1), ('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_1x1', 3)], 
			[('nor_conv_1x1', 1), ('avg_pool_3x3', 0)]], 
	reduce_concat=range(2, 6))

# Genotype with nonzero connections:
Genotype(
	normal=[[('skip_connect', 1)], [], [], []], 
	normal_concat=range(2, 6), 
	reduce=[[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 2)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 1), ('nor_conv_1x1', 3)], 
			[('avg_pool_3x3', 0), ('nor_conv_1x1', 1), ('nor_conv_3x3', 2), ('nor_conv_1x1', 3), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name baseline-nas-bench-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('skip_connect', 1), ('skip_connect', 0)], 
			[('skip_connect', 1), ('nor_conv_3x3', 0)], 
			[('nor_conv_1x1', 3), ('nor_conv_1x1', 2)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('nor_conv_3x3', 1), ('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_1x1', 3)], 
			[('nor_conv_1x1', 1), ('avg_pool_3x3', 0)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4
```

##### 1 and 2. **DONE** `intel14v1 tmux -t 0` (apparently the best scores were obtained with the same alphas)
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name darts-softmax-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('avg_pool_3x3', 1), ('max_pool_3x3', 0)], 
			[('sep_conv_3x3', 0), ('dil_conv_5x5', 3)], 
			[('dil_conv_3x3', 2), ('dil_conv_3x3', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 0), ('sep_conv_5x5', 1)], 
			[('dil_conv_5x5', 0), ('dil_conv_3x3', 1)], 
			[('sep_conv_5x5', 0), ('avg_pool_3x3', 3)], 
			[('max_pool_3x3', 0), ('sep_conv_5x5', 1)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4


---> Final Best Prec@1 = 0.83540
```

##### 3. **DONE** `intel14v2 tmux -t 0`
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name nas-bench-softmax-cifar100 --dataset cifar100 --genotype "Genotype(
    normal=[[('skip_connect', 0), ('nor_conv_1x1', 1)], 
            [('nor_conv_1x1', 0), ('nor_conv_3x3', 1)], 
            [('nor_conv_3x3', 1), ('skip_connect', 0)], 
            [('nor_conv_3x3', 1), ('nor_conv_3x3', 2)]], 
    normal_concat=range(2, 6), 
    reduce=[[('nor_conv_3x3', 0), ('skip_connect', 1)], 
            [('nor_conv_3x3', 1), ('avg_pool_3x3', 2)], 
            [('nor_conv_3x3', 2), ('skip_connect', 0)], 
            [('nor_conv_1x1', 0), ('skip_connect', 2)]], 
    reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.83500
```

##### 4. **DONE** `intel14v2 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name nas-bench-entmax-cifar100 --dataset cifar100 --genotype "Genotype(
    normal=[[('skip_connect', 0), ('skip_connect', 1)], 
            [('skip_connect', 0), ('nor_conv_3x3', 2)], 
            [('nor_conv_1x1', 3), ('nor_conv_1x1', 0)], 
            [('skip_connect', 0), ('nor_conv_3x3', 2)]], 
    normal_concat=range(2, 6), 
    reduce=[[('nor_conv_1x1', 1), ('nor_conv_3x3', 0)], 
            [('skip_connect', 2), ('avg_pool_3x3', 1)], 
            [('nor_conv_3x3', 0), ('nor_conv_1x1', 2)], 
            [('nor_conv_3x3', 4), ('skip_connect', 3)]], 
    reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.82200
```

##### 5. **DONE** `martin@c9 tmux -t 0`
```bash
CUDA_VISIBLE_DEVICES=0 python search.py --name darts-search-cifar100 --dataset cifar100 --search_space darts --sparsity 4 --batch_size 42 --workers 4
```
```python
# Epoch 47 best 0.60596
# Genotype with top-2 connections:
Genotype(
	normal=[[('skip_connect', 1), ('skip_connect', 0)], 
			[('sep_conv_3x3', 0), ('sep_conv_5x5', 2)], 
			[('sep_conv_3x3', 1), ('dil_conv_3x3', 3)], 
			[('skip_connect', 3), ('avg_pool_3x3', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('dil_conv_5x5', 1), ('avg_pool_3x3', 0)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1)], 
			[('sep_conv_3x3', 1), ('sep_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))

# Genotype with nonzero connections:
Genotype(
	normal=[[('skip_connect', 0)], 
			[('sep_conv_3x3', 0), ('sep_conv_5x5', 2)], 
			[('sep_conv_3x3', 1), ('skip_connect', 2), ('dil_conv_3x3', 3)], 
			[('skip_connect', 0), ('avg_pool_3x3', 1), ('skip_connect', 3), ('dil_conv_5x5', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('avg_pool_3x3', 0), ('dil_conv_5x5', 1)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('avg_pool_3x3', 3)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('dil_conv_5x5', 2), ('dil_conv_5x5', 3), ('sep_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name darts-entmax-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('skip_connect', 1), ('skip_connect', 0)], 
			[('sep_conv_3x3', 0), ('sep_conv_5x5', 2)], 
			[('sep_conv_3x3', 1), ('dil_conv_3x3', 3)], 
			[('skip_connect', 3), ('avg_pool_3x3', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('dil_conv_5x5', 1), ('avg_pool_3x3', 0)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1)], 
			[('sep_conv_3x3', 1), ('sep_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.82840
```

##### 5.0 **DONE** `intel14v2 tmux -t 0`
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name darts-entmax-best-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('skip_connect', 0)], 
			[('sep_conv_3x3', 0), ('sep_conv_5x5', 2)], 
			[('sep_conv_3x3', 1), ('skip_connect', 2), ('dil_conv_3x3', 3)], 
			[('skip_connect', 0), ('avg_pool_3x3', 1), ('skip_connect', 3), ('dil_conv_5x5', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('avg_pool_3x3', 0), ('dil_conv_5x5', 1)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('avg_pool_3x3', 3)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('dil_conv_5x5', 2), ('dil_conv_5x5', 3), ('sep_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.83230
```

##### 6. **DONE** `martin@c9 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python search.py --name nas-bench-search-cifar100 --dataset cifar100 --search_space nas-bench-201 --sparsity 4 --batch_size 42 --workers 4
```
```python
# Genotype with top-2 connections:
Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('skip_connect', 1), ('nor_conv_3x3', 0)], 
			[('nor_conv_1x1', 3), ('skip_connect', 0)], 
			[('skip_connect', 2), ('nor_conv_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 1), ('skip_connect', 0)], 
			[('skip_connect', 2), ('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], 
			[('nor_conv_1x1', 0), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))

# Genotype with nonzero connections:
Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('nor_conv_3x3', 0), ('nor_conv_1x1', 2)], 
			[('skip_connect', 0), ('nor_conv_1x1', 3)], 
			[('avg_pool_3x3', 0), ('skip_connect', 2), ('avg_pool_3x3', 3), ('nor_conv_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 1)], 
			[('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], 
			[('nor_conv_1x1', 0), ('nor_conv_1x1', 1), ('nor_conv_3x3', 2), ('nor_conv_1x1', 3), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name nas-bench-entmax-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('skip_connect', 1), ('nor_conv_3x3', 0)], 
			[('nor_conv_1x1', 3), ('skip_connect', 0)], 
			[('skip_connect', 2), ('nor_conv_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 1), ('skip_connect', 0)], 
			[('skip_connect', 2), ('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], 
			[('nor_conv_1x1', 0), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.82140
```

##### 6.0 **DONE** `martin@c9 tmux -t 1`
```bash
# on c9 tmux -t 0
CUDA_VISIBLE_DEVICES=0 python augment.py --name nas-bench-entmax-best-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('nor_conv_3x3', 0), ('nor_conv_1x1', 2)], 
			[('skip_connect', 0), ('nor_conv_1x1', 3)], 
			[('avg_pool_3x3', 0), ('skip_connect', 2), ('avg_pool_3x3', 3), ('nor_conv_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 1)], 
			[('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], 
			[('nor_conv_1x1', 0), ('nor_conv_1x1', 1), ('nor_conv_3x3', 2), ('nor_conv_1x1', 3), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.82370
```

##### 7. **DONE** `intel14v1 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python search.py --name epe-darts-search-cifar100 --dataset cifar100 --search_space darts --sparsity 4 --batch_size 42 --workers 4 --alphas_path initial_alphas/best-sparsity4.pt
```
```python
# Epoch 45 best 0.60648d
# Genotype with top-2 connections:
Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('dil_conv_5x5', 2), ('skip_connect', 0)], 
			[('sep_conv_3x3', 0), ('dil_conv_5x5', 3)], 
			[('skip_connect', 2), ('avg_pool_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 1), ('sep_conv_3x3', 0)], 
			[('dil_conv_3x3', 0), ('dil_conv_3x3', 1)], 
			[('avg_pool_3x3', 1), ('avg_pool_3x3', 2)], 
			[('sep_conv_5x5', 3), ('max_pool_3x3', 0)]], 
	reduce_concat=range(2, 6))

# Genotype with nonzero connections:
Genotype(
	normal=[[('max_pool_3x3', 0)], 
			[('skip_connect', 0), ('avg_pool_3x3', 1)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('avg_pool_3x3', 2), ('dil_conv_5x5', 3)],
			[('skip_connect', 2), ('avg_pool_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 0), ('avg_pool_3x3', 1)], 
			[('dil_conv_3x3', 0), ('dil_conv_3x3', 1), ('sep_conv_5x5', 2)], 
			[('sep_conv_5x5', 0), ('avg_pool_3x3', 1), ('avg_pool_3x3', 3)], 
			[('max_pool_3x3', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 3), ('max_pool_3x3', 4)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name epe-darts-entmax-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('dil_conv_5x5', 2), ('skip_connect', 0)], 
			[('sep_conv_3x3', 0), ('dil_conv_5x5', 3)], 
			[('skip_connect', 2), ('avg_pool_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 1), ('sep_conv_3x3', 0)], 
			[('dil_conv_3x3', 0), ('dil_conv_3x3', 1)], 
			[('avg_pool_3x3', 1), ('avg_pool_3x3', 2)], 
			[('sep_conv_5x5', 3), ('max_pool_3x3', 0)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.82500
```

##### 7.0 **DONE** `c9 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name epe-darts-entmax-best-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('max_pool_3x3', 0)], 
			[('skip_connect', 0), ('avg_pool_3x3', 1)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('avg_pool_3x3', 2), ('dil_conv_5x5', 3)],
			[('skip_connect', 2), ('avg_pool_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 0), ('avg_pool_3x3', 1)], 
			[('dil_conv_3x3', 0), ('dil_conv_3x3', 1), ('sep_conv_5x5', 2)], 
			[('sep_conv_5x5', 0), ('avg_pool_3x3', 1), ('avg_pool_3x3', 3)], 
			[('max_pool_3x3', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 3), ('max_pool_3x3', 4)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.83540
```

##### 8. **DONE** `intel14v2 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python search.py --name epe-nas-bench-search-cifar100 --dataset cifar100 --search_space nas-bench-201 --sparsity 4 --batch_size 42 --workers 4 --alphas_path initial_alphas/best-sparsity4.pt
```
```python
# Epoch 48 best 0.60940
# Genotype with top-2 connections:
Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('nor_conv_3x3', 2), ('skip_connect', 0)], 
			[('nor_conv_1x1', 3), ('nor_conv_1x1', 0)], 
			[('skip_connect', 0), ('avg_pool_3x3', 3)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 1), ('nor_conv_3x3', 0)], 
			[('nor_conv_1x1', 2), ('skip_connect', 1)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], 
			[('skip_connect', 3), ('skip_connect', 1)]], 
	reduce_concat=range(2, 6))

# Genotype with nonzero connections:
Genotype(
	normal=[[], 
			[('skip_connect', 0), ('skip_connect', 1), ('nor_conv_3x3', 2)], 
			[('skip_connect', 1), ('nor_conv_1x1', 3)], 
			[('skip_connect', 2), ('avg_pool_3x3', 3)]], 
	normal_concat=range(2, 6), 
	reduce=[[], 
			[], 
			[('nor_conv_3x3', 1), ('nor_conv_3x3', 3)], 
			[('avg_pool_3x3', 0), ('skip_connect', 3), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name epe-nas-bench-entmax-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('nor_conv_3x3', 2), ('skip_connect', 0)], 
			[('nor_conv_1x1', 3), ('nor_conv_1x1', 0)], 
			[('skip_connect', 0), ('avg_pool_3x3', 3)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 1), ('nor_conv_3x3', 0)], 
			[('nor_conv_1x1', 2), ('skip_connect', 1)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 1)], 
			[('skip_connect', 3), ('skip_connect', 1)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.81760
```

##### 8.0 **DONE** `intel14v2 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name epe-nas-bench-entmax-best-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('none', 0)], 
			[('skip_connect', 0), ('skip_connect', 1), ('nor_conv_3x3', 2)], 
			[('skip_connect', 1), ('nor_conv_1x1', 3)], 
			[('skip_connect', 2), ('avg_pool_3x3', 3)]], 
	normal_concat=range(3, 6), 
	reduce=[[('none', 0)], 
			[('none', 0)], 
			[('nor_conv_3x3', 1), ('nor_conv_3x3', 3)], 
			[('avg_pool_3x3', 0), ('skip_connect', 3), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(4, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.76680
```

##### 8.1 **DONE** `intel14v1 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python search.py --name epe-nas-bench-softmax-search --dataset cifar100 --search_space nas-bench-201 --sparsity 1 --batch_size 42 --workers 4 --alphas_path nas-bench-initial-alphas/best-sparsity1.pt
```
```python
# Epoch 48 best 0.63420
Genotype(
	normal=[[('nor_conv_1x1', 1), ('skip_connect', 0)], 
			[('nor_conv_3x3', 1), ('skip_connect', 0)], 
			[('nor_conv_3x3', 1), ('skip_connect', 0)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('nor_conv_3x3', 0), ('skip_connect', 1)], 
			[('nor_conv_3x3', 1), ('skip_connect', 2)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 3)], 
			[('skip_connect', 2), ('nor_conv_1x1', 0)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name epe-nas-bench-softmax-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('nor_conv_1x1', 1), ('skip_connect', 0)], 
			[('nor_conv_3x3', 1), ('skip_connect', 0)], 
			[('nor_conv_3x3', 1), ('skip_connect', 0)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('nor_conv_3x3', 0), ('skip_connect', 1)], 
			[('nor_conv_3x3', 1), ('skip_connect', 2)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 3)], 
			[('skip_connect', 2), ('nor_conv_1x1', 0)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.83250
```



##### 9. **DONE** `intel14v2 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python search.py --name darts-entmax-search-big-lr-cifar100 --dataset cifar100 --search_space darts --sparsity 4 --batch_size 42 --workers 4 --alpha_lr 0.005
```
```python
# Epoch 44 best 0.59824
# Genotype with top-2 connections:
Genotype(
	normal=[[('skip_connect', 1), ('max_pool_3x3', 0)], 
			[('sep_conv_3x3', 0), ('avg_pool_3x3', 1)], 
			[('dil_conv_3x3', 3), ('skip_connect', 0)], 
			[('skip_connect', 3), ('dil_conv_5x5', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 1), ('avg_pool_3x3', 0)], 
			[('dil_conv_5x5', 1), ('avg_pool_3x3', 0)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1)], 
			[('sep_conv_3x3', 1), ('dil_conv_5x5', 3)]], 
	reduce_concat=range(2, 6))


# Genotype with nonzero connections:
Genotype(
	normal=[[], 
			[('sep_conv_3x3', 0)], 
			[('dil_conv_3x3', 3)], 
			[('skip_connect', 0), ('skip_connect', 1), ('avg_pool_3x3', 2), ('skip_connect', 3), ('dil_conv_5x5', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('avg_pool_3x3', 0), ('dil_conv_5x5', 1), ('skip_connect', 2)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('sep_conv_5x5', 2), ('dil_conv_5x5', 3), ('sep_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name darts-entmax-big-lr-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('none', 0)], 
			[('sep_conv_3x3', 0)], 
			[('dil_conv_3x3', 3)], 
			[('skip_connect', 0), ('skip_connect', 1), ('avg_pool_3x3', 2), ('skip_connect', 3), ('dil_conv_5x5', 4)]], 
	normal_concat=range(3, 6), 
	reduce=[[('avg_pool_3x3', 0), ('sep_conv_3x3', 1)], 
			[('avg_pool_3x3', 0), ('dil_conv_5x5', 1), ('skip_connect', 2)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], 
			[('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('sep_conv_5x5', 2), ('dil_conv_5x5', 3), ('sep_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4


---> Final Best Prec@1 = 0.81810
```

##### 10.0 **DONE** `c9 tmux -t 0`
```bash
CUDA_VISIBLE_DEVICES=0 python search.py --name nas-bench-softmax-search-deep-cifar100 --dataset cifar100 --search_space nas-bench-201 --sparsity 1 --batch_size 42 --workers 4 --layers 17
```
```python
# Epoch 47 best 0.61624
# Genotype with top-2 connections:
Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('nor_conv_1x1', 1), ('skip_connect', 0)], 
			[('skip_connect', 0), ('nor_conv_3x3', 3)], 
			[('skip_connect', 0), ('skip_connect', 2)]], 
	normal_concat=range(2, 6), 
	reduce=[[('nor_conv_3x3', 0), ('avg_pool_3x3', 1)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 3)], 
			[('nor_conv_3x3', 4), ('nor_conv_1x1', 1)]], 
	reduce_concat=range(2, 6))


# Genotype with nonzero connections:
Genotype(
	normal=[[('skip_connect', 0)], [], [('skip_connect', 0)], []], 
	normal_concat=range(2, 6), 
	reduce=[[('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3',2)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 2), ('nor_conv_3x3', 3)], 
			[('avg_pool_3x3', 0), ('nor_conv_1x1', 1), ('nor_conv_3x3', 2), ('nor_conv_3x3', 3), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name nas-bench-softmax-deep-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('nor_conv_1x1', 1), ('skip_connect', 0)], 
			[('skip_connect', 0), ('nor_conv_3x3', 3)], 
			[('skip_connect', 0), ('skip_connect', 2)]], 
	normal_concat=range(2, 6), 
	reduce=[[('nor_conv_3x3', 0), ('avg_pool_3x3', 1)], 
			[('nor_conv_3x3', 2), ('nor_conv_3x3', 0)], 
			[('nor_conv_3x3', 0), ('nor_conv_3x3', 3)], 
			[('nor_conv_3x3', 4), ('nor_conv_1x1', 1)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.81880
```


##### 10.1 **DONE** `c9 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python search.py --name nas-bench-entmax-search-big-lr-deep-cifar100 --dataset cifar100 --search_space nas-bench-201 --sparsity 4 --batch_size 42 --workers 4 --alpha_lr 0.005 --layers 17
```
```python
# Epoch 44 best 0.60268
# Genotype with top-2 connections:
Genotype(
	normal=[[('skip_connect', 0), ('skip_connect', 1)], 
			[('skip_connect', 2), ('avg_pool_3x3', 1)], 
			[('skip_connect', 0), ('nor_conv_1x1', 1)], 
			[('skip_connect', 2), ('skip_connect', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('skip_connect', 0), ('avg_pool_3x3', 1)], 
			[('skip_connect', 1), ('nor_conv_3x3', 2)], 
			[('nor_conv_3x3', 0), ('avg_pool_3x3', 1)], 
			[('nor_conv_3x3', 4), ('nor_conv_1x1', 1)]], 
	reduce_concat=range(2, 6))

# Genotype with nonzero connections:
Genotype(
	normal=[[('skip_connect', 0)], [], [('skip_connect', 0)], [('skip_connect', 1), ('skip_connect', 2), ('nor_conv_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('skip_connect', 0), ('avg_pool_3x3', 1)], 
			[], 
			[('nor_conv_3x3', 0)], 
			[('avg_pool_3x3', 0), ('nor_conv_1x1', 1), ('nor_conv_3x3', 2), ('nor_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))
```



## EPE-NAS initialization:

1. [DARTS search space]           [Softmax]  (sparsity=1)
2. [DARTS search space]           [Entmax]   (sparsity=4)
3. [NasBench-201 search space]    [Softmax]  (sparsity=1)
4. [NasBench-201 search space]    [Entmax]   (sparsity=4)


<!-- 
```python
import torch
from epe_darts import genotypes as gt

alpha_normal, alpha_reduce = torch.load('initial_alphas/best-sparsity1.pt')
normal = gt.parse(alpha_normal, search_space='darts', k=2, algorithm='top-k')
reduce = gt.parse(alpha_reduce, search_space='darts', k=2, algorithm='top-k')
concat = range(2, 6)
gt.Genotype(normal=normal, normal_concat=concat, reduce=reduce, reduce_concat=concat)
​``` -->


##### 1. **DONE** `intel14v1 tmux -t 0`
​```bash
CUDA_VISIBLE_DEVICES=0 python epe_search.py --dataset cifar100 --nb_architectures 400 --batch_size 42 --nb_weight_samples 15 --search_space darts --sparsity 1 - random_search
```
```python
# select top-k = 2
Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('avg_pool_3x3', 1), ('max_pool_3x3', 0)], 
			[('sep_conv_3x3', 0), ('dil_conv_5x5', 3)], 
			[('dil_conv_3x3', 2), ('dil_conv_3x3', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 0), ('sep_conv_5x5', 1)], 
			[('dil_conv_5x5', 0), ('dil_conv_3x3', 1)], 
			[('sep_conv_5x5', 0), ('avg_pool_3x3', 3)], 
			[('max_pool_3x3', 0), ('sep_conv_5x5', 1)]], 
	reduce_concat=range(2, 6))

# select all nonzeros
Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('max_pool_3x3', 0), ('avg_pool_3x3', 1), ('dil_conv_5x5', 2)], 
			[('sep_conv_3x3', 0), ('avg_pool_3x3', 1), ('avg_pool_3x3', 2), ('dil_conv_5x5', 3)], 
			[('sep_conv_5x5', 0), ('dil_conv_3x3', 1), ('dil_conv_3x3', 2), ('dil_conv_5x5', 3), ('avg_pool_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 0), ('sep_conv_5x5', 1)], 
			[('dil_conv_5x5', 0), ('dil_conv_3x3', 1), ('sep_conv_5x5', 2)], 
			[('sep_conv_5x5', 0), ('dil_conv_3x3', 1), ('avg_pool_3x3', 2), ('avg_pool_3x3', 3)], 
			[('max_pool_3x3', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 3), ('max_pool_3x3', 4)]], 
	reduce_concat=range(2, 6))
```

##### 2. **DONE** `intel14v1 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=1 python epe_search.py --dataset cifar100 --nb_architectures 400 --batch_size 42 --nb_weight_samples 15 --search_space darts --sparsity 4 - random_search
```
```python
# select top-k = 2
Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('avg_pool_3x3', 1), ('max_pool_3x3', 0)], 
			[('sep_conv_3x3', 0), ('dil_conv_5x5', 3)], 
			[('dil_conv_3x3', 2), ('dil_conv_3x3', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 0), ('sep_conv_5x5', 1)], 
			[('dil_conv_5x5', 0), ('dil_conv_3x3', 1)], 
			[('sep_conv_5x5', 0), ('avg_pool_3x3', 3)], 
			[('max_pool_3x3', 0), ('sep_conv_5x5', 1)]], 
	reduce_concat=range(2, 6))

# select all nonzero
Genotype(
	normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], 
			[('max_pool_3x3', 0), ('avg_pool_3x3', 1), ('dil_conv_5x5', 2)], 
			[('sep_conv_3x3', 0), ('avg_pool_3x3', 1), ('avg_pool_3x3', 2), ('dil_conv_5x5', 3)], 
			[('sep_conv_5x5', 0), ('dil_conv_3x3', 1), ('dil_conv_3x3', 2), ('dil_conv_5x5', 3), ('avg_pool_3x3', 4)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 0), ('sep_conv_5x5', 1)], 
			[('dil_conv_5x5', 0), ('dil_conv_3x3', 1), ('sep_conv_5x5', 2)], 
			[('sep_conv_5x5', 0), ('dil_conv_3x3', 1), ('avg_pool_3x3', 2), ('avg_pool_3x3', 3)], 
			[('max_pool_3x3', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 3), ('max_pool_3x3', 4)]], 
	reduce_concat=range(2, 6))
```

##### 3. **DONE** `intel14v2 tmux -t 0`
```bash
CUDA_VISIBLE_DEVICES=0 python epe_search.py --dataset cifar100 --nb_architectures 400 --batch_size 42 --nb_weight_samples 15 --search_space nas-bench-201 --sparsity 1 - random_search
```
```python
# select top-k = 2
Genotype(
    normal=[[('skip_connect', 0), ('nor_conv_1x1', 1)], 
            [('nor_conv_1x1', 0), ('nor_conv_3x3', 1)], 
            [('nor_conv_3x3', 1), ('skip_connect', 0)], 
            [('nor_conv_3x3', 1), ('nor_conv_3x3', 2)]], 
    normal_concat=range(2, 6), 
    reduce=[[('nor_conv_3x3', 0), ('skip_connect', 1)], 
            [('nor_conv_3x3', 1), ('avg_pool_3x3', 2)], 
            [('nor_conv_3x3', 2), ('skip_connect', 0)], 
            [('nor_conv_1x1', 0), ('skip_connect', 2)]], 
    reduce_concat=range(2, 6))


# select all nonzeros
Genotype(
    normal=[[('skip_connect', 0), ('nor_conv_1x1', 1)], 
            [('nor_conv_1x1', 0), ('nor_conv_3x3', 1)], 
            [('skip_connect', 0), ('nor_conv_3x3', 1), ('skip_connect', 2), ('nor_conv_1x1', 3)], 
            [('nor_conv_3x3', 0), ('nor_conv_3x3', 2), ('avg_pool_3x3', 3)]], 
    normal_concat=range(2, 6), 
    reduce=[[('skip_connect', 1)], 
            [('avg_pool_3x3', 0), ('nor_conv_3x3', 1), ('avg_pool_3x3', 2)], 
            [('skip_connect', 0), ('avg_pool_3x3', 1), ('nor_conv_3x3', 2)], 
            [('nor_conv_1x1', 0), ('skip_connect', 2), ('avg_pool_3x3', 3), ('nor_conv_1x1', 4)]], 
    reduce_concat=range(2, 6))
```

##### 4. **DONE** `intel14v2 tmux -t 1`
```bash
CUDA_VISIBLE_DEVICES=0 python epe_search.py --dataset cifar100 --nb_architectures 400 --batch_size 42 --nb_weight_samples 15 --search_space nas-bench-201 --sparsity 4 - random_search
```
```python
# select top-k = 2
Genotype(
    normal=[[('skip_connect', 0), ('skip_connect', 1)], 
            [('skip_connect', 0), ('nor_conv_3x3', 2)], 
            [('nor_conv_1x1', 3), ('nor_conv_1x1', 0)], 
            [('skip_connect', 0), ('nor_conv_3x3', 2)]], 
    normal_concat=range(2, 6), 
    reduce=[[('nor_conv_1x1', 1), ('nor_conv_3x3', 0)], 
            [('skip_connect', 2), ('avg_pool_3x3', 1)], 
            [('nor_conv_3x3', 0), ('nor_conv_1x1', 2)], 
            [('nor_conv_3x3', 4), ('skip_connect', 3)]], 
    reduce_concat=range(2, 6))

# select all nonzeros
Genotype(
    normal=[[('skip_connect', 0), ('skip_connect', 1)], 
            [('skip_connect', 0), ('avg_pool_3x3', 1), ('nor_conv_3x3', 2)], 
            [('skip_connect', 1), ('nor_conv_1x1', 3)], 
            [('skip_connect', 0), ('skip_connect', 1), ('nor_conv_3x3', 2), ('avg_pool_3x3', 3)]], 
    normal_concat=range(2, 6), 
    reduce=[[], 
            [], 
            [('nor_conv_3x3', 0), ('nor_conv_3x3', 1), ('avg_pool_3x3', 3)], 
            [('avg_pool_3x3', 0), ('skip_connect', 3), ('nor_conv_3x3', 4)]], 
    reduce_concat=[0, 1, 4, 5])
```
