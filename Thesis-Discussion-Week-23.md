### BOHB with max epochs set to 600 results: https://wandb.ai/martin97/augment-epe-darts/runs/14q8sdod

```python
Genotype(normal=[[('dil_conv_3x3', 0)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('dil_conv_3x3', 2)], [('dil_conv_3x3', 0), ('avg_pool_3x3', 1), ('sep_conv_5x5', 2), ('dil_conv_5x5', 3)], [('max_pool_3x3', 0), ('sep_conv_3x3', 1), ('sep_conv_3x3', 2), ('avg_pool_3x3', 3), ('dil_conv_3x3', 4)]],
            normal_concat=range(2, 6),
            reduce=[[('dil_conv_5x5', 0), ('sep_conv_3x3', 1)], [('sep_conv_3x3', 2)], [('skip_connect', 0), ('max_pool_3x3', 1), ('avg_pool_3x3', 2), ('sep_conv_3x3', 3)], [('dil_conv_5x5', 0), ('avg_pool_3x3', 1), ('sep_conv_3x3', 2), ('dil_conv_3x3', 3), ('sep_conv_3x3', 4)]],
            reduce_concat=range(2, 6))

# Validation top1 accuracy: 83.930
```


### Running BOHB for maximum time in minutes set to 200: https://wandb.ai/martin97/hyperband
```python
Genotype(normal=[[('max_pool_3x3', 0), ('avg_pool_3x3', 1)], [('skip_connect', 0),('dil_conv_3x3', 1)], [('sep_conv_5x5', 1), ('skip_connect', 2), ('dil_conv_3x3', 3)], [('sep_conv_3x3', 0), ('dil_conv_5x5', 1), ('dil_conv_5x5', 2), ('max_pool_3x3', 4)]],
            normal_concat=range(2, 6),
            reduce=[[('sep_conv_3x3',0),('dil_conv_5x5',1)], [('dil_conv_5x5',0),('dil_conv_5x5',1)], [('dil_conv_5x5',1),('dil_conv_5x5',2)], [('skip_connect',1),('dil_conv_3x3',2),('sep_conv_5x5',3),('avg_pool_3x3',4)]],
            reduce_concat=range(2, 6))

# Validation top1 accuracy: 83.230
```



### Entmax with bad approximation
Because of the approximation, the pruning didn't actually take place (all the values were always above 0)
These experiments were still very interesting in terms of the graphs (please have a look at the progress of the connection types).
```python 
# entmax4: https://wandb.ai/martin97/pruning/runs/u1pt1u2i
Genotype(normal=[[('sep_conv_5x5', 0), ('max_pool_3x3', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('max_pool_3x3', 3)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('dil_conv_5x5', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 2), ('max_pool_3x3', 3)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 2), ('sep_conv_5x5', 3), ('sep_conv_5x5', 4)]], reduce_concat=range(2, 6))


# entmax3: https://wandb.ai/martin97/pruning/runs/227f8n65
Genotype(normal=[[('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('max_pool_3x3', 3)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('dil_conv_5x5', 2), ('dil_conv_5x5', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 2)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 2), ('sep_conv_5x5', 3)], [('sep_conv_5x5', 0), ('sep_conv_3x3', 1), ('sep_conv_5x5', 2), ('sep_conv_5x5', 3), ('sep_conv_5x5', 4)]], reduce_concat=range(2, 6))
```

### Entmax with the right approximation
```python
# entmax2: https://wandb.ai/martin97/pruning/runs/1rt7isnj
Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('dil_conv_3x3', 2)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('skip_connect', 2), ('sep_conv_5x5', 3)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 2), ('dil_conv_3x3', 3), ('sep_conv_3x3', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0)], [('max_pool_3x3', 2)], [('max_pool_3x3', 3)], [('sep_conv_3x3', 1), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
# 80.800 https://wandb.ai/martin97/augment-epe-darts/runs/uqvz2lgy

# entmax3: https://wandb.ai/martin97/pruning/runs/11xmcvq1
Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('avg_pool_3x3', 2)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('skip_connect', 2), ('dil_conv_5x5', 3)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1), ('sep_conv_5x5', 2), ('sep_conv_5x5', 3), ('sep_conv_3x3', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_5x5', 0)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 1), ('dil_conv_5x5', 2)], [('max_pool_3x3', 0), ('dil_conv_5x5', 2), ('max_pool_3x3', 3)], [('sep_conv_5x5', 0), ('sep_conv_3x3', 1), ('max_pool_3x3', 2), ('max_pool_3x3', 3), ('max_pool_3x3', 4)]], reduce_concat=range(2, 6))
# 82.650 https://wandb.ai/martin97/augment-epe-darts/runs/27qfszbx

# entmax4: https://wandb.ai/martin97/pruning/runs/a7t5k67e
Genotype(normal=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], [('max_pool_3x3', 0), ('max_pool_3x3', 1), ('max_pool_3x3', 2)], [('sep_conv_3x3', 0), ('dil_conv_5x5', 1), ('max_pool_3x3', 2), ('skip_connect', 3)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1), ('max_pool_3x3', 2), ('skip_connect', 3), ('skip_connect', 4)]], normal_concat=range(2, 6), reduce=[[('max_pool_3x3', 0), ('sep_conv_5x5', 1)], [('sep_conv_3x3', 0), ('dil_conv_3x3', 1), ('max_pool_3x3', 2)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1), ('dil_conv_5x5', 2), ('sep_conv_5x5', 3)], [('sep_conv_3x3', 0), ('sep_conv_3x3', 1), ('max_pool_3x3', 2), ('sep_conv_5x5', 3), ('dil_conv_5x5', 4)]], reduce_concat=range(2, 6))
# 82.030 https://wandb.ai/martin97/augment-epe-darts/runs/2p1nujab
```


# BOHB on top of DARTS: https://wandb.ai/martin97/hyperdarts
```python
Genotype(normal=[[('sep_conv_3x3',0),('sep_conv_5x5',1)], [('skip_connect',0),('skip_connect',1)], [('skip_connect',0), ('sep_conv_3x3',3)], [('skip_connect',0)]], normal_concat=range(2, 6), reduce=[[('skip_connect',0),('dil_conv_5x5',1)], [('avg_pool_3x3',0),('sep_conv_5x5',1),('max_pool_3x3',2)], [('avg_pool_3x3',0),('sep_conv_3x3',1),('sep_conv_5x5',2)], [('max_pool_3x3',0),('max_pool_3x3',1),('dil_conv_3x3',3)]], reduce_concat=range(2, 6))

# https://wandb.ai/martin97/augment-epe-darts/runs/8kzg9eyc
# Validation top1 accuracy: 83.250
```
