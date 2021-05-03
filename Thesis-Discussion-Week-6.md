# Initialize with EPE-NAS and make sparse with EntMax(alpha=6)

* EPE-NAS score was 746.3716447103341
* Running DARTS training
```python
# Alpha - normal
tensor([[0.0000, 0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0888, 0.0000, 0.0000, 0.0000, 0.9112]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.3683, 0.0000, 0.0000, 0.6317, 0.0000],
        [0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.0000, 0.6891, 0.0000, 0.0000, 0.3109, 0.0000, 0.0000, 0.0000],
        [0.0691, 0.0392, 0.0805, 0.8112, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0707, 0.0000, 0.0000, 0.0000, 0.0000, 0.9293],
        [0.0000, 1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.3739, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.6261, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
        [0.1904, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.8096, 0.0000],
        [1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000, 0.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)

# Alpha - reduce
tensor([[0., 1., 0., 0., 0., 0., 0., 0.],
        [1., 0., 0., 0., 0., 0., 0., 0.]], device='cuda:0',
       grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.0000, 0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.9347, 0.0000, 0.0000, 0.0000, 0.0653, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.1446, 0.0000, 0.0000, 0.1229, 0.7326, 0.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.0000, 0.1049, 0.0000, 0.0000, 0.0000, 0.0000, 0.8951, 0.0000],
        [0.0202, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.9798, 0.0000],
        [0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.0000, 0.0000, 1.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.1470, 0.0000, 0.0000, 0.0000, 0.0000, 0.8530, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.7462, 0.2538, 0.0000, 0.0000, 0.0000],
        [0.0778, 0.0000, 0.0000, 0.0000, 0.0000, 0.9222, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
```

**SELECT with VANILLA DARTS**
*Running on intel14v1 tmux -t 0*

```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name cifar10 --dataset cifar10 --genotype "Genotype(
  normal=[[('sep_conv_3x3', 0), ('sep_conv_3x3', 1)], 
          [('skip_connect', 2), ('dil_conv_3x3', 0)], 
          [('avg_pool_3x3', 3), ('sep_conv_3x3', 1)], 
          [('max_pool_3x3', 3), ('dil_conv_5x5', 0)]], 
  normal_concat=range(2, 6), 
  reduce=[[('max_pool_3x3', 1), ('avg_pool_3x3', 0)], 
          [('max_pool_3x3', 1), ('sep_conv_3x3', 0)], 
          [('skip_connect', 2), ('dil_conv_5x5', 1)], 
          [('dil_conv_3x3', 1), ('sep_conv_3x3', 2)]], 
  reduce_concat=range(2, 6))" --batch_size 55
# Best score so far (training hasn't finished yet): Valid: [424/600] Final Prec@1 95.9200%
```


**SELECT with EntMax > 0**
*Running on intel14v1 tmux -t 1*
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name cifar10 --dataset cifar10 --genotype "Genotype(
  normal=[[('sep_conv_3x3', 0), ('sep_conv_3x3', 1)],
          [('skip_connect', 2), ('sep_conv_3x3', 1), ('dil_conv_3x3', 0), ('dil_conv_5x5', 1)], 
          [('max_pool_3x3', 1), ('avg_pool_3x3', 0), ('avg_pool_3x3', 1), ('avg_pool_3x3', 3), ('skip_connect', 1), ('skip_connect', 2), ('sep_conv_3x3', 1), ('sep_conv_5x5', 0)], 
          [('max_pool_3x3', 0), ('max_pool_3x3', 2), ('max_pool_3x3', 3), ('dil_conv_5x5', 0), ('dil_conv_5x5', 2), ('dil_conv_5x5', 4)]], 
  normal_concat=range(2, 6), 
  reduce=[[('max_pool_3x3', 1), ('avg_pool_3x3', 0)], 
  [('max_pool_3x3', 1), ('skip_connect', 2), ('sep_conv_3x3', 0), ('sep_conv_5x5', 1), ('dil_conv_3x3', 2), ('dil_conv_5x5', 2)], 
  [('max_pool_3x3', 1), ('avg_pool_3x3', 0), ('skip_connect', 2), ('dil_conv_5x5', 0), ('dil_conv_5x5', 1)], 
  [('max_pool_3x3', 1), ('max_pool_3x3', 3), ('skip_connect', 0), ('sep_conv_3x3', 2), ('sep_conv_5x5', 2), ('dil_conv_3x3', 1), ('dil_conv_3x3', 3)]], 
  reduce_concat=range(2, 6))" --batch_size 48
# Best score so far (training hasn't finished yet): Valid: [197/600] Final Prec@1 93.0800%
```


**SELECT with EntMax > 0.125**
*Running on intel14v2 tmux -t 0*
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name cifar10 --dataset cifar10 --genotype "Genotype(
  normal=[[('sep_conv_3x3', 0)], 
          [('skip_connect', 2), ('sep_conv_3x3', 1), ('dil_conv_3x3', 0), ('dil_conv_5x5', 1)], 
          [('avg_pool_3x3', 0), ('avg_pool_3x3', 3), ('sep_conv_3x3', 1), ('sep_conv_5x5', 0)], 
          [('max_pool_3x3', 0), ('max_pool_3x3', 2), ('max_pool_3x3', 3), ('dil_conv_5x5', 0), ('dil_conv_5x5', 2), ('dil_conv_5x5', 4)]], 
  normal_concat=range(2, 6), 
  reduce=[[('max_pool_3x3', 1), ('avg_pool_3x3', 0)], 
          [('max_pool_3x3', 1), ('skip_connect', 2), ('sep_conv_3x3', 0), ('dil_conv_5x5', 2)], 
          [('skip_connect', 2), ('dil_conv_5x5', 0), ('dil_conv_5x5', 1)], 
          [('max_pool_3x3', 1), ('skip_connect', 0), ('sep_conv_3x3', 2), ('sep_conv_5x5', 2), ('dil_conv_3x3', 1), ('dil_conv_3x3', 3)]], 
  reduce_concat=range(2, 6))" --batch_size 48
# Best score so far (training hasn't finished yet): Valid: [318/600] Final Prec@1 94.5700%
```

**SELECT with EntMax > 0.25**
*Running on intel14v2 tmux -t 1*
```bash
CUDA_VISIBLE_DEVICES=1 python augment.py --name cifar10 --dataset cifar10 --genotype "Genotype(
  normal=[[('sep_conv_3x3', 0)], 
          [('skip_connect', 2), ('sep_conv_3x3', 1), ('dil_conv_3x3', 0), ('dil_conv_5x5', 1)], 
          [('avg_pool_3x3', 0), ('avg_pool_3x3', 3), ('sep_conv_3x3', 1), ('sep_conv_5x5', 0)], 
          [('max_pool_3x3', 0), ('max_pool_3x3', 3), ('dil_conv_5x5', 0), ('dil_conv_5x5', 2), ('dil_conv_5x5', 4)]], 
  normal_concat=range(2, 6), 
  reduce=[[('max_pool_3x3', 1), ('avg_pool_3x3', 0)], 
          [('max_pool_3x3', 1), ('sep_conv_3x3', 0), ('dil_conv_5x5', 2)], 
          [('skip_connect', 2), ('dil_conv_5x5', 0), ('dil_conv_5x5', 1)], 
          [('skip_connect', 0), ('sep_conv_3x3', 2), ('sep_conv_5x5', 2), ('dil_conv_3x3', 1), ('dil_conv_3x3', 3)]], 
  reduce_concat=range(2, 6))" --batch_size 48
# Best score so far (training hasn't finished yet): Valid: [353/600] Final Prec@1 95.0500%
```











**EPE-NAS initialization and Vanilla DARTS fine-tuning:** Final best Prec@1 = 97.3400%

**EPE-NAS initialization and EntMax(1...4) DARTS fine-tuning:** Final best Prec@1 = 96.7500%

**EPE-NAS initialization and CIFAR-10 full training:** Final best Prec@1 = 96.2000% (97.1600% on the second best score)

**Search + full training with EntmaxBisect(alpha=1...4):** Didn't learn anything


