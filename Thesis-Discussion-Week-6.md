# Experiments

**Initialize with EPE-NAS and make sparse with EntMax(alpha=6):** currently running on the full-training, but the results for the search phase are the following:

```python
# Alpha - normal
         max      avg     skip   sep3x3  sep5x5  dil3x3  dil5x5   zero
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
        max      avg     skip   sep3x3  sep5x5  dil3x3  dil5x5   zero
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



**EPE-NAS initialization and Vanilla DARTS fine-tuning:** Final best Prec@1 = 97.3400%

**EPE-NAS initialization and EntMax(1...4) DARTS fine-tuning:** Final best Prec@1 = 96.7500%

**EPE-NAS initialization and CIFAR-10 full training:** Final best Prec@1 = 96.2000% (97.1600% on the second best score)

**Search + full training with EntmaxBisect(alpha=1...4):** Didn't learn anything

