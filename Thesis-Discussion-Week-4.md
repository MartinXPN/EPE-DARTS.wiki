### Overview

* DARTS with EPE-NAS alphas is ready
* Experiments on EntMax are in progress
* Bottleneck: **Not enough compute**. Spending most of the time just waiting for the training to complete instead of writing code.
    * Each experiment takes ~1 day for DARTS search + ~2 days for full training after the found cell structure
    * Only 2 GPUs are available: 12GB TITAN V, 8GB GeForce GTX 1080



### Initialize alphas with EPE-NAS

* Ran the experiments for several tries on CIFAR-10. 

* Haven't tried saving the alphas and running DARTS training from there.

* Several numbers from the logs:

    ```
    # Bigger score is better
    29089.903999412156
    28202.81663051323
    29023.661245805975
    28910.058528146565
    29531.190023492127
    28204.717089704125
    29017.43452109218
    29136.18021343713
    29049.844414538744
    ...
    ```

* We can try to experiment with different initializations of alphas (currently )

    ```python
    for i in range(n_nodes):
      	self.alpha_normal.append(nn.Parameter(1e-3*torch.randn(i+2, n_ops)))
      	self.alpha_reduce.append(nn.Parameter(1e-3*torch.randn(i+2, n_ops)))
    ```

* TODO When the GPUs are available:

    1. run EPE-NAS on DARTS alphas for 100 tries (for example)
    2. select the best initial alphas
    3. Run VANILLA-DARTS training (full)
    4. Run EntMax-DARTAS training (full)
    5. Use the softmax(alphas) from here to train DARTS-full
    6. Use the alphas - set random ones to 0 and apply softmax and train DARTS-full



### VANILLA DARTS

**Alpha - normal**

```python
          max      avg     skip  sep3x3  sep5x5  dil3x3  dil5x5   zero
tensor([[0.0894, 0.0775, 0.2266, 0.1550, 0.0964, 0.1246, 0.1114, 0.1192],
        [0.0431, 0.0333, 0.0599, 0.1725, 0.1645, 0.1188, 0.1077, 0.3002]],
       device='cuda:0', grad_fn=<SoftmaxBackward>)
tensor([[0.0912, 0.0728, 0.1549, 0.2049, 0.0869, 0.1276, 0.1101, 0.1516],
        [0.0529, 0.0391, 0.0742, 0.0915, 0.0925, 0.0894, 0.0824, 0.4782],
        [0.0318, 0.0283, 0.0758, 0.0517, 0.0810, 0.0752, 0.0773, 0.5789]],
       device='cuda:0', grad_fn=<SoftmaxBackward>)
tensor([[0.0786, 0.0673, 0.1334, 0.1123, 0.1100, 0.1071, 0.1058, 0.2855],
        [0.0391, 0.0311, 0.0548, 0.0681, 0.0649, 0.1320, 0.0732, 0.5368],
        [0.0229, 0.0211, 0.0508, 0.0529, 0.0370, 0.0591, 0.0533, 0.7029],
        [0.0151, 0.0154, 0.0256, 0.0355, 0.0371, 0.0408, 0.0349, 0.7955]],
       device='cuda:0', grad_fn=<SoftmaxBackward>)
tensor([[0.0751, 0.0682, 0.1402, 0.0987, 0.0712, 0.1061, 0.0945, 0.3461],
        [0.0313, 0.0257, 0.0450, 0.0728, 0.0757, 0.0784, 0.0609, 0.6103],
        [0.0194, 0.0175, 0.0433, 0.0463, 0.0361, 0.0368, 0.0443, 0.7564],
        [0.0144, 0.0137, 0.0223, 0.0340, 0.0311, 0.0282, 0.0369, 0.8194],
        [0.0105, 0.0110, 0.0158, 0.0268, 0.0275, 0.0266, 0.0250, 0.8569]],
       device='cuda:0', grad_fn=<SoftmaxBackward>)
```

**Alpha - reduce**

```python
          max      avg     skip  sep3x3  sep5x5  dil3x3  dil5x5   zero
tensor([[0.1802, 0.1437, 0.1422, 0.1262, 0.1250, 0.1061, 0.0850, 0.0916],
        [0.1568, 0.1357, 0.1543, 0.1105, 0.1268, 0.1111, 0.0857, 0.1191]],
       device='cuda:0', grad_fn=<SoftmaxBackward>)
tensor([[0.1656, 0.1546, 0.1494, 0.1078, 0.1141, 0.1031, 0.1303, 0.0753],
        [0.1618, 0.1559, 0.1359, 0.1026, 0.1272, 0.1062, 0.1005, 0.1099],
        [0.0722, 0.0857, 0.1819, 0.1125, 0.1175, 0.1119, 0.1387, 0.1795]],
       device='cuda:0', grad_fn=<SoftmaxBackward>)
tensor([[0.1622, 0.1425, 0.1285, 0.1208, 0.1159, 0.1272, 0.1171, 0.0857],
        [0.1924, 0.2053, 0.1113, 0.0979, 0.1174, 0.0844, 0.0883, 0.1029],
        [0.0705, 0.0846, 0.1967, 0.1237, 0.1195, 0.1276, 0.1200, 0.1574],
        [0.0661, 0.0788, 0.1810, 0.1182, 0.0944, 0.1437, 0.1232, 0.1946]],
       device='cuda:0', grad_fn=<SoftmaxBackward>)
tensor([[0.1514, 0.1266, 0.1271, 0.1203, 0.1182, 0.1265, 0.1283, 0.1016],
        [0.1568, 0.1550, 0.1104, 0.1167, 0.1151, 0.1384, 0.0940, 0.1135],
        [0.0605, 0.0764, 0.1758, 0.1365, 0.1168, 0.1335, 0.1483, 0.1522],
        [0.0613, 0.0726, 0.1646, 0.1272, 0.1260, 0.1322, 0.1324, 0.1838],
        [0.0531, 0.0651, 0.1217, 0.1053, 0.0871, 0.1304, 0.1627, 0.2745]],
       device='cuda:0', grad_fn=<SoftmaxBackward>)
```



**Best result**

```bash
03/08 08:44:15 AM | Train: [47/50] Step 000/390 Loss 0.017 Prec@(1,5) (100.0%, 100.0%)
03/08 08:46:15 AM | Train: [47/50] Step 050/390 Loss 0.024 Prec@(1,5) (99.5%, 100.0%)
03/08 08:48:14 AM | Train: [47/50] Step 100/390 Loss 0.023 Prec@(1,5) (99.6%, 100.0%)
03/08 08:50:13 AM | Train: [47/50] Step 150/390 Loss 0.024 Prec@(1,5) (99.5%, 100.0%)
03/08 08:52:12 AM | Train: [47/50] Step 200/390 Loss 0.024 Prec@(1,5) (99.6%, 100.0%)
03/08 08:54:12 AM | Train: [47/50] Step 250/390 Loss 0.024 Prec@(1,5) (99.6%, 100.0%)
03/08 08:56:11 AM | Train: [47/50] Step 300/390 Loss 0.024 Prec@(1,5) (99.6%, 100.0%)
03/08 08:58:11 AM | Train: [47/50] Step 350/390 Loss 0.024 Prec@(1,5) (99.6%, 100.0%)
03/08 08:59:46 AM | Train: [47/50] Step 390/390 Loss 0.024 Prec@(1,5) (99.6%, 100.0%)
03/08 08:59:46 AM | Train: [47/50] Final Prec@1 99.6200%
03/08 08:59:46 AM | Valid: [47/50] Step 000/390 Loss 0.475 Prec@(1,5) (82.8%, 100.0%)
03/08 08:59:52 AM | Valid: [47/50] Step 050/390 Loss 0.414 Prec@(1,5) (88.6%, 99.5%)
03/08 08:59:58 AM | Valid: [47/50] Step 100/390 Loss 0.392 Prec@(1,5) (89.0%, 99.6%)
03/08 09:00:04 AM | Valid: [47/50] Step 150/390 Loss 0.399 Prec@(1,5) (88.8%, 99.5%)
03/08 09:00:10 AM | Valid: [47/50] Step 200/390 Loss 0.399 Prec@(1,5) (88.7%, 99.5%)
03/08 09:00:15 AM | Valid: [47/50] Step 250/390 Loss 0.401 Prec@(1,5) (88.6%, 99.5%)
03/08 09:00:21 AM | Valid: [47/50] Step 300/390 Loss 0.400 Prec@(1,5) (88.6%, 99.5%)
03/08 09:00:27 AM | Valid: [47/50] Step 350/390 Loss 0.402 Prec@(1,5) (88.5%, 99.4%)
03/08 09:00:32 AM | Valid: [47/50] Step 390/390 Loss 0.401 Prec@(1,5) (88.5%, 99.4%)
03/08 09:00:32 AM | Valid: [47/50] Final Prec@1 88.5000%
```

```bash
03/08 09:49:33 AM | Final best Prec@1 = 88.5000%
03/08 09:49:33 AM | Best Genotype = Genotype(
  normal=[[('skip_connect', 0), ('sep_conv_3x3', 1)], 
  				[('sep_conv_3x3', 0), ('sep_conv_5x5', 2)], 
  				[('dil_conv_3x3', 1), ('skip_connect', 0)], 
  				[('skip_connect', 0), ('dil_conv_3x3', 1)]], 
  normal_concat=range(2, 6), 
  reduce=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], 
  				[('skip_connect', 2), ('max_pool_3x3', 0)], 
  				[('avg_pool_3x3', 1), ('skip_connect', 2)], 
  				[('dil_conv_5x5', 4), ('skip_connect', 2)]], 
  reduce_concat=range(2, 6))
```



**Full training**


```bash
python augment.py --name cifar10 --dataset cifar10 --genotype "Genotype(
  normal=[[('skip_connect', 0), ('sep_conv_3x3', 1)], 
  				[('sep_conv_3x3', 0), ('sep_conv_5x5', 2)], 
  				[('dil_conv_3x3', 1), ('skip_connect', 0)], 
  				[('skip_connect', 0), ('dil_conv_3x3', 1)]], 
  normal_concat=range(2, 6), 
  reduce=[[('max_pool_3x3', 0), ('max_pool_3x3', 1)], 
  				[('skip_connect', 2), ('max_pool_3x3', 0)], 
  				[('avg_pool_3x3', 1), ('skip_connect', 2)], 
  				[('dil_conv_5x5', 4), ('skip_connect', 2)]], 
  reduce_concat=range(2, 6)
)"

# Final best Prec@1 = 97.2000% | Valid: [565/600] Final Prec@1 97.2000%
```


### SparseMax = EntmaxBisect(alpha=2)

**Alpha - normal**

```python
          max      avg     skip  sep3x3  sep5x5  dil3x3  dil5x5   zero
tensor([[0.0000, 0.0000, 0.0432, 0.0317, 0.0154, 0.0220, 0.0104, 0.8773],
        [0.0000, 0.0000, 0.0527, 0.0234, 0.0111, 0.0096, 0.0041, 0.8991]],
       device='cuda:0', grad_fn=<SparsemaxFunctionBackward>)
tensor([[0.0115, 0.0000, 0.0164, 0.0309, 0.0090, 0.0106, 0.0116, 0.9100],
        [0.0000, 0.0000, 0.0094, 0.0034, 0.0080, 0.0121, 0.0071, 0.9599],
        [0.0000, 0.0000, 0.0801, 0.0106, 0.0049, 0.0108, 0.0058, 0.8879]],
       device='cuda:0', grad_fn=<SparsemaxFunctionBackward>)
tensor([[0.0181, 0.0000, 0.0426, 0.0233, 0.0058, 0.0000, 0.0087, 0.9015],
        [0.0210, 0.0000, 0.0481, 0.0102, 0.0104, 0.0094, 0.0086, 0.8922],
        [0.0000, 0.0000, 0.1308, 0.0000, 0.0085, 0.0084, 0.0000, 0.8523],
        [0.0000, 0.0000, 0.0395, 0.0000, 0.0000, 0.0000, 0.0000, 0.9605]],
       device='cuda:0', grad_fn=<SparsemaxFunctionBackward>)
tensor([[0.0268, 0.0000, 0.0313, 0.0204, 0.0000, 0.0045, 0.0111, 0.9059],
        [0.0000, 0.0000, 0.0409, 0.0138, 0.0094, 0.0000, 0.0095, 0.9264],
        [0.0000, 0.0000, 0.1128, 0.0121, 0.0101, 0.0000, 0.0051, 0.8599],
        [0.0000, 0.0000, 0.0476, 0.0000, 0.0000, 0.0000, 0.0077, 0.9447],
        [0.0000, 0.0000, 0.0000, 0.0118, 0.0000, 0.0000, 0.0000, 0.9882]],
       device='cuda:0', grad_fn=<SparsemaxFunctionBackward>)
```

**Alpha - reduce**

```python
          max      avg     skip  sep3x3  sep5x5  dil3x3  dil5x5   zero
tensor([[0.3239, 0.1339, 0.0860, 0.0756, 0.1244, 0.1479, 0.1083, 0.0000],
        [0.1709, 0.0648, 0.2447, 0.1176, 0.1522, 0.0841, 0.0000, 0.1659]],
       device='cuda:0', grad_fn=<SparsemaxFunctionBackward>)
tensor([[0.3083, 0.2544, 0.0000, 0.0298, 0.1689, 0.0811, 0.1543, 0.0032],
        [0.1392, 0.0000, 0.1552, 0.0768, 0.1281, 0.0577, 0.1513, 0.2917],
        [0.0000, 0.0000, 0.1358, 0.0414, 0.0977, 0.1411, 0.2360, 0.3481]],
       device='cuda:0', grad_fn=<SparsemaxFunctionBackward>)
tensor([[0.4034, 0.3301, 0.0000, 0.0584, 0.1289, 0.0277, 0.0422, 0.0092],
        [0.1996, 0.0000, 0.1489, 0.1478, 0.0676, 0.1021, 0.0232, 0.3109],
        [0.0765, 0.0052, 0.2928, 0.0949, 0.0000, 0.0382, 0.1037, 0.3887],
        [0.0000, 0.0000, 0.2398, 0.0882, 0.0710, 0.1786, 0.1297, 0.2927]],
       device='cuda:0', grad_fn=<SparsemaxFunctionBackward>)
tensor([[0.4416, 0.2026, 0.0393, 0.0822, 0.1637, 0.0000, 0.0000, 0.0706],
        [0.2322, 0.0619, 0.1536, 0.1628, 0.0771, 0.2353, 0.0772, 0.0000],
        [0.0203, 0.0000, 0.3451, 0.0000, 0.0304, 0.1573, 0.0000, 0.4468],
        [0.0000, 0.0000, 0.2233, 0.0478, 0.0315, 0.0735, 0.0969, 0.5269],
        [0.0000, 0.0000, 0.1701, 0.0592, 0.0000, 0.0069, 0.0734, 0.6904]],
       device='cuda:0', grad_fn=<SparsemaxFunctionBackward>)
```



**Best result**

```bash
03/09 12:17:02 PM | Train: [43/50] Step 000/390 Loss 0.084 Prec@(1,5) (98.4%, 100.0%)
03/09 12:19:06 PM | Train: [43/50] Step 050/390 Loss 0.095 Prec@(1,5) (98.4%, 100.0%)
03/09 12:21:09 PM | Train: [43/50] Step 100/390 Loss 0.096 Prec@(1,5) (98.4%, 100.0%)
03/09 12:23:12 PM | Train: [43/50] Step 150/390 Loss 0.098 Prec@(1,5) (98.3%, 100.0%)
03/09 12:25:15 PM | Train: [43/50] Step 200/390 Loss 0.098 Prec@(1,5) (98.3%, 100.0%)
03/09 12:27:19 PM | Train: [43/50] Step 250/390 Loss 0.098 Prec@(1,5) (98.2%, 100.0%)
03/09 12:29:22 PM | Train: [43/50] Step 300/390 Loss 0.098 Prec@(1,5) (98.3%, 100.0%)
03/09 12:31:25 PM | Train: [43/50] Step 350/390 Loss 0.098 Prec@(1,5) (98.3%, 100.0%)
03/09 12:33:03 PM | Train: [43/50] Step 390/390 Loss 0.099 Prec@(1,5) (98.2%, 100.0%)
03/09 12:33:04 PM | Train: [43/50] Final Prec@1 98.2360%
03/09 12:33:04 PM | Valid: [43/50] Step 000/390 Loss 0.219 Prec@(1,5) (95.3%, 100.0%)
03/09 12:33:10 PM | Valid: [43/50] Step 050/390 Loss 0.356 Prec@(1,5) (88.4%, 99.4%)
03/09 12:33:15 PM | Valid: [43/50] Step 100/390 Loss 0.370 Prec@(1,5) (88.0%, 99.4%)
03/09 12:33:21 PM | Valid: [43/50] Step 150/390 Loss 0.362 Prec@(1,5) (88.5%, 99.4%)
03/09 12:33:27 PM | Valid: [43/50] Step 200/390 Loss 0.364 Prec@(1,5) (88.3%, 99.4%)
03/09 12:33:33 PM | Valid: [43/50] Step 250/390 Loss 0.371 Prec@(1,5) (88.1%, 99.4%)
03/09 12:33:39 PM | Valid: [43/50] Step 300/390 Loss 0.365 Prec@(1,5) (88.3%, 99.4%)
03/09 12:33:45 PM | Valid: [43/50] Step 350/390 Loss 0.368 Prec@(1,5) (88.1%, 99.5%)
03/09 12:33:49 PM | Valid: [43/50] Step 390/390 Loss 0.366 Prec@(1,5) (88.2%, 99.4%)
03/09 12:33:49 PM | Valid: [43/50] Final Prec@1 88.2080%
```

```bash
03/09 02:31:37 PM | Final best Prec@1 = 88.2080%
03/09 02:31:37 PM | Best Genotype = Genotype(
	normal=[[('skip_connect', 1), ('skip_connect', 0)], 
					[('skip_connect', 2), ('sep_conv_3x3', 0)], 
					[('skip_connect', 2), ('skip_connect', 3)], 
					[('skip_connect', 2), ('skip_connect', 3)]], 
	normal_concat=range(2, 6), 
	reduce=[[('max_pool_3x3', 0), ('skip_connect', 1)], 
					[('max_pool_3x3', 0), ('dil_conv_5x5', 2)], 
					[('max_pool_3x3', 0), ('skip_connect', 2)], 
					[('max_pool_3x3', 0), ('skip_connect', 2)]], 
	reduce_concat=range(2, 6))
```

**Full training**

```bash
# Haven't ran the training as the alphas are not sparse enough
```









### EntmaxBisect(alpha=4)

**Alpha - normal**

```python
          max      avg     skip  sep3x3  sep5x5  dil3x3  dil5x5   zero
tensor([[0.0000, 0.0000, 0.0000, 0.6869, 0.0000, 0.0000, 0.0000, 0.3131],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0157, 0.0000, 0.9843]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.2213, 0.0000, 0.0000, 0.3720, 0.0000, 0.0000, 0.0000, 0.4068],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0716, 0.0000, 0.0000, 0.9284],
        [0.0000, 0.0000, 0.0734, 0.0000, 0.0000, 0.0000, 0.0000, 0.9266]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.0815, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.9185],
        [0.0000, 0.0000, 0.6503, 0.1463, 0.0000, 0.2034, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0146, 0.0000, 0.9854],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0951, 0.0000, 0.9049],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
        [0.4705, 0.0000, 0.0000, 0.1495, 0.0000, 0.0000, 0.3800, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
```

**Alpha - reduce**

```python
          max      avg     skip  sep3x3  sep5x5  dil3x3  dil5x5   zero
tensor([[0.0000, 0.0000, 0.5035, 0.2172, 0.0000, 0.0000, 0.2792, 0.0000],
        [0.0000, 0.0000, 0.4628, 0.0000, 0.0000, 0.5372, 0.0000, 0.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.5356, 0.0000, 0.4644, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.5302, 0.4698, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.4103, 0.5897, 0.0000, 0.0000]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.0000, 0.0000, 0.0000, 0.3200, 0.4279, 0.0000, 0.2521, 0.0000],
        [0.0000, 0.8802, 0.0000, 0.0000, 0.0000, 0.0000, 0.1198, 0.0000],
        [0.0000, 0.0000, 0.6654, 0.0000, 0.0000, 0.0000, 0.0000, 0.3346],
        [0.0000, 0.0000, 0.1217, 0.0000, 0.2281, 0.0000, 0.0000, 0.6503]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
tensor([[0.6486, 0.3514, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
        [0.4323, 0.0000, 0.2938, 0.0000, 0.0000, 0.0000, 0.2739, 0.0000],
        [0.0831, 0.0000, 0.6583, 0.0000, 0.0000, 0.0000, 0.0000, 0.2587],
        [0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 1.0000],
        [0.0000, 0.0000, 0.4727, 0.0000, 0.0000, 0.2703, 0.0000, 0.2570]],
       device='cuda:0', grad_fn=<EntmaxBisectFunctionBackward>)
```



**Best result**

```bash
03/10 01:59:05 PM | Train: [49/50] Step 000/390 Loss 0.081 Prec@(1,5) (98.4%, 100.0%)
03/10 02:01:12 PM | Train: [49/50] Step 050/390 Loss 0.114 Prec@(1,5) (96.6%, 100.0%)
03/10 02:03:18 PM | Train: [49/50] Step 100/390 Loss 0.118 Prec@(1,5) (96.3%, 100.0%)
03/10 02:05:25 PM | Train: [49/50] Step 150/390 Loss 0.123 Prec@(1,5) (96.1%, 100.0%)
03/10 02:07:31 PM | Train: [49/50] Step 200/390 Loss 0.127 Prec@(1,5) (95.8%, 100.0%)
03/10 02:09:38 PM | Train: [49/50] Step 250/390 Loss 0.126 Prec@(1,5) (95.9%, 100.0%)
03/10 02:11:44 PM | Train: [49/50] Step 300/390 Loss 0.126 Prec@(1,5) (95.8%, 100.0%)
03/10 02:13:50 PM | Train: [49/50] Step 350/390 Loss 0.128 Prec@(1,5) (95.8%, 100.0%)
03/10 02:15:31 PM | Train: [49/50] Step 390/390 Loss 0.128 Prec@(1,5) (95.8%, 100.0%)
03/10 02:15:31 PM | Train: [49/50] Final Prec@1 95.7680%
03/10 02:15:32 PM | Valid: [49/50] Step 000/390 Loss 0.543 Prec@(1,5) (82.8%, 98.4%)
03/10 02:15:40 PM | Valid: [49/50] Step 050/390 Loss 0.463 Prec@(1,5) (86.0%, 99.3%)
03/10 02:15:48 PM | Valid: [49/50] Step 100/390 Loss 0.437 Prec@(1,5) (86.5%, 99.4%)
03/10 02:15:56 PM | Valid: [49/50] Step 150/390 Loss 0.428 Prec@(1,5) (86.7%, 99.4%)
03/10 02:16:04 PM | Valid: [49/50] Step 200/390 Loss 0.430 Prec@(1,5) (86.6%, 99.4%)
03/10 02:16:12 PM | Valid: [49/50] Step 250/390 Loss 0.427 Prec@(1,5) (86.8%, 99.4%)
03/10 02:16:20 PM | Valid: [49/50] Step 300/390 Loss 0.431 Prec@(1,5) (86.7%, 99.4%)
03/10 02:16:28 PM | Valid: [49/50] Step 350/390 Loss 0.435 Prec@(1,5) (86.5%, 99.4%)
03/10 02:16:35 PM | Valid: [49/50] Step 390/390 Loss 0.436 Prec@(1,5) (86.4%, 99.4%)
03/10 02:16:35 PM | Valid: [49/50] Final Prec@1 86.4120%
```

```bash
03/10 02:34:08 PM | Final best Prec@1 = 86.4120%
03/10 02:34:08 PM | Best Genotype = Genotype(
	normal=[[('sep_conv_3x3', 0), ('dil_conv_3x3', 1)], 
					[('sep_conv_5x5', 1), ('sep_conv_3x3', 0)], 
					[('skip_connect', 1), ('dil_conv_3x3', 2)], 
					[('max_pool_3x3', 2), ('dil_conv_3x3', 0)]], 
	normal_concat=range(2, 6), 
	reduce=[[('dil_conv_3x3', 1), ('skip_connect', 0)], 
					[('dil_conv_3x3', 2), ('max_pool_3x3', 0)], 
					[('avg_pool_3x3', 1), ('skip_connect', 2)], 
					[('max_pool_3x3', 0), ('skip_connect', 2)]], 
	reduce_concat=range(2, 6))
```

**Full training**

```bash
# Standard DARTS approach
python augment.py --name cifar10 --dataset cifar10 --genotype "Genotype(
	normal=[[('sep_conv_3x3', 0), ('dil_conv_3x3', 1)], 
          [('sep_conv_5x5', 1), ('sep_conv_3x3', 0)], 
          [('skip_connect', 1), ('dil_conv_3x3', 2)], 
          [('max_pool_3x3', 2), ('dil_conv_3x3', 0)]], 
	normal_concat=range(2, 6), 
	reduce=[[('dil_conv_3x3', 1), ('skip_connect', 0)], 
          [('dil_conv_3x3', 2), ('max_pool_3x3', 0)], 
          [('avg_pool_3x3', 1), ('skip_connect', 2)], 
          [('max_pool_3x3', 0), ('skip_connect', 2)]], 
	reduce_concat=range(2, 6)
)"
# Final best Prec@1 = 97.4200% | Valid: [591/600] Final Prec@1 97.4200%
```


```bash
# Try with cell connections obtained from EntMax
# take only alpha > 0.125 (bigger than uniform distribution of operations)
python augment.py --name cifar10 --dataset cifar10 --genotype "Genotype(
  normal=[[('sep_conv_3x3', 0)], 
          [('max_pool_3x3', 0), ('sep_conv_3x3', 0)], 
          [('skip_connect', 1), ('sep_conv_3x3', 1), ('dil_conv_3x3', 1)], 
          [('max_pool_3x3', 2), ('sep_conv_3x3', 2), ('dil_conv_5x5', 2)]], 
  normal_concat=range(2, 6), 
  reduce=[[('skip_connect', 0), ('sep_conv_3x3', 0), ('dil_conv_5x5', 0), ('skip_connect', 1), ('dil_conv_3x3', 1)], 
          [('max_pool_3x3', 0), ('skip_connect', 0), ('max_pool_3x3', 1), ('avg_pool_3x3', 1), ('sep_conv_5x5', 2), ('dil_conv_3x3', 2)], 
          [('sep_conv_3x3', 0), ('sep_conv_5x5', 0), ('dil_conv_5x5', 0), ('avg_pool_3x3', 1), ('dil_conv_5x5', 1), ('skip_connect', 2), ('skip_connect', 3), ('sep_conv_5x5', 3)], 
          [('max_pool_3x3', 0), ('avg_pool_3x3', 0), ('max_pool_3x3', 1), ('skip_connect', 1), ('dil_conv_5x5', 1), ('skip_connect', 2), ('skip_connect', 4), ('dil_conv_3x3', 4)]], 
  reduce_concat=range(2, 6)
)"

# Final best Prec@1 = In Progress...
```





### EntmaxBisect(alpha=6)

In Progress...