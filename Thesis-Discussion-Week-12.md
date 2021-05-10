# DARTS initialization, EPE-NAS architecture choice
* Train DARTS supernet
* Select sparse architecture based on EPE-NAS score
    * Let alphas be trained as in vanilla DARTS
    * [TODO] Fix alphas to be a uniform distribution and not train it at all


### Running on shallow darts network (on `intel14v1 tmux -t 0`)
```bash
python epe_architect.py \
          --darts_model_path "experiments/2021-04-27T06:54:56_baseline-darts-search-cifar100/models/model-epoch=48-valid_top1=0.63.ckpt" \
          --dataset cifar100 \
          --hparams_file "experiments/2021-04-27T06:54:56_baseline-darts-search-cifar100/logs/baseline-darts-search-cifar100/version_0/hparams.yaml"
```
```python
50.17128048782622 	 Genotype(normal=[[('sep_conv_3x3', 0), ('dil_conv_5x5', 1)], [('sep_conv_5x5', 0), ('dil_conv_3x3', 1), ('sep_conv_3x3', 2)], [('dil_conv_5x5', 1), ('dil_conv_3x3', 3)], [('sep_conv_3x3', 0), ('max_pool_3x3', 3)]], normal_concat=range(2, 6), reduce=[[('sep_conv_3x3', 0), ('sep_conv_5x5', 1)], [('avg_pool_3x3', 1)], [('sep_conv_5x5', 1), ('sep_conv_3x3', 2), ('max_pool_3x3', 3)], [('sep_conv_3x3', 3), ('sep_conv_3x3', 4)]], reduce_concat=range(2, 6))
49.28399744326704 	 Genotype(normal=[[('sep_conv_5x5', 0), ('sep_conv_3x3', 1)], [('dil_conv_5x5', 0), ('sep_conv_3x3', 1)], [('avg_pool_3x3', 0), ('skip_connect', 2), ('sep_conv_5x5', 3)], [('sep_conv_3x3', 2), ('dil_conv_5x5', 4)]], normal_concat=range(2, 6), reduce=[[('dil_conv_5x5', 0), ('sep_conv_5x5', 1)], [('sep_conv_3x3', 0), ('skip_connect', 1), ('sep_conv_5x5', 2)], [('sep_conv_3x3', 1), ('max_pool_3x3', 2), ('avg_pool_3x3', 3)], [('dil_conv_5x5', 2), ('dil_conv_5x5', 4)]], reduce_concat=range(2, 6))
48.739695989486925 	 Genotype(normal=[[('avg_pool_3x3', 1)], [], [], [('avg_pool_3x3', 2), ('avg_pool_3x3', 3), ('sep_conv_5x5', 4)]], normal_concat=range(2, 6), reduce=[[('sep_conv_3x3', 0), ('dil_conv_3x3', 1)], [('dil_conv_3x3', 0), ('sep_conv_3x3', 1)], [('sep_conv_3x3', 3)], [('sep_conv_3x3', 0), ('sep_conv_5x5', 1)]], reduce_concat=range(2, 6))
48.553535582912524 	 Genotype(normal=[[('dil_conv_3x3', 1)], [('sep_conv_3x3', 0), ('dil_conv_3x3', 2)], [('sep_conv_5x5', 0), ('sep_conv_5x5', 3)], [('max_pool_3x3', 4)]], normal_concat=range(2, 6), reduce=[[('dil_conv_5x5', 1)], [('sep_conv_5x5', 1), ('sep_conv_3x3', 2)], [], [('sep_conv_3x3', 0), ('avg_pool_3x3', 1), ('skip_connect', 3)]], reduce_concat=range(2, 6))
47.816748106099716 	 Genotype(normal=[[('sep_conv_5x5', 0), ('avg_pool_3x3', 1)], [('dil_conv_5x5', 1), ('sep_conv_3x3', 2)], [('dil_conv_5x5', 0), ('skip_connect', 1), ('avg_pool_3x3', 3)], []], normal_concat=range(2, 6), reduce=[[('dil_conv_5x5', 0), ('sep_conv_5x5', 1)], [('avg_pool_3x3', 1)], [('dil_conv_3x3', 0), ('max_pool_3x3', 1), ('dil_conv_3x3', 2), ('skip_connect', 3)], [('sep_conv_3x3', 0), ('dil_conv_5x5', 1)]], reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name epe-postinit-darts-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('sep_conv_3x3', 0), ('dil_conv_5x5', 1)], 
			[('sep_conv_5x5', 0), ('dil_conv_3x3', 1), ('sep_conv_3x3', 2)], 
			[('dil_conv_5x5', 1), ('dil_conv_3x3', 3)], 
			[('sep_conv_3x3', 0), ('max_pool_3x3', 3)]], 
	normal_concat=range(2, 6), 
	reduce=[[('sep_conv_3x3', 0), ('sep_conv_5x5', 1)], 
			[('avg_pool_3x3', 1)], 
			[('sep_conv_5x5', 1), ('sep_conv_3x3', 2), ('max_pool_3x3', 3)], 
			[('sep_conv_3x3', 3), ('sep_conv_3x3', 4)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.83140 (epoch 564)
```


### Running on deep nas-bench-201 network (on `c9 tmux -t 0`)
```bash
python epe_architect.py \
          --darts_model_path "experiments/2021-04-28T11:35:55_nas-bench-softmax-search-deep-cifar100/models/model-epoch=47-valid_top1=0.62.ckpt" \
          --dataset cifar100 \
          --hparams_file "experiments/2021-04-28T11:35:55_nas-bench-softmax-search-deep-cifar100/logs/nas-bench-softmax-search-deep-cifar100/version_0/hparams.yaml"
```
```python
50.42912774853279 	 Genotype(normal=[[('nor_conv_1x1', 0)], [('nor_conv_1x1', 0), ('nor_conv_1x1', 1), ('nor_conv_1x1', 2)], [('nor_conv_3x3', 1), ('nor_conv_1x1', 2)], [('skip_connect', 0), ('nor_conv_1x1', 1)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0)], [('nor_conv_3x3', 0)], [('nor_conv_1x1', 0)], [('skip_connect', 2), ('nor_conv_3x3', 3)]], reduce_concat=range(2, 6))
47.823152713116045 	 Genotype(normal=[[('skip_connect', 0)], [('nor_conv_1x1', 0), ('nor_conv_1x1', 2)], [('avg_pool_3x3', 0)], [('avg_pool_3x3', 0), ('skip_connect', 1), ('avg_pool_3x3', 2), ('skip_connect', 3), ('nor_conv_1x1', 4)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 1)], [], [('nor_conv_3x3', 3)], [('avg_pool_3x3', 1), ('avg_pool_3x3', 4)]], reduce_concat=range(2, 6))
46.47677120949237 	 Genotype(normal=[[('avg_pool_3x3', 0), ('skip_connect', 1)], [('nor_conv_3x3', 0), ('nor_conv_1x1', 2)], [('nor_conv_1x1', 0), ('avg_pool_3x3', 3)], [('nor_conv_1x1', 0), ('skip_connect', 1), ('nor_conv_3x3', 4)]], normal_concat=range(2, 6), reduce=[[('nor_conv_3x3', 1)], [('nor_conv_3x3', 0), ('avg_pool_3x3', 1)], [('nor_conv_3x3', 0)], [('nor_conv_3x3', 2), ('nor_conv_3x3', 3), ('nor_conv_3x3', 4)]], reduce_concat=range(2, 6))
44.87024500079609 	 Genotype(normal=[[('avg_pool_3x3', 1)], [('avg_pool_3x3', 0)], [('skip_connect', 0), ('avg_pool_3x3', 1), ('nor_conv_1x1', 3)], [('avg_pool_3x3', 0), ('skip_connect', 1), ('skip_connect', 3)]], normal_concat=range(2, 6), reduce=[[('nor_conv_3x3', 0)], [('nor_conv_3x3', 0), ('nor_conv_1x1', 1), ('avg_pool_3x3', 2)], [('skip_connect', 0), ('nor_conv_3x3', 1), ('nor_conv_3x3', 2)], [('nor_conv_1x1', 0), ('nor_conv_3x3', 4)]], reduce_concat=range(2, 6))
44.63875903670272 	 Genotype(normal=[[('skip_connect', 0), ('nor_conv_1x1', 1)], [('avg_pool_3x3', 2)], [('nor_conv_1x1', 0), ('nor_conv_3x3', 2), ('nor_conv_1x1', 3)], [('skip_connect', 0), ('nor_conv_3x3', 1), ('avg_pool_3x3', 3)]], normal_concat=range(2, 6), reduce=[[('nor_conv_1x1', 0), ('nor_conv_1x1', 1)], [('nor_conv_3x3', 0), ('nor_conv_3x3', 1), ('nor_conv_1x1', 2)], [('nor_conv_3x3', 0)], [('nor_conv_3x3', 1), ('avg_pool_3x3', 2)]], reduce_concat=range(2, 6))
```
```bash
CUDA_VISIBLE_DEVICES=0 python augment.py --name epe-postinit-nas-bench-cifar100 --dataset cifar100 --genotype "Genotype(
	normal=[[('nor_conv_1x1', 0)], 
			[('nor_conv_1x1', 0), ('nor_conv_1x1', 1), ('nor_conv_1x1', 2)], 
			[('nor_conv_3x3', 1), ('nor_conv_1x1', 2)], 
			[('skip_connect', 0), ('nor_conv_1x1', 1)]], 
	normal_concat=range(2, 6), 
	reduce=[[('avg_pool_3x3', 0)], 
			[('nor_conv_3x3', 0)], 
			[('nor_conv_1x1', 0)], 
			[('skip_connect', 2), ('nor_conv_3x3', 3)]], 
	reduce_concat=range(2, 6))" --batch_size 64 --workers 4

---> Final Best Prec@1 = 0.83030
```
