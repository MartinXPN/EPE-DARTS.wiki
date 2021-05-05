# TODO
* Train DARTS supernet
* Select sparse architecture based on EPE-NAS score
    * Fix alphas to be a uniform distribution and not train it at all
    * Let alphas to be trained as in vanilla DARTS


### Running on shallow darts network (on `intel14v1 tmux -t 0`)
```bash
python epe_architect.py \
          --darts_model_path "experiments/2021-04-27T06:54:56_baseline-darts-search-cifar100/models/model-epoch=48-valid_top1=0.63.ckpt" \
          --dataset cifar100 \
          --hparams_file "experiments/2021-04-27T06:54:56_baseline-darts-search-cifar100/logs/baseline-darts-search-cifar100/version_0/hparams.yaml"
```
```python
# TODO
```

### Running on deep nas-bench-201 network (on `c9 tmux -t 0`)
```bash
python epe_architect.py \
          --darts_model_path "experiments/2021-04-28T11:35:55_nas-bench-softmax-search-deep-cifar100/models/model-epoch=47-valid_top1=0.62.ckpt" \
          --dataset cifar100 \
          --hparams_file "experiments/2021-04-28T11:35:55_nas-bench-softmax-search-deep-cifar100/logs/nas-bench-softmax-search-deep-cifar100/version_0/hparams.yaml"
```
```python
Genotype(normal=[[('avg_pool_3x3', 1)], [], [('nor_conv_3x3', 1)], [('nor_conv_1x1', 4)]], normal_concat=range(2, 6), reduce=[[], [('nor_conv_3x3', 1)], [], [('skip_connect', 1), ('nor_conv_1x1', 4)]], reduce_concat=range(2, 6)) 	 45.65219724158477
Genotype(normal=[[('nor_conv_3x3', 1)], [('avg_pool_3x3', 2)], [('nor_conv_1x1', 2)], []], normal_concat=range(2, 6), reduce=[[], [('nor_conv_3x3', 1), ('nor_conv_1x1', 2)], [('skip_connect', 2)], []], reduce_concat=range(2, 6)) 	 45.610114971149315
Genotype(normal=[[('skip_connect', 0), ('nor_conv_1x1', 1)], [('nor_conv_1x1', 0), ('skip_connect', 2)], [('nor_conv_3x3', 0), ('nor_conv_1x1', 1)], [('avg_pool_3x3', 2)]], normal_concat=range(2, 6), reduce=[[('skip_connect', 0), ('skip_connect', 1)], [('skip_connect', 0), ('avg_pool_3x3', 1), ('nor_conv_1x1', 2)], [('nor_conv_3x3', 1), ('skip_connect', 3)], [('nor_conv_1x1', 2)]], reduce_concat=range(2, 6)) 	 45.40622699662472
Genotype(normal=[[], [('nor_conv_1x1', 0)], [('nor_conv_1x1', 1)], [('nor_conv_3x3', 0), ('nor_conv_1x1', 3), ('nor_conv_3x3', 4)]], normal_concat=range(2, 6), reduce=[[('nor_conv_1x1', 0), ('avg_pool_3x3', 1)], [('avg_pool_3x3', 0), ('nor_conv_3x3', 1)], [('nor_conv_3x3', 2)], [('nor_conv_1x1', 0)]], reduce_concat=range(2, 6)) 	 45.345352654478276
Genotype(normal=[[], [('nor_conv_3x3', 0)], [('avg_pool_3x3', 1), ('avg_pool_3x3', 3)], [('avg_pool_3x3', 1), ('avg_pool_3x3', 4)]], normal_concat=range(2, 6), reduce=[[('avg_pool_3x3', 0), ('nor_conv_3x3', 1)], [('nor_conv_1x1', 0), ('skip_connect', 2)], [('nor_conv_3x3', 3)], [('avg_pool_3x3', 3)]], reduce_concat=range(2, 6)) 	 44.58729540340823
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
```
