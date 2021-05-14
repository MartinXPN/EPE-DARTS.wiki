# Run many experiments to make sure the results are consistent

Run 20 experiments per each config:
* Run only DARTS + full train
* Run only EPE-NAS + full train
* Run DARTS + EPE-NAS + full train

### DARTS search (20 epochs instead of 50):
```shell
`# On c9 tmux -t 0`        && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed0 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 0 --epochs 20 --alpha_lr 0.0008
`# On c9 tmux -t 1`        && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed1 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 1 --epochs 20 --alpha_lr 0.0008
`# On intel14v1 tmux -t 0` && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed2 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 2 --epochs 20 --alpha_lr 0.0008
`# On intel14v1 tmux -t 1` && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed3 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 3 --epochs 20 --alpha_lr 0.0008
`# On intel14v2 tmux -t 0` && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed4 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 4 --epochs 20 --alpha_lr 0.0008
`# On intel14v2 tmux -t 1` && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed5 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 5 --epochs 20 --alpha_lr 0.0008
`# On intel14v1 tmux -t 0` && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed6 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 6 --epochs 20 --alpha_lr 0.0008
`# On intel14v1 tmux -t 1` && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed7 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 7 --epochs 20 --alpha_lr 0.0008
`# On c9 tmux -t 0`        && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed8 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 8 --epochs 20 --alpha_lr 0.0008
`# On c9 tmux -t 1`        && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed9 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 9 --epochs 20 --alpha_lr 0.0008
`# On intel14v2 tmux -t 0` && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed10 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 10 --epochs 20 --alpha_lr 0.0008
`# On intel14v2 tmux -t 1` && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed11 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 11 --epochs 20 --alpha_lr 0.0008
`# On intel14v1 tmux -t 0` && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed12 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 12 --epochs 20 --alpha_lr 0.0008
`# On intel14v1 tmux -t 1` && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed13 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 13 --epochs 20 --alpha_lr 0.0008
`# On intel14v2 tmux -t 0` && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed14 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 14 --epochs 20 --alpha_lr 0.0008
`# On intel14v2 tmux -t 1` && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed15 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 15 --epochs 20 --alpha_lr 0.0008
`# On c9 tmux -t 0`        && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed16 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 16 --epochs 20 --alpha_lr 0.0008
`# On c9 tmux -t 1`        && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed17 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 17 --epochs 20 --alpha_lr 0.0008

`# On intel14v1 tmux -t 0` && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed18 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 18 --epochs 20 --alpha_lr 0.0008
`# On intel14v1 tmux -t 1` && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed19 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 19 --epochs 20 --alpha_lr 0.0008
`# On intel14v2 tmux -t 0` && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed20 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 20 --epochs 20 --alpha_lr 0.0008
`# On intel14v2 tmux -t 1` && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed21 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 21 --epochs 20 --alpha_lr 0.0008
`# On c9 tmux -t 0`        && CUDA_VISIBLE_DEVICES=0 python search.py --name baseline-darts-search-cifar100-seed22 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 22 --epochs 20 --alpha_lr 0.0008
`# On c9 tmux -t 1`        && CUDA_VISIBLE_DEVICES=1 python search.py --name baseline-darts-search-cifar100-seed23 --dataset cifar100 --search_space darts --sparsity 1 --batch_size 42 --workers 4 --seed 23 --epochs 20 --alpha_lr 0.0008
```