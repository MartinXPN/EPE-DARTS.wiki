#### Differences between Nas-Bench 201 and DARTS

* NAS bench 201 - nesterov ||  DARTS - no nesterov

* NAS bench 201 - weight_decay=0.0005 || DARTS - weight_decay=3e-4

* NAS bench 201 - search space is: (ReLU ⮕ Conv ⮕ BN: same as DARTS)

    ```python
    'none'          # [+] zero
    'skip_connect', # [+] identity
    'conv_1x1',     # [-]
    'conv_3x3',     # [-]
    'avg_pool_3x3'  # [+]
    ```

    DARTS search space is:

    ```python
    'max_pool_3x3', # [-]
    'avg_pool_3x3', # [+]
    'skip_connect', # [+] identity
    'sep_conv_3x3', # [-]
    'sep_conv_5x5',	# [-]
    'dil_conv_3x3', # [-]
    'dil_conv_5x5', # [-]
    'none'          # [+] zero
    ```

* NAS bench 201 - 4 nodes || DARTS - 7 nodes in a cell

* NAS bench 201 - rely on alphas to choose connections || DARTS - choses 2 connections for each node



#### Experiments

0. **So far the best performance:** was recorded with `EntMax(alpha=4)` and just picking 2 connections per node as reported in DARTS paper (`97.4200%`). Picking connections relying on EntMax decreases the performance as the number of operations are too many resulting in `97.1300% Prec@1` score.

    Increaseing `EntMax(alpha=8)` improves the performance when relying on only connections a bit but worsens the performance when choosing with vanilla DARTS approach (2 connections per node). 2 connections - `96.9100% Prec@1`. All nonzero connections - `97.2700% Prec@1`.

1. **Entmax(alpha=1...4):** Setting EntMax(alpha=) to a high value from the beginning made the node connections very sparse right from the beginning. To overcome that we gradually increase alpha to the highest value. We use a warmup stage to let the network learn the weights (with softmax on node connection weights) for 20 epochs and afterwards linearly increase the EntMax alpha from 1 to 4 (epochs 21...50).

2. **EPE-NAS initialization and DARTS full training:** To explore new architectures we initialize cell connection weights with EPE-NAS and then perform full training as in DARTS. We try 500 different random node connections and "predict" the performance with EPE-NAS and pick the top2 to perform the full-training. So, the architecture search is basically done with EPE-NAS and afterwards the netwrok with the highest score is trained. The cell connection weights are set to either 1 or 0 with probability `p`.

    ```python
    n_ops = the number of operations (conv3x3, conv5x5...)
    i = the number of the current node (2...7)
    
    p = 2 / ((i + 2) * n_ops)
    normal = np.random.choice([0, 1], size=(i + 2, n_ops), p=[1 - p, p])
    reduce = np.random.choice([0, 1], size=(i + 2, n_ops), p=[1 - p, p])
    normal = np.array(normal, dtype='float32')
    reduce = np.array(reduce, dtype='float32')
    
    self.alpha_normal.append(nn.Parameter(torch.from_numpy(normal)))
    self.alpha_reduce.append(nn.Parameter(torch.from_numpy(reduce)))
    ```

3. **EPE-NAS initialization and Vanilla DARTS fine-tuning:** Initialize node connection weights with EPE-NAS and do both search and full-train phase with vanilla DARTS. I think there is a problem over here. The weights are initialized in a way they are too close to each other ~N(0, 1). Therefore, EPE-NAS initialization doesn't help too much:

    ```python
    for i in range(n_nodes):
      self.alpha_normal.append(nn.Parameter(1e-3*torch.randn(i+2, n_ops)))
      self.alpha_reduce.append(nn.Parameter(1e-3*torch.randn(i+2, n_ops)))
    ```

    At the beginning of the search, all the weights are around 0.125

4. **EPE-NAS initialization and EntMax(1...4) DARTS fine-tuning:** The same initialization problem is present here as well.



#### Results summary

1. **Entmax(alpha=1...4)**:

    Final best Prec@1 = In progress running on `intel14v2 tmux -t 0`

    But there is a problem here. Most of the connections converge to being zero-connect. So all the activations are just multiplied by 0 which is equivalent to not having any connection between nodes.

2.  **EPE-NAS initialization and full training:**

    ```python
    Genotype(
        normal=[[('max_pool_3x3', 0)], 
                [('max_pool_3x3', 0)], 
                [('dil_conv_5x5', 1), ('dil_conv_5x5', 2)], 
                [('none', 0)]], 
        normal_concat=range(2, 6), 
        reduce=[[('max_pool_3x3', 0), ('skip_connect', 0), ('sep_conv_3x3', 0)], 
                [('sep_conv_3x3', 0), ('sep_conv_5x5', 2)], 
                [('skip_connect', 0), ('avg_pool_3x3', 1)], 
                [('avg_pool_3x3', 3)]], 
        reduce_concat=range(2, 6))
    ```

    Final best Prec@1 = 96.2000%
    
3. **EPE-NAS initialization and Vanilla DARTS fine-tuning:**

    Final best Prec@1 = In progress running on `intel14v2 -t 1`

4. **EPE-NAS initialization and EntMax(1...4) DARTS fine-tuning:** 

    Final best Prec@1 = In progress running on YerevaNN c9 server



#### Interesting ideas from papers

* Neural Architecture Search with Random Labels [arxiv](https://arxiv.org/abs/2101.11834): Search phase is done with random labels and the parts of the networks that were changed the most are kept. (Some part uses evolutionary algorithm)

