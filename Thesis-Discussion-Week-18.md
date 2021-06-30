# DARTS Pruning
The experiments done during the last week revealed very interesting findings regarding the effect of skip-connections, none-connections, and the DARTS search phase in general.

The current implementation of pruning is done with masking (i.e. we set the weights of the operations that are masked to 0). It's not the most efficient way of implementing it but is very easy to test out. If we find the experiments useful, we can considerably optimize this approach.


## Literature

* [Fair DARTS: Eliminating Unfair Advantages in Differentiable Architecture Search](https://arxiv.org/abs/1911.12126)
   * This paper outlines all the problems in DARTS and the following approaches (like DARTS+, etc).
   * It points out the problem with softmax which leads to exclusive competition among operations (which I think is logical actually, because we want to select the "best" operation per node pair in the end)
   * They propose to use a sigmoid activation instead of a softmax and design a special loss function that guides the weights of the operations to be either 0 or 1.
   * They achieve SOTA on CIFAR and ImageNet.

* [Prune and Replace NAS](https://arxiv.org/abs/1906.07528)
   * Prune bad candidates and replace them with new ones
   * Grace epochs are used (where the architecture weights are frozen) to enable difficult operations to learn.
   * They introduce morphisms for operations:
      * Expanding the kernel size by initially padding it with 0
      * Increase channel count - by initially setting the weights to 0
      * Inserting new layers with nonlinearities
      * Decreasing the kernel by only keeping the central part
      * Increasing/Decreasing the dilation size
   * They artificially keep at least one convolution per edge so that the morphing stage can perform operations.
   * They use 100 epochs in total to get the final network.
   * In Fig. 2 they provide all the details of the network while training.


* [ASAP: Architecture Search, Anneal and Prune](http://proceedings.mlr.press/v108/noy20a/noy20a.pdf)
   * Related work for DARTS with pruning - XNAS (Nayman et al., 2019) suggested a ’Wipeout’ mechanism for dynamic pruning of network connections with relatively poor performance, leading to faster and improved convergence.
   * They propose a combination of annealing schedule and pruning policy, which guarantees that the pruning will not affect the quality of the final cell.
   * They use softmax with temperature for alpha connections and design an annealing scheduler for the temperature.
   * They update ONLY the network weights (Ws) for several "grace" epochs.
   * After the "grace" epochs, the alpha connections are updated as well and the softmax temperature changes according to the scheduler.
   * A connection is pruned if it's below a threshold (which changes with time).
   * The search stops when all the node pairs have a single connection operation left.
   * They propose a theorem that shows that with proper annealing and thresholding, the algorithm has a high likelihood to prune only sub-optimal operations
   * Formulas for scheduling the pruning threshold and the softmax temperature:
<p float="left">
  <img src="https://i.imgur.com/ZJnkPfM.png" width="300" />
  <img src="https://i.imgur.com/Td3HZ2S.png" width="300" /> 
</p>

* [Stabilizing DARTS with Amended Gradient Estimation on Architectural Parameters](https://arxiv.org/pdf/1910.11831.pdf)
   * The authors point out several flows in DARTS. The first one being the wrong estimation of the bi-level optimization gradients, and the second one being the big gap between the hyperparameters of search and the full-training phase.
   * They propose a new formula for estimating the second-order gradient (without omitting the inverse of the Hessian matrix).
   * With this new way of estimating the gradients for alphas, the network reaches stability and does not converge to having "none" connections dominating all over the network.
   * They also do ablation studies to demonstrate the effectiveness of keeping the hyperparameters (like network depth, dropout, etc) the same as in the full-training phase.
   * They show that all the approaches including DARTS, PC-DARTS, P-DARTS, etc converge to having all skip-connections and "none" operations dominating the final architecture. This coincides with the statements in DARTS- and DARTS+ that vanilla DARTS converges to degenerate architectures without early stopping.


## Experiments
* Pruning on the DARTS search space (8 cells): https://wandb.ai/martin97/pruning/runs/1d4r2iuy
   * We run the DARTS search phase for 95 epochs and remove one connection with the lowest weight from each cell on each iteration.
   * From the charts in "wandb", we can see that all the connections converge to being "none" i.e. zero-connect.
   * That can be partially attributed to zero-connect weights not being changed much during training while others decrease in value and after the softmax "none" connections get bigger and bigger.
   * More analysis needs to be done to understand the effect of "none" connections and why they dominate (even in the vanilla DARTS without pruning)

* Pruning on NAS-Bench-201 space (17 cells): https://wandb.ai/martin97/pruning/runs/3ffva05x
   * We run the DARTS search phase for 50 epochs and remove one connection with the lowest weight from each cell on each iteration.
   * From the charts in "wandb", we can see that we solve the problem of exploding skip-connections in deep DARTS networks. Yet, there are still many "none" connections
   * The effect of pruning on skip-connections in deep DARTS networks is very promising and can lead to interesting results. We need to analyze what exactly causes the "none" connections and decide on the best way of selecting the final architecture.

* Pruning on DARTS space (8 cells) without "none" connections: https://wandb.ai/martin97/pruning/runs/1cg7cud7
   * We run the DARTS search phase for 84 epochs and remove one connection with the lowest weight from each cell on each iteration.
   * Without the "none" connections, the final structure of cells has a pretty diverse number of operations.
   * Fair DARTS actually omits "none" connections in their analysis. Yet, I think that's not completely fair with respect to DARTS and other methods, as the actual search space has the "none" connection in the list of operations itself.

* Pruning on NAS-Bench-201 space (17 cells) without "none" connections: https://wandb.ai/martin97/pruning/runs/c46cqz2r
   * We run the DARTS search phase for 42 epochs and remove one connection with the lowest weight from each cell on each iteration.
   * The results are similar to those obtained in DARTS search-space pruning without "none" connections. Both of the architectures don't have the issue of too many skip-connections.

* Pruning on DARTS space (8 cells) with sigmoid activation: https://wandb.ai/martin97/pruning/runs/sg0nfgey
   * We run the DARTS search phase for 98 epochs and remove one connection with the lowest weight from each cell on each iteration.
   * There are very interesting insights regarding the "none" connection, which actually does not change much during the training. This can lead to pretty deep insights which can help in future experiments.
   * The pruning procedure when combined with sigmoid leads to a very interesting pattern of weights being removed from the cell. Please have a look at the graphs - especially the ones showing the alphas being changed.
