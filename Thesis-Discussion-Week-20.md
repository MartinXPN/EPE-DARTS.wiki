# Literature review and penalizing "none" connections

## Literature:
* [GOLD-NAS](https://arxiv.org/pdf/2007.03331.pdf)
   * They broaden the search space to have a more flexible final architecture
      * All the nodes can have arbitrarily many predecessors (not just 2 as in DARTS)
      * All the edges can have arbitrarily many operations - summed up together (not just 1 as in DARTS)
      * All the cells are independent (not only "normal" and "reduction" as in DARTS)
   * Softmax is changed to sigmoid (makes sense as an edge can have many operations)
   * They only use "sep-conv3x3" and "skip-connect" operations using GPU memory as an excuse (I think it's not fair)
   * They use different training sets, and different optimizers with different learning rates to optimize Ws and Alphas but don't use bi-level optimization.
   * They claim that one-level optimization can be stabilized by either using a large dataset or using augmentations.
   * They prune the worst operations after each epoch based on the expected FLOPS.

* [Single-level Optimization For Differential Architecture Search](https://arxiv.org/pdf/2012.11337.pdf)
   * They point out that bi-level causes the non-learnable parameters to take over the learnable ones
   * Softmax with a bad learning rate makes that problem worse
   * They use single-level optimization (update "alpha" and "w" on the same batch) with sigmoid instead of softmax
   * Experiments are conducted on Nas-Bench-201
   * This is the first paper I'm seeing that shows the accurate graph of alpha connections for different nodes!
   * Decrease the learning rate if there are too many "none" operations
   * The search procedure follows [PDARTS](https://openaccess.thecvf.com/content_ECCV_2018/papers/Chenxi_Liu_Progressive_Neural_Architecture_ECCV_2018_paper.pdf) (seems like the citation is wrong???)
   * Table2 seems to show that softmax actually performs on the same level as sigmoid but is more sensitive to the learning rate



## Experiments:
* Penalize none=0.1 softmax: https://wandb.ai/martin97/pruning/runs/321tdobj
* Penalize none=0.1 sigmoid: https://wandb.ai/martin97/pruning/runs/26zt153w
* Penalize none=0.01 softmax: https://wandb.ai/martin97/pruning/runs/2kmnufy5
* Penalize none=0.01 sigmoid: https://wandb.ai/martin97/pruning/runs/9ofjh9t2
* Penalize none=0.001 softmax: https://wandb.ai/martin97/pruning/runs/qu8wspdq
* Penalize none=0.001 sigmoid: https://wandb.ai/martin97/pruning/runs/36jwp4ga



## Experiments to try
- [ ] Set penalty to SUM[ none - mean(others) ]
- [ ] Set penalty to different values including being too big
- [ ] Implement single level optimization
