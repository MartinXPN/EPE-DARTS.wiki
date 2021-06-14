# Proving that EPE-NAS scores do no correlate with the final test accuracy

The experiments seem to show that there is no correlation between the EPE-NAS score and the final Accuracy. Moreover, the correlation does not occur even when increasing the number of estimation batches:

![](https://i.imgur.com/xOQNYlD.png)

**My guess**:
I still think that the authors of EPE-NAS actually reported valid numbers. The problem is most probably the family of networks in DARTS being the same. What they did in EPE-NAS is take completely different architectures from the NAS Bench and evaluate those - so it was more of an architecture evaluation. While DARTS models are very similar in their structure and might lead to the same performance in terms of EPE-NAS scores.


# Background

**Problems with DARTS**

* In the furthest nodes of the cell, most of the connections converge to being "none" (zero-connect). The original DARTS paper says that they ignore "none" connections to be comparable to others. Yet, I think, the real reason they ignore "none" connections is simply because they'd get terrible results if they didn't as most of the connections would be just zero-connects.
* When making the network deep enough, most of the connections become skip-connects (as was demonstrated in Nas-Bench-201). The node connection weights alphas are shared across the network cells (there are 8 cells in DARTS and 17 cells in Nas-Bench-201). The network weights Ws learn good representations, and when the network is deep enough, it becomes very important to propagate the good representations to further layers. Which forces the cells to be littered with skip-connections. As during the DARTS search phase, all the connections are present (nothing gets pruned), all the operations still propagate some signal either way. That helps the model to not have a terrible performance at search time. Yet, when pruning all the weights and leaving only the top one per each connection, most of the connections are only skip-connects as for deep networks, representations learned at early stages are important to be propagated to further layers. That leads to the final architecture having mostly skip-connections and not learn anything.
* There is a big discrepancy between the search phase of DARTS and the final full training. The number of cells in the DARTS search phase is 8, while the final full training is done with 20 cells. P-DARTS tried to solve that by progressively adding layers during training. Yet, they also had a big problem of skip-connections and they solved it by a hack of adding a dropout on the skip-connection alphas.



**Problems with DARTS+**

Paper link: https://arxiv.org/pdf/1909.06035v2.pdf

I think we can easily show that this paper is actually bullshit. They try to demonstrate that early stopping helps to avoid having many skip-connections. They cherry-pick the graphs and demonstrate only the alphas that are convenient for them instead of showing all the alpha changes throughout all the epochs (like we do in our wandb graphs). They also most probably cherry-pick the runs that lead to good performance. I think we can show that their approach is unstable with respect to random initializations. I think they just display the results for "lucky" random initializations of alphas.



**Problems with DARTS-**

Paper link: https://openreview.net/pdf?id=KLH36ELmwIB

They add an auxiliary skip-connection and decay its weight throughout the training. For me, it's just a hack and does not actually solve the problem.



**Problems with EPE-NAS**

Paper link: https://arxiv.org/abs/2102.08099

They compute a score based on the Hessian matrix with respect to the input for each class (without training the network). If the score is bigger => the architecture has more potential to do better classification and distinguish the inputs better.

* It is very sensitive to random weight initialization
* It does not indicate if the architecture is good or not on different configurations of DARTS - probably due to the architecture family being the same.



**Problems with RETHINKING ARCHITECTURE SELECTION IN DIFFERENTIABLE NAS**

Paper link: https://openreview.net/pdf?id=PKubaeJkw3

They propose to randomly select 2 nodes, then select the connection for those nodes by selecting the one which drops the performance the most when removing it. After each selection, they fine-tune the network for 5 epochs.

* For each connection selection they need to re-train the network for another 5 epochs. That can take too long. If there are 5 nodes in a cell and each one is connected to all the previous ones, there are 14 different node pairs for a normal cell, and 14 different node pairs for a reduction cell.

Otherwise, the approach is perfect.



# Proposal

* We can follow the strategy of P-DARTS of gradual scaling of the architecture from 5 cells to 20 cells.
* We can prune the worst connections on the go and remove them after each epoch until we're left with only the best connections (something similar to RETHINKING ARCHITECTURE SELECTION IN DIFFERENTIABLE NAS but instead of keeping the best connection, we can remove the worst instead)
* We can experiment with having shared alphas
* We can experiment with non-shared alphas. When adding a layer (a new cell on top of a network), we use the connections from the previous one (copy-paste) and add some random connections as well (so that it doesn't get too constrained).
    * We prune the connections after each epoch.
    * The connections of the most initial cells get pruned less aggressively than the ones just added



**What does this solve**

* We solve the issue of having skip-connections as there won't be any signal propagating from other operations - so the network will have to select the most informative operations. If the weights are not shared - then the problem of skip-connections completely goes away.
* We solve the issue of a big gap between the search phase and the full-training phase of DARTS as the cells grow progressively.
* We can have as many connections per node as we want (based on the accuracy or based on the computational overhead we want to allow). We get rid of selecting the top-2 connections per node.



**Problems with this approach**

* It requires a pretty big re-writing/refactoring of the DARTS code.
* There is no guarantee, other than my intuition, that it will work.
* There is maybe a chance of overfitting on the validation set (overfitting of hyperparameters - in our case hyperparameters are alphas).

