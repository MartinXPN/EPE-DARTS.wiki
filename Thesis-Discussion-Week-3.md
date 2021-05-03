Several interesting paper short summaries are listed below.

**Experiments**:

* Default DARTS goes up to 64 batch size on 12GB GPU (on CIFAR-10)
* SparseMax seems to perform a bit better than Softmax (overfits less on train and has better precision@1 on validation) - even though the experiments are not completely fair because vanilla DARTS was run with batch size 64, while the experiment with SparseMax was run with batch size of 40 (different GPUs).
* U-Net - As each cell in DARTS gets 2 inputs from the previous 2 cells, we can set the 2 inputs of the encoder to be from the previous two cells of the encoder, while for the decoder, we can the 2 inputs to be from the previous cell in the decoder and the corresponding cell in the encoder => no memory overhead on the connections part. The only overhead would be the size of the model as it gets deeper (encoder + decoder).



**Ideas to try**

* Rely on SparseMax to get the optimal number of paths instead of fixing it to 2
* Create a U-Net like architecture with DARTS that connects 2 decoder inputs to the  corresponding cell in the encoder and the previous cell in the decoder
* Warmup stage for training alphas - start training alphas if the validation loss does not improve for N (2 for example) epochs.
* Early stopping for DARTS - if the ranking of alphas does not change for several epochs => stop (this can be eliviated if we decide to use something like P-DARTS).







#### P-DARTS

Progressive cell complication while training. At first the model only trains on small amount of cells, then gradually the number of cells increase => initial optimization is faster. Normal cell progression (reduction cells stay the same as the sizes don't change): 

* train: {5 ⮕ 11 ⮕ 17} 
* test ⮕ {20}

DARTS, on the other hand uses 8 cells to train and 20 cells to test



Differential search on Deep architecture tends to prefer skip-connections. 

They use *search space regularization* (adding operation-level dropout) to prevent that. So basically, they add a dropout on skip-connection operation and gradually decrease the dropout rate while training to make the skip-connection operation equally possible as others (it only harms when it's prefered at the beginning).

Finally, they also constrain the number of skip-connections to be M in the final architecture.

Seems like linear decreasing the learning rate and following a cosine rule is a widespread practice.



#### NASP: Efficient Neural Architecture Search via Proximal Iterations

Takes DARTS and uses *Proximal Algorithm* to choose best paths in the architecture. So, instead of propagating through all the paths, it only selects a single one from them and chooses that operation.

They use N=7 nodes in a cell (as DARTS) with 8 normal cells + 2 reduction cells (as DARTS). 

Search space: 7 operations = same as DARTS, 12 operations have more



#### MiLeNAS

Update w as in DARTS, but for updating alphas, also use Train loss
$$
\begin{align}
w &= w - \eta_w \nabla_w \mathcal{L}_{tr}(w, \alpha)
\\
\alpha &= \alpha - \eta_\alpha(\nabla_\alpha \mathcal{L}_{tr}(w, \alpha) + \lambda\nabla_\alpha \mathcal{L}_{val}(w, \alpha)) 
\end{align}
$$
Use early stopping: if current size of the model < expected size => break

Instead of SoftMax, they use Gumbel-Softmax = Softmax(a + u, temperature=t), where u is iid from Gumbel(0, 1).





#### Semantic Segmentation of Remote-Sensing Imagery Using Heterogeneous Big Data: International Society for Photogrammetry and Remote Sensing Potsdam and Cityscape Datasets

Uses a U-Net architecture with a shared encoder + 2 decoders separately for cityscapes and Potsdam. 

Analysis how to combine these two datasets while training and evaluation.

Potsdam - 6000 × 6000 × 4 was divided into smaller samples of 256 × 256. 1600 train, 400 valid, 150 test. Loss weight = 0.8

Cityscapes labels were not touched. Loss weight = 0.2




#### EPE-NAS

Estimate if the network will perform well. Score **untrained** networks as an indivator of their accuracy when trained. Networks are evaluatied using local linear operators at different data points. Linear map is computed with:
$$
\textrm{Jacobian } w_i = \frac{\partial f(x_i)}{\partial x_i}
$$
Jacobian matrix is calculated at different data points of batch X.

Covariance matrix of J and classes.