#### Project setup

Github repo: https://github.com/MartinXPN/EPE-DARTS

TODO for the code: Move everything to pytorch lightning - currently the code is somewhat okay but can be written in a more neat way (can be improved by using pytorch lightning)



#### Currently running experiments

* DARTS search with the best mean alpha initialization from Softmax DARTS
* DARTS search with the best mean alpha initialization from Entmax(4) DARTS



#### Experiments to run

* Take the extracted alphas for each epoch from the currently running experiments and make sure the graphs for DARTS+ work and see when will the early stopping take place
* Run CIFAR full training with the early-stopped alpha-connections



#### EPE-NAS score images

For each node-connection weight configuration (alphas) we've evaluated that architecture for 20 times by sampling different random network weight initializations and random samples from the dataset. 

The upper graph represents the mean values for those 20 runs.

The lower graph represents the box plot for each of those alpha-configurations.

|        Cifar-100 random alpha initialization ~N(0, 1)        |           Cifar-100 pso[0, 1] alpha initialization           |
| :----------------------------------------------------------: | :----------------------------------------------------------: |
| ![](https://imgur.com/Zcsdpvr.png) | ![](https://imgur.com/0NQkkQw.png) |


| Cifar-100 random alpha initialization ~N(0, 1) with EntMax(alpha=4) | Cifar-100 pso[0, 1] alpha initialization  with EntMax(alpha=4) |
| :----------------------------------------------------------: | :----------------------------------------------------------: |
| ![](https://imgur.com/2YFzoJd.png) | ![](https://imgur.com/WbshONz.png) |


Red line: Maximum score up to that point

Blue dots: Mean scores obtained while searching (each one for each alpha-configuration)

Bottom box plots - 20 iterations per each cell-connection weight configuration





* Alpha analysis

* Try to see if alphas change in the initial stage - if they don't then don't use a warmup stage
* 

