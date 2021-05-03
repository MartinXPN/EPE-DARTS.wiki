#### Resources

* [DARTS- paper](https://openreview.net/pdf?id=KLH36ELmwIB)
* [DARTS- source code](https://github.com/Meituan-AutoML/DARTS-)
* [DARTS+ paper](https://arxiv.org/pdf/1909.06035v2.pdf)
* [NAS-Bench 201 paper](https://arxiv.org/pdf/2001.00326.pdf)
* [pyswarms repo](https://github.com/ljvmiranda921/pyswarms) vs [pyswarm repo](https://github.com/tisimst/pyswarm)



#### Suggestion

Use DARTS- source code as they have a comprehensive benchmarks code for both DARTS search space and NAS-bench 201. So, we'll get rid of re-implementing a lot of stuff from scratch.



#### Plan

* Run the DARTS- on CIFAR-100 and reproduce their results
* Create a repo with the code from DARTS- and EPE-NAS
* Implement the early stopping criterion suggested by DARTS+
* Run EPE-NAS with PSO initialization
* Warmup without changing alphas for 1-2 epochs
* Search DARTS - RankingDoesntChange(patience=2)



#### Things unclear

* How does DARTS+ stopping criterion work? Is it if  **any** of the ranking of alpha-connections between nodes doesn't change for 10 epochs - then stop the training?

    It is not clear from the paper but it make sense that it is "any" of the rankings (if the ranking for the options between nodes changes, than this would already correspond to a different final architecture)

* Would it make sense to also use the auxiliary skip connection introduced by DARTS- along with the stopping criterion of DARTS+? The weight of the skip connection decays linearly - so maybe it won't be that intuitive.

    It makes things a bit more complicated. I would suggest probably not to use the skip-connection.

* `pyswarm` repo hasn't been updated for the last 6 years. Should we consider the `pyswarms` alternative instead? I'm not sure if they do exactly the same thing.

    I don't know any other alternative. That pyswarn seems simple enough, and I guess we don't want to use any fancy optimization tricks associated to these types of methods (the idea is just to see if we can do better than random search, in terms of finding the optimum in a smaller number of steps). Your plots also seem to be quite interesting, and they seem to show that with a normal distribution we can get the optimal value in less than 400 evaluations of random search. Maybe we can bring this further down.



#### EPE-NAS score images

|  Cifar-10 alphas are initialized from a normal distribution  | Cifar-10 alphas are initialized from a uniform[0; 1) distribution | Cifar-100 alphas are initialized from a normal distrubution  |
| :----------------------------------------------------------: | :----------------------------------------------------------: | :----------------------------------------------------------: |
| ![](https://imgur.com/ngJ2IeV.png) | ![](https://imgur.com/TW5D5Pu.png) | ![](https://imgur.com/Wvnrp45.png) |

Red line: Maximum score up to that point

Blue dots: All the scores obtained while searching randomly

