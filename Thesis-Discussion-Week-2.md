### Datasets: https://drive.google.com/drive/folders/1h9d1062QNzpHIDPdNNYJRHfHR57l2zZO?usp=sharing

### Interesting ideas to try

1. Drop random edge in DARTS instead of Softmax (to see the difference)
3. Replace Softmax with [SparseMax](https://github.com/KrisKorrel/sparsemax-pytorch/blob/master/sparsemax.py)
4. Bayesian search of hyperparameters
5. Warmup stage - start training alphas if the validation loss does not improve for 2 epochs
6. New early stopping technique for DARTS - if the ranking of alphas does not change for several epochs => stop
7. Combine two datasets (cityscapes + Potsdam) to train a segmentation model like in https://www.mdpi.com/2220-9964/9/10/601


* DARTS: [pytorch implementation](https://github.com/quark0/darts)
* PC-DARTS: [pytorch implementation](https://github.com/yuhuixu1993/PC-DARTS)

### Encoder Normal Cell {Activation ⮕ Conv ⮕ BatchNorm}

* Activation functions: [ReLU](https://pytorch.org/docs/stable/generated/torch.nn.ReLU.html), [ELU](https://pytorch.org/docs/stable/generated/torch.nn.ELU.html), [PReLU](https://pytorch.org/docs/stable/generated/torch.nn.PReLU.html), [Swish](https://pytorch.org/docs/stable/generated/torch.nn.Hardswish.html)

* 3x3. or 5x5 convolutions: [pytorch implementation](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
* Dilated convolutions: [pytorch implementation](https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html)
* Depthwise separable convolutions: [pytorch implementation](https://github.com/yuhuixu1993/PC-DARTS/blob/b74702f86c70e330ce0db35762cfade9df026bb7/operations.py#L50)
* Group convolutions to achieve rotation equivariance: [pytorch implementation](https://github.com/adambielski/pytorch-gconv-experiments)
* Batch normalization or any similar operation within the blocks (maybe no - following this paper https://arxiv.org/pdf/2102.06171.pdf)

### Encoder Reduction Cell

* (+) Average Pooling: [pytorch implementation](https://pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html)
* (+) Max Pooling: [pytorch implementation](https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html)
* (+) Soft Pooling: x * softmax(x) and apply LPPOOL2D(*norm_type=1*) [pytorch implementation](https://pytorch.org/docs/stable/generated/torch.nn.LPPool2d.html)
* (+) Strip pooling: [pytorch implementation](https://github.com/Andrew-Qibin/SPNet)
* (-) Power Average Pooling
* (-) Stochastic Pooling
* (-) S3 Pooling
* (-) Local Importance Pooling
* (-) G* pooling

### Decoder Normal Cell {Activation ⮕ Conv ⮕ BatchNorm}

* Everything is similar to the `Encoder Normal Cell`. We can experiment with having the structure shared in both encoder and decoder or have different structures for encoder and decoder cells

### Decoder Upsampling Cell

* Standard Upsampling (bilinear/nearest) + Conv: [pytorch implementation](https://pytorch.org/docs/stable/generated/torch.nn.Upsample.html)
* Transposed Convs: [pytorch implementation](https://pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html)
* Guided Upsampling (https://arxiv.org/abs/1807.07466): [pytorch implementation](https://github.com/wuhuikai/DeepGuidedFilter/tree/master/ComputerVision/Deeplab-Resnet)
