# Deep Factorization Machines

Learning effective feature combinations is critical to the success of click-through rate prediction task. Factorization machines model feature interactions in a linear paradigm (e.g., bilinear interactions). This is often insufficient for real-world data where inherent feature crossing structures are usually very complex and nonlinear. What's worse, second-order feature interactions are generally used in factorization machines in practice. Modeling higher degrees of feature combinations with factorization machines is possible theoretically but it is usually not adopted due to numerical instability and high computational complexity.

One effective solution is using deep neural networks. Deep neural networks are powerful in feature representation learning and have the potential to learn sophisticated feature interactions. As such, it is natural to integrate deep neural networks to factorization machines. Adding nonlinear transformation layers to factorization machines gives it the capability to model both low-order feature combinations and high-order feature combinations. Moreover, non-linear inherent structures from inputs can also be captured with deep neural networks. In this section, we will introduce a representative model named deep factorization machines (DeepFM) :cite:`Guo.Tang.Ye.ea.2017` which combine FM and deep neural networks.


## Model Architectures

DeepFM consists of an FM component and a deep component which are integrated in a parallel structure. The FM component is the same as the 2-way factorization machines which is used to model the low-order feature interactions. The deep component is an MLP that is used to capture high-order feature interactions and nonlinearities. These two components share the same inputs/embeddings and their outputs are summed up as the final prediction. It is worth pointing out that the spirit of DeepFM resembles that of the Wide \& Deep architecture which can capture both memorization and generalization. The advantages of DeepFM over the Wide \& Deep model is that it reduces the effort of hand-crafted feature engineering by identifying feature combinations automatically.

We omit the description of the FM component for brevity and denote the output as $\hat{y}^{(FM)}$. Readers are referred to the last section for more details. Let $\mathbf{e}_i \in \mathbb{R}^{k}$ denote the latent feature vector of the $i^\textrm{th}$ field.  The input of the deep component is the concatenation of the dense embeddings of all fields that are looked up with the sparse categorical feature input, denoted as:

$$
\mathbf{z}^{(0)}  = [\mathbf{e}_1, \mathbf{e}_2, ..., \mathbf{e}_f],
$$

where $f$ is the number of fields.  It is then fed into the following neural network:

$$
\mathbf{z}^{(l)}  = \alpha(\mathbf{W}^{(l)}\mathbf{z}^{(l-1)} + \mathbf{b}^{(l)}),
$$

where $\alpha$ is the activation function.  $\mathbf{W}_{l}$ and $\mathbf{b}_{l}$ are the weight and bias at the $l^\textrm{th}$ layer. Let $y_{DNN}$ denote the output of the prediction. The ultimate prediction of DeepFM is the summation of the outputs from both FM and DNN. So we have:

$$
\hat{y} = \sigma(\hat{y}^{(FM)} + \hat{y}^{(DNN)}),
$$

where $\sigma$ is the sigmoid function. The architecture of DeepFM is illustrated below.
![Illustration of the DeepFM model](../img/rec-deepfm.svg)

It is worth noting that DeepFM is not the only way to combine deep neural networks with FM. We can also add nonlinear layers over the feature interactions :cite:`He.Chua.2017`.

```{.python .input}
import torch
from torch import nn
from d2l import torch as d2l
```

## Implementation of DeepFM
We extend `FM` with an MLP whose hidden layer widths are given by `mlp_dims`. Each hidden layer uses ReLU and dropout. We look up the embeddings once, pass them to both branches, and apply the sigmoid only after adding the two scores.

```{.python .input}
class DeepFM(d2l.FM):
    def __init__(self, field_dims, num_factors, mlp_dims, drop_rate=0.1):
        super().__init__(field_dims, num_factors)
        input_dim = len(field_dims) * num_factors
        layers = []
        for dim in mlp_dims:
            layers.extend([nn.Linear(input_dim, dim), nn.ReLU(),
                           nn.Dropout(drop_rate)])
            input_dim = dim
        layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*layers).apply(d2l.init_cnn)

    def forward(self, x):
        embeddings = self.embedding(x)
        fm = self.fm_score(x, embeddings)
        deep = self.mlp(embeddings.flatten(1))
        return torch.sigmoid(fm + deep)
```

## Training and Evaluating the Model
We reuse the data loader and training loop from FM. We use 10 latent factors, three hidden layers of decreasing width (30, 20, 10), and a learning rate of 0.01.

```{.python .input}
field_dims, train_iter, test_iter = d2l.load_data_ctr(batch_size=2048)
devices = d2l.try_all_gpus() or [d2l.cpu()]
net = DeepFM(field_dims, num_factors=10, mlp_dims=[30, 20, 10])
d2l.train_ctr(net, train_iter, test_iter, lr=0.01, num_epochs=30,
              devices=devices)
```

Compare the learning curves with those of FM. Does the deep component improve test accuracy, or does it mainly increase training accuracy?

## Summary

* Integrating neural networks to FM enables it to model complex and high-order interactions.
* DeepFM shares feature embeddings between the FM and the MLP so that both contribute to learning the same representations.

## Exercises

* Vary the structure of the MLP to check its impact on model performance.
* Change the dataset to Criteo and compare it with the original FM model.

[Discussions](https://discuss.d2l.ai/t/407)
