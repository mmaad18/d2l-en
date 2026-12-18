# Factorization Machines

Factorization machines (FM), proposed by :citet:`Rendle.2010`, is a supervised algorithm that can be used for classification, regression, and ranking tasks. It quickly took notice and became a popular and impactful method for making predictions and recommendations. Particularly, it is a generalization of the linear regression model and the matrix factorization model. Moreover, it is reminiscent of support vector machines with a polynomial kernel. The strengths of factorization machines over the linear regression and matrix factorization are: (1) it can model $\chi$-way variable interactions, where $\chi$ is the number of polynomial order and is usually set to two. (2) A fast optimization algorithm associated with factorization machines can reduce the polynomial computation time to linear complexity, making it extremely efficient especially for high dimensional sparse inputs.  For these reasons, factorization machines are widely employed in modern advertisement and products recommendations. The technical details and implementations are described below.


## 2-Way Factorization Machines

Formally, let $x \in \mathbb{R}^d$ denote the feature vectors of one sample, and $y$ denote the corresponding label which can be real-valued label or class label such as binary class "click/non-click". The model for a factorization machine of degree two is defined as:

$$
\hat{y}(x) = \mathbf{w}_0 + \sum_{i=1}^d \mathbf{w}_i x_i + \sum_{i=1}^d\sum_{j=i+1}^d \langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j
$$

where $\mathbf{w}_0 \in \mathbb{R}$ is the global bias; $\mathbf{w} \in \mathbb{R}^d$ denotes the weights of the i-th variable; $\mathbf{V} \in \mathbb{R}^{d\times k}$ represents the feature embeddings; $\mathbf{v}_i$ represents the $i^\textrm{th}$ row of $\mathbf{V}$; $k$ is the dimensionality of latent factors; $\langle\cdot, \cdot \rangle$ is the dot product of two vectors.  $\langle \mathbf{v}_i, \mathbf{v}_j \rangle$ model the interaction between the $i^\textrm{th}$ and $j^\textrm{th}$ feature. Some feature interactions can be easily understood so they can be designed by experts. However, most other feature interactions are hidden in data and difficult to identify. So modeling feature interactions automatically can greatly reduce the efforts in feature engineering. It is obvious that the first two terms correspond to the linear regression model and the last term is an extension of the matrix factorization model. If the feature $i$ represents an item and the feature $j$ represents a user, the third term is exactly the dot product between user and item embeddings. It is worth noting that FM can also generalize to higher orders (degree > 2). Nevertheless, the numerical stability might weaken the generalization.


## An Efficient Optimization Criterion

Optimizing the factorization machines in a  straight forward method leads to a complexity of $\mathcal{O}(kd^2)$ as all pairwise interactions require to be computed. To solve this inefficiency problem, we can reorganize the third term of FM which could greatly reduce the computation cost, leading to a linear time complexity ($\mathcal{O}(kd)$).  The reformulation of the pairwise interaction term is as follows:

$$
\begin{aligned}
&\sum_{i=1}^d \sum_{j=i+1}^d \langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j \\
 &= \frac{1}{2} \sum_{i=1}^d \sum_{j=1}^d\langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j - \frac{1}{2}\sum_{i=1}^d \langle\mathbf{v}_i, \mathbf{v}_i\rangle x_i x_i \\
 &= \frac{1}{2} \big (\sum_{i=1}^d \sum_{j=1}^d \sum_{l=1}^k\mathbf{v}_{i, l} \mathbf{v}_{j, l} x_i x_j - \sum_{i=1}^d \sum_{l=1}^k \mathbf{v}_{i, l} \mathbf{v}_{i, l} x_i x_i \big)\\
 &=  \frac{1}{2} \sum_{l=1}^k \big ((\sum_{i=1}^d \mathbf{v}_{i, l} x_i) (\sum_{j=1}^d \mathbf{v}_{j, l}x_j) - \sum_{i=1}^d \mathbf{v}_{i, l}^2 x_i^2 \big ) \\
 &= \frac{1}{2} \sum_{l=1}^k \big ((\sum_{i=1}^d \mathbf{v}_{i, l} x_i)^2 - \sum_{i=1}^d \mathbf{v}_{i, l}^2 x_i^2)
 \end{aligned}
$$

With this reformulation, the model complexity are decreased greatly. Moreover, for sparse features, only non-zero elements needs to be computed so that the overall complexity is linear to the number of non-zero features.

To learn the FM model, we can use the MSE loss for regression task, the cross-entropy loss for classification tasks, and the BPR loss for ranking task. Standard optimizers such as stochastic gradient descent and Adam are viable for optimization.

```{.python .input}
import os
import torch
from torch import nn
from d2l import torch as d2l
```

## Model Implementation
For one-hot features we need only look up the weights and latent vectors of the active entries. We use two embedding tables: `fc` holds one linear weight per feature and `embedding` holds its $k$ latent factors. We add a global bias and the efficient pairwise interaction term. For CTR prediction, the sigmoid of this score is the probability of a click.

```{.python .input}
#@save
class FM(nn.Module):
    def __init__(self, field_dims, num_factors):
        super().__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.bias = nn.Parameter(torch.zeros(1))
        nn.init.xavier_uniform_(self.embedding.weight)
        nn.init.xavier_uniform_(self.fc.weight)

    def fm_score(self, x, embeddings):
        linear = self.bias + self.fc(x).sum(dim=1)
        square_of_sum = embeddings.sum(dim=1).square()
        sum_of_square = embeddings.square().sum(dim=1)
        interactions = (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)
        return linear + 0.5 * interactions

    def forward(self, x):
        return torch.sigmoid(self.fm_score(x, self.embedding(x)))
```

## Load the Advertising Dataset
We use the CTR data wrapper from the last section. Reusing the training vocabulary ensures that a given index has the same meaning in both datasets.

```{.python .input}
#@save
def load_data_ctr(batch_size):
    data_dir = d2l.download_extract('ctr')
    train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
    test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                               feat_mapper=train_data.feat_mapper,
                               defaults=train_data.defaults)
    train_iter = torch.utils.data.DataLoader(train_data, batch_size,
                                             shuffle=True)
    test_iter = torch.utils.data.DataLoader(test_data, batch_size)
    return train_data.field_dims, train_iter, test_iter
```

```{.python .input}
field_dims, train_iter, test_iter = load_data_ctr(batch_size=2048)
```

## Train the Model
Each example has just one output probability, so we use binary cross-entropy for training and threshold the probability at 0.5 to measure classification accuracy. We will reuse this training loop for DeepFM.

```{.python .input}
#@save
def train_ctr(net, train_iter, test_iter, lr, num_epochs, devices):
    net.to(devices[0])
    if len(devices) > 1:
        net = nn.DataParallel(net, device_ids=devices)
    trainer = torch.optim.Adam(net.parameters(), lr=lr)
    loss = nn.BCELoss()
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=['train loss', 'train acc', 'test acc'])
    for epoch in range(num_epochs):
        net.train()
        metric = d2l.Accumulator(3)
        for X, y in train_iter:
            timer.start()
            X, y = X.to(devices[0]), y.to(devices[0])
            trainer.zero_grad()
            pred = net(X)
            l = loss(pred, y)
            l.backward()
            trainer.step()
            metric.add(l.item() * len(y), d2l.accuracy(pred >= 0.5, y), len(y))
            timer.stop()
        net.eval()
        correct = 0
        with torch.no_grad():
            for X, y in test_iter:
                pred = net(X.to(devices[0]))
                correct += d2l.accuracy(pred >= 0.5, y.to(devices[0]))
        train_l, train_acc = metric[0] / metric[2], metric[1] / metric[2]
        test_acc = correct / len(test_iter.dataset)
        animator.add(epoch + 1, (train_l, train_acc, test_acc))
    print(f'loss {train_l:.3f}, train acc {train_acc:.3f}, '
          f'test acc {test_acc:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {devices}')
```

We set the embedding size to 20 and use Adam with a learning rate of 0.02.

```{.python .input}
devices = d2l.try_all_gpus() or [d2l.cpu()]
net = FM(field_dims, num_factors=20)
train_ctr(net, train_iter, test_iter, lr=0.02, num_epochs=30, devices=devices)
```

## Summary

* FM is a general framework that can be applied on a variety of tasks such as regression, classification, and ranking.
* Feature interaction/crossing is important for prediction tasks and the 2-way interaction can be efficiently modeled with FM.

## Exercises

* Can you test FM on other dataset such as Avazu, MovieLens, and Criteo datasets?
* Vary the embedding size to check its impact on performance, can you observe a similar pattern as that of matrix factorization?

[Discussions](https://discuss.d2l.ai/t/406)
