# Matrix Factorization

Matrix Factorization :cite:`Koren.Bell.Volinsky.2009` is a well-established algorithm in the recommender systems literature. The first version of matrix factorization model is proposed by Simon Funk in a famous [blog
post](https://sifter.org/%7Esimon/journal/20061211.html) in which he described the idea of factorizing the interaction matrix. It then became widely known due to the Netflix contest which was held in 2006. At that time, Netflix, a media-streaming and video-rental company, announced a contest to improve its recommender system performance. The best team that can improve on the Netflix baseline, i.e., Cinematch), by 10 percent would win a one million USD prize.  As such, this contest attracted
a lot of attention to the field of recommender system research. Subsequently, the grand prize was won by the BellKor's Pragmatic Chaos team, a combined team of BellKor, Pragmatic Theory, and BigChaos (you do not need to worry about these algorithms now). Although the final score was the result of an ensemble solution (i.e., a combination of many algorithms), the matrix factorization algorithm played a critical role in the final blend. The technical report of the Netflix Grand Prize solution :cite:`Toscher.Jahrer.Bell.2009` provides a detailed introduction to the adopted model. In this section, we will dive into the details of the matrix factorization model and its implementation.


## The Matrix Factorization Model

Matrix factorization is a class of collaborative filtering models. Specifically, the model factorizes the user-item interaction matrix (e.g., rating matrix) into the product of two lower-rank matrices, capturing the low-rank structure of the user-item interactions.

Let $\mathbf{R} \in \mathbb{R}^{m \times n}$ denote the interaction matrix with $m$ users and $n$ items, and the values of $\mathbf{R}$ represent explicit ratings. The user-item interaction will be factorized into a user latent matrix $\mathbf{P} \in \mathbb{R}^{m \times k}$ and an item latent matrix $\mathbf{Q} \in \mathbb{R}^{n \times k}$, where $k \ll m, n$, is the latent factor size. Let $\mathbf{p}_u$ denote the $u^\textrm{th}$ row of $\mathbf{P}$ and $\mathbf{q}_i$ denote the $i^\textrm{th}$ row of $\mathbf{Q}$.  For a given item $i$, the elements of $\mathbf{q}_i$ measure the extent to which the item possesses those characteristics such as the genres and languages of a movie. For a given user $u$, the elements of $\mathbf{p}_u$ measure the extent of interest the user has in items' corresponding characteristics. These latent factors might measure obvious dimensions as mentioned in those examples or are completely uninterpretable. The predicted ratings can be estimated by

$$\hat{\mathbf{R}} = \mathbf{PQ}^\top$$

where $\hat{\mathbf{R}}\in \mathbb{R}^{m \times n}$ is the predicted rating matrix which has the same shape as $\mathbf{R}$. One major problem of this prediction rule is that users/items biases can not be modeled. For example, some users tend to give higher ratings or some items always get lower ratings due to poorer quality. These biases are commonplace in real-world applications. To capture these biases, user specific and item specific bias terms are introduced. Specifically, the predicted rating user $u$ gives to item $i$ is calculated by

$$
\hat{\mathbf{R}}_{ui} = \mathbf{p}_u\mathbf{q}^\top_i + b_u + b_i
$$

Then, we train the matrix factorization model by minimizing the mean squared error between predicted rating scores and real rating scores.  The objective function is defined as follows:

$$
\underset{\mathbf{P}, \mathbf{Q}, b}{\mathrm{argmin}} \sum_{(u, i) \in \mathcal{K}} \| \mathbf{R}_{ui} -
\hat{\mathbf{R}}_{ui} \|^2 + \lambda (\| \mathbf{P} \|^2_F + \| \mathbf{Q}
\|^2_F + b_u^2 + b_i^2 )
$$

where $\lambda$ denotes the regularization rate. The regularizing term $\lambda (\| \mathbf{P} \|^2_F + \| \mathbf{Q}
\|^2_F + b_u^2 + b_i^2 )$ is used to avoid over-fitting by penalizing the magnitude of the parameters. The $(u, i)$ pairs for which $\mathbf{R}_{ui}$ is known are stored in the set
$\mathcal{K}=\{(u, i) \mid \mathbf{R}_{ui} \textrm{ is known}\}$. The model parameters can be learned with an optimization algorithm, such as Stochastic Gradient Descent and Adam.

An intuitive illustration of the matrix factorization model is shown below:

![Illustration of matrix factorization model](../img/rec-mf.svg)

In the rest of this section, we will explain the implementation of matrix factorization and train the model on the MovieLens dataset.

```{.python .input}
import torch
from torch import nn
from d2l import torch as d2l
```

## Model Implementation

We store the user and item latent factors in `nn.Embedding` layers. The first argument, `num_embeddings`, is the number of users or items. The second, `embedding_dim`, is the latent dimension $k$ for the factors and one for the biases. In `forward`, we look up the embeddings by their indices and compute one dot product per user-item pair.

```{.python .input}
class MF(nn.Module):
    def __init__(self, num_factors, num_users, num_items):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

    def forward(self, user_id, item_id):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.user_bias(user_id)
        b_i = self.item_bias(item_id)
        return (P_u * Q_i).sum(-1) + b_u.squeeze(-1) + b_i.squeeze(-1)
```

For this and the next few models, we initialize weights with small random values and set layer biases to zero.

```{.python .input}
#@save
def init_recsys(module):
    if isinstance(module, (nn.Embedding, nn.Linear, nn.Conv2d)):
        nn.init.normal_(module.weight, std=0.01)
        if isinstance(module, nn.Embedding):
            if module.padding_idx is not None:
                nn.init.zeros_(module.weight[module.padding_idx])
        elif module.bias is not None:
            nn.init.zeros_(module.bias)
```

## Evaluation Measures

We then implement the RMSE (root-mean-square error) measure, which is commonly used to measure the differences between rating scores predicted by the model and the actually observed ratings (ground truth) :cite:`Gunawardana.Shani.2015`. RMSE is defined as:

$$
\textrm{RMSE} = \sqrt{\frac{1}{|\mathcal{T}|}\sum_{(u, i) \in \mathcal{T}}(\mathbf{R}_{ui} -\hat{\mathbf{R}}_{ui})^2}
$$

where $\mathcal{T}$ is the set of user-item pairs to evaluate. We accumulate the squared errors and the number of ratings across all minibatches before taking the square root. This gives each rating the same weight, even if the last minibatch is smaller.

```{.python .input}
@torch.no_grad()
def evaluator(net, test_iter, devices):
    net.eval()
    metric = d2l.Accumulator(2)
    for users, items, ratings in test_iter:
        pred = net(users.to(devices[0]), items.to(devices[0]))
        metric.add((pred - ratings.to(devices[0])).square().sum(),
                   ratings.numel())
    return (metric[0] / metric[1]) ** 0.5
```

## Training and Evaluating the Model


We minimize the mean squared error and use weight decay for $\ell_2$ regularization. We will reuse this loop for AutoRec, where a minibatch is a single tensor that serves as both the input and the reconstruction target. In that case the evaluator also needs the matrix of held-out ratings, `inter_mat`.

```{.python .input}
#@save
def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices, evaluator, inter_mat=None):
    if len(devices) > 1:
        net = nn.DataParallel(net, device_ids=devices)
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        net.train()
        metric = d2l.Accumulator(2)
        for batch in train_iter:
            timer.start()
            if isinstance(batch, torch.Tensor):  # AutoRec
                target = batch.to(devices[0])
                features = [target]
            else:
                *features, target = [x.to(devices[0]) for x in batch]
            trainer.zero_grad()
            l = loss(net(*features), target)
            l.backward()
            trainer.step()
            metric.add(l.item() * len(target), len(target))
            timer.stop()
        if inter_mat is None:
            test_rmse = evaluator(net, test_iter, devices)
        else:
            test_rmse = evaluator(net, test_iter, inter_mat, devices)
        train_l = metric[0] / metric[1]
        animator.add(epoch + 1, (train_l, test_rmse))
    print(f'train loss {train_l:.3f}, test RMSE {test_rmse:.3f}')
    print(f'{metric[1] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {devices}')
```

Finally, let's put all things together and train the model. Here, we set the latent factor dimension to 30.

```{.python .input}
devices = d2l.try_all_gpus() or [d2l.cpu()]
num_users, num_items, train_iter, test_iter = d2l.split_and_load_ml100k(
    split_mode='random', test_ratio=0.1, batch_size=512)
net = MF(30, num_users, num_items).apply(init_recsys).to(devices[0])
lr, num_epochs, wd = 0.002, 20, 1e-5
loss = nn.MSELoss()
trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                    devices, evaluator)
```

Below, we use the trained model to predict the rating that user 20 might give to item 30, using zero-based indices.

```{.python .input}
with torch.no_grad():
    scores = net(torch.tensor([20], device=devices[0]),
                 torch.tensor([30], device=devices[0]))
scores
```

## Summary

* The matrix factorization model is widely used in recommender systems.  It can be used to predict ratings that a user might give to an item.
* We can implement and train matrix factorization for recommender systems.


## Exercises

* Vary the size of latent factors. How does the size of latent factors influence the model performance?
* Try different optimizers, learning rates, and weight decay rates.
* Check the predicted rating scores of other users for a specific movie.


[Discussions](https://discuss.d2l.ai/t/400)
