# Neural Collaborative Filtering for Personalized Ranking

This section moves beyond explicit feedback, introducing the neural collaborative filtering (NCF) framework for recommendation with implicit feedback. Implicit feedback is pervasive in recommender systems. Actions such as Clicks, buys, and watches are common implicit feedback which are easy to collect and indicative of users' preferences. The model we will introduce, titled NeuMF :cite:`He.Liao.Zhang.ea.2017`, short for neural matrix factorization, aims to address the personalized ranking task with implicit feedback. This model leverages the flexibility and non-linearity of neural networks to replace dot products of matrix factorization, aiming at enhancing the model expressiveness. In specific, this model is structured with two subnetworks including generalized matrix factorization (GMF) and MLP and models the interactions from two pathways instead of simple dot products. The outputs of these two networks are concatenated for the final prediction scores calculation. Unlike the rating prediction task in AutoRec, this model generates a ranked recommendation list to each user based on the implicit feedback. We will use the personalized ranking loss introduced in the last section to train this model.

## The NeuMF model

As aforementioned, NeuMF fuses two subnetworks. The GMF is a generic neural network version of matrix factorization where the input is the elementwise product of user and item latent factors. It consists of two neural layers:

$$
\mathbf{x} = \mathbf{p}_u \odot \mathbf{q}_i \\
\hat{y}_{ui} = \alpha(\mathbf{h}^\top \mathbf{x}),
$$

where $\odot$ denotes the Hadamard product of vectors. $\mathbf{P} \in \mathbb{R}^{m \times k}$  and $\mathbf{Q} \in \mathbb{R}^{n \times k}$ correspond to user and item latent matrix respectively. $\mathbf{p}_u \in \mathbb{R}^{ k}$ is the $u^\textrm{th}$ row of $P$ and $\mathbf{q}_i \in \mathbb{R}^{ k}$ is the $i^\textrm{th}$ row of $Q$.  $\alpha$ and $h$ denote the activation function and weight of the output layer. $\hat{y}_{ui}$ is the prediction score of the user $u$ might give to the item $i$.

Another component of this model is MLP. To enrich model flexibility, the MLP subnetwork does not share user and item embeddings with GMF. It uses the concatenation of user and item embeddings as input. With the complicated connections and nonlinear transformations, it is capable of estimating the intricate interactions between users and items. More precisely, the MLP subnetwork is defined as:

$$
\begin{aligned}
z^{(1)} &= \phi_1(\mathbf{U}_u, \mathbf{V}_i) = \left[ \mathbf{U}_u, \mathbf{V}_i \right] \\
\phi^{(2)}(z^{(1)})  &= \alpha^1(\mathbf{W}^{(2)} z^{(1)} + b^{(2)}) \\
&... \\
\phi^{(L)}(z^{(L-1)}) &= \alpha^L(\mathbf{W}^{(L)} z^{(L-1)} + b^{(L)})) \\
\hat{y}_{ui} &= \alpha(\mathbf{h}^\top\phi^L(z^{(L-1)}))
\end{aligned}
$$

where $\mathbf{W}^*, \mathbf{b}^*$ and $\alpha^*$ denote the weight matrix, bias vector, and activation function. $\phi^*$ denotes the function of the corresponding layer. $\mathbf{z}^*$ denotes the output of corresponding layer.

To fuse the results of GMF and MLP, instead of simple addition, NeuMF concatenates the second last layers of two subnetworks to create a feature vector which can be passed to the further layers. Afterwards, the outputs are projected with matrix $\mathbf{h}$ and a sigmoid activation function. The prediction layer is formulated as:
$$
\hat{y}_{ui} = \sigma(\mathbf{h}^\top[\mathbf{x}, \phi^L(z^{(L-1)})]).
$$

The following figure illustrates the model architecture of NeuMF.

![Illustration of the NeuMF model](../img/rec-neumf.svg)

```{.python .input}
import random
import torch
from torch import nn
from d2l import torch as d2l
```

## Model Implementation
The following code implements the NeuMF model. It consists of a generalized matrix factorization model and an MLP with different user and item embedding vectors. The structure of the MLP is controlled with the parameter `nums_hiddens`. ReLU is used as the default activation function.

```{.python .input}
class NeuMF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, nums_hiddens):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.U = nn.Embedding(num_users, num_factors)
        self.V = nn.Embedding(num_items, num_factors)
        layers, num_inputs = [], 2 * num_factors
        for num_hiddens in nums_hiddens:
            layers.extend([nn.Linear(num_inputs, num_hiddens), nn.ReLU()])
            num_inputs = num_hiddens
        self.mlp = nn.Sequential(*layers)
        self.prediction_layer = nn.Sequential(
            nn.Linear(num_factors + num_inputs, 1, bias=False), nn.Sigmoid())

    def forward(self, user_id, item_id):
        p_mf = self.P(user_id)
        q_mf = self.Q(item_id)
        gmf = p_mf * q_mf
        p_mlp = self.U(user_id)
        q_mlp = self.V(item_id)
        mlp = self.mlp(torch.cat([p_mlp, q_mlp], dim=-1))
        return self.prediction_layer(torch.cat([gmf, mlp], dim=-1))
```

## Customized Dataset with Negative Sampling

For each observed user-item pair, we sample a negative item uniformly from the items the user has not rated in the training set. The dictionary `candidates` contains the **observed** items for each user. We compute its complement once per user and draw a fresh negative whenever we retrieve an example. The pairwise loss encourages the model to rank the observed item higher.

```{.python .input}
#@save
class PRDataset(torch.utils.data.Dataset):
    def __init__(self, users, items, candidates, num_items):
        self.users = users
        self.items = items
        all_items = set(range(num_items))
        self.negatives = {u: list(all_items.difference(seen))
                          for u, seen in candidates.items()}

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        user = int(self.users[idx])
        return user, self.items[idx], random.choice(self.negatives[user])
```

## Evaluator
In this section, we adopt the splitting by time strategy to construct the training and test sets. Two evaluation measures including hit rate at given cutting off $\ell$ ($\textrm{Hit}@\ell$) and area under the ROC curve (AUC) are used to assess the model effectiveness.  Hit rate at given position $\ell$ for each user indicates that whether the recommended item is included in the top $\ell$ ranked list. The formal definition is as follows:

$$
\textrm{Hit}@\ell = \frac{1}{m} \sum_{u \in \mathcal{U}} \textbf{1}(rank_{u, g_u} \leq \ell),
$$

where $\textbf{1}$ denotes an indicator function that is equal to one if the ground truth item is ranked in the top $\ell$ list, otherwise it is equal to zero. $rank_{u, g_u}$ denotes the ranking of the ground truth item $g_u$ of the user $u$ in the recommendation list (The ideal ranking is 1). $m$ is the number of users. $\mathcal{U}$ is the user set.

The definition of AUC is as follows:

$$
\textrm{AUC} = \frac{1}{m} \sum_{u \in \mathcal{U}} \frac{1}{|\mathcal{I} \backslash S_u|} \sum_{j \in \mathcal{I} \backslash S_u} \textbf{1}(rank_{u, g_u} < rank_{u, j}),
$$

where $\mathcal{I}$ is the item set and $S_u$ contains all items rated by user $u$, including the held-out item. Thus AUC measures the fraction of unrated items ranked below the held-out item, averaged over users. We can also use other ranking measures such as precision, recall and normalized discounted cumulative gain (NDCG).

The following function calculates the hit counts and AUC for each user.

```{.python .input}
#@save
def hit_and_auc(rankedlist, test_matrix, k):
    """Compute Hit@k and AUC for one held-out item."""
    num_neg = len(rankedlist) - 1
    for rank, item in enumerate(rankedlist):
        if item in test_matrix:
            auc = (num_neg - rank) / num_neg if num_neg else 0.0
            return int(rank < k), auc
    return 0, 0.0
```

We score all items in batches of users and remove the training items from each ranked list. This leaves the held-out item and all unrated items. We report Hit@50 and AUC. For the sequence-aware model in the next section we also supply each user's recent history, `seq`, once for the entire list of items.

```{.python .input}
#@save
def evaluate_ranking(net, test_input, seq, candidates, num_users, num_items,
                     devices):
    net.eval()
    metric = d2l.Accumulator(2)
    items = torch.arange(num_items, device=devices[0])
    if seq is not None:
        seq = seq.to(devices[0])
    with torch.no_grad():
        for users in torch.arange(num_users, device=devices[0]).split(64):
            item_ids = items.expand(len(users), -1)
            if seq is None:
                user_ids = users.repeat_interleave(num_items)
                scores = net(user_ids, item_ids.flatten()).reshape_as(item_ids)
            else:
                scores = net(users, seq[users], item_ids)
            rankings = scores.argsort(dim=1, descending=True)
            for u, ranking in zip(users.tolist(), rankings.tolist()):
                seen = set(candidates.get(u, []))
                ranked = [item for item in ranking if item not in seen]
                metric.add(*hit_and_auc(ranked, test_input[u], 50))
    return metric[0] / num_users, metric[1] / num_users
```

## Training and Evaluating the Model

The last two tensors of each minibatch contain positive and negative item indices. We score both with the same user information and divide the summed pairwise loss by the number of examples before backpropagation.

```{.python .input}
#@save
def train_ranking(net, train_iter, test_iter, loss, trainer, test_seq_iter,
                  num_users, num_items, num_epochs, devices, evaluator,
                  candidates, eval_step=1):
    if len(devices) > 1:
        net = nn.DataParallel(net, device_ids=devices)
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['test hit rate', 'test AUC'])
    for epoch in range(num_epochs):
        net.train()
        metric = d2l.Accumulator(2)
        for batch in train_iter:
            timer.start()
            *features, pos, neg = [x.to(devices[0]) for x in batch]
            trainer.zero_grad()
            l = loss(net(*features, pos), net(*features, neg))
            (l / len(pos)).backward()
            trainer.step()
            metric.add(l.item(), len(pos))
            timer.stop()
        if (epoch + 1) % eval_step == 0 or epoch + 1 == num_epochs:
            hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                      candidates, num_users, num_items,
                                      devices)
            animator.add(epoch + 1, (hit_rate, auc))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test hit rate {hit_rate:.3f}, test AUC {auc:.3f}')
    print(f'{metric[1] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {devices}')
```

Now, we can load the MovieLens 100k dataset and train the model. Since there are only ratings in the MovieLens dataset, with some losses of accuracy, we binarize these ratings to zeros and ones. If a user rated an item, we consider the implicit feedback as one, otherwise as zero. The action of rating an item can be treated as a form of providing implicit feedback.  Here, we split the dataset in the `seq-aware` mode where users' latest interacted items are left out for test.

```{.python .input}
batch_size = 1024
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, _, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
_, _, _, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_data = PRDataset(users_train, items_train, candidates, num_items)
train_iter = torch.utils.data.DataLoader(train_data, batch_size, shuffle=True)
```

We then create and initialize the model. We use a three-layer MLP with constant hidden size 10.

```{.python .input}
devices = d2l.try_all_gpus() or [d2l.cpu()]
net = NeuMF(10, num_users, num_items, nums_hiddens=[10, 10, 10])
net.apply(d2l.init_recsys).to(devices[0])
```

The following code trains the model.

```{.python .input}
lr, num_epochs, wd = 0.01, 10, 1e-5
loss = d2l.BPRLoss()
trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
train_ranking(net, train_iter, test_iter, loss, trainer, None, num_users,
              num_items, num_epochs, devices, evaluate_ranking, candidates)
```

## Summary

* Adding nonlinearity to matrix factorization model is beneficial for improving the model capability and effectiveness.
* NeuMF is a combination of matrix factorization and an MLP. The MLP takes the concatenation of user and item embeddings as input.

## Exercises

* Vary the size of latent factors. How the size of latent factors impact the model performance?
* Vary the architectures (e.g., number of layers, number of neurons of each layer) of the MLP to check the its impact on the performance.
* Try different optimizers, learning rate and weight decay rate.
* Try to use hinge loss defined in the last section to optimize this model.

[Discussions](https://discuss.d2l.ai/t/403)
