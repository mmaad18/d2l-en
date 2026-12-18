# Sequence-Aware Recommender Systems

In previous sections, we abstract the recommendation task as a matrix completion problem without considering users' short-term behaviors. In this section, we will introduce a recommendation model that takes  the sequentially-ordered user interaction logs into account.  It is a sequence-aware recommender :cite:`Quadrana.Cremonesi.Jannach.2018` where the input is an ordered and often timestamped list of past user actions.  A number of recent literatures have demonstrated the usefulness of incorporating such information in modeling users' temporal behavioral patterns and discovering their interest drift.

The model we will introduce, Caser :cite:`Tang.Wang.2018`, short for convolutional sequence embedding recommendation model, adopts convolutional neural networks capture the dynamic pattern influences of users' recent activities. The main component of Caser consists of a horizontal convolutional network and a vertical convolutional network, aiming to uncover the union-level and point-level sequence patterns, respectively.  Point-level pattern indicates the impact of single item in the historical sequence on the target item, while union level pattern implies the influences of several previous actions on the subsequent target. For example, buying both milk and butter together leads to higher probability of buying flour than just buying one of them. Moreover, users' general interests, or long term preferences are also modeled in the last fully connected layers, resulting in a more comprehensive modeling of user interests. Details of the model are described as follows.

## Model Architectures

In sequence-aware recommendation system, each user is associated with a sequence of some items from the item set. Let $S^u = (S_1^u, ... S_{|S_u|}^u)$ denotes the ordered sequence. The goal of Caser is to recommend item by considering user general tastes as well as short-term intention. Suppose we take the previous $L$ items into consideration, an embedding matrix that represents the former interactions for time step $t$ can be constructed:

$$
\mathbf{E}^{(u, t)} = [ \mathbf{q}_{S_{t-L}^u} , ..., \mathbf{q}_{S_{t-2}^u}, \mathbf{q}_{S_{t-1}^u} ]^\top,
$$

where $\mathbf{Q} \in \mathbb{R}^{n \times k}$ represents item embeddings and $\mathbf{q}_i$ denotes the $i^\textrm{th}$ row. $\mathbf{E}^{(u, t)} \in \mathbb{R}^{L \times k}$ can be used to infer the transient interest of user $u$ at time-step $t$. We can view the input matrix $\mathbf{E}^{(u, t)}$ as an image which is the input of the subsequent two convolutional components.

The horizontal convolutional layer has $d$ horizontal filters $\mathbf{F}^j \in \mathbb{R}^{h \times k}, 1 \leq j \leq d, h = \{1, ..., L\}$, and the vertical convolutional layer has $d'$ vertical filters $\mathbf{G}^j \in \mathbb{R}^{ L \times 1}, 1 \leq j \leq d'$. After a series of convolutional and pool operations, we get the two outputs:

$$
\mathbf{o} = \textrm{HConv}(\mathbf{E}^{(u, t)}, \mathbf{F}) \\
\mathbf{o}'= \textrm{VConv}(\mathbf{E}^{(u, t)}, \mathbf{G}) ,
$$

For each of the $L$ filter heights we take the maximum over time for each of the $d$ horizontal filters. Concatenating these values gives $\mathbf{o} \in \mathbb{R}^{Ld}$. Each vertical filter spans the full history and produces $k$ values, giving $\mathbf{o}' \in \mathbb{R}^{kd'}$. We concatenate the two outputs and feed them into a fully connected layer.

$$
\mathbf{z} = \phi(\mathbf{W}[\mathbf{o}, \mathbf{o}']^\top + \mathbf{b}),
$$

where $\mathbf{W} \in \mathbb{R}^{k \times (Ld + kd')}$ is the weight matrix and $\mathbf{b} \in \mathbb{R}^k$ is the bias. The learned vector $\mathbf{z} \in \mathbb{R}^k$ is the representation of the user's short-term intent.

At last, the prediction function combines users' short-term and general taste together, which is defined as:

$$
\hat{y}_{uit} = \mathbf{v}_i \cdot [\mathbf{z}, \mathbf{p}_u]^\top + \mathbf{b}'_i,
$$

where $\mathbf{V} \in \mathbb{R}^{n \times 2k}$ is another item embedding matrix. $\mathbf{b}' \in \mathbb{R}^n$ is the item specific bias.  $\mathbf{P} \in \mathbb{R}^{m \times k}$ is the user embedding matrix for users' general tastes. $\mathbf{p}_u \in \mathbb{R}^{ k}$ is the $u^\textrm{th}$ row of $P$ and $\mathbf{v}_i \in \mathbb{R}^{2k}$ is the $i^\textrm{th}$ row of $\mathbf{V}$.

The model can be learned with BPR or Hinge loss. The architecture of Caser is shown below:

![Illustration of the Caser Model](../img/rec-caser.svg)

We first import the required libraries.

```{.python .input}
import torch
from torch import nn
from d2l import torch as d2l
```

## Model Implementation
We add a channel dimension to the sequence embeddings to give `Conv2d` inputs of shape `(batch_size, 1, L, num_factors)`. During training we score a single target per sequence. During evaluation we broadcast the same representation over all candidate items, so the convolutions run only once per user.

```{.python .input}
class Caser(nn.Module):
    def __init__(self, num_factors, num_users, num_items, L=5, d=16,
                 d_prime=4, drop_ratio=0.05):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items + 1, num_factors,
                              padding_idx=num_items)
        self.conv_v = nn.Conv2d(1, d_prime, (L, 1)) if d_prime else None
        self.conv_h = nn.ModuleList()
        if d:
            for h in range(1, L + 1):
                self.conv_h.append(nn.Conv2d(1, d, (h, num_factors)))
        self.fc = nn.Linear(d_prime * num_factors + d * L, num_factors)
        self.Q_prime = nn.Embedding(num_items, num_factors * 2)
        self.b = nn.Embedding(num_items, 1)
        self.dropout = nn.Dropout(drop_ratio)

    def forward(self, user_id, seq, item_id):
        item_embs = self.Q(seq).unsqueeze(1)
        outputs = []
        if self.conv_v is not None:
            outputs.append(self.conv_v(item_embs).flatten(1))
        for conv in self.conv_h:
            features = torch.relu(conv(item_embs)).squeeze(-1)
            outputs.append(features.max(dim=2).values)
        z = torch.relu(self.fc(self.dropout(torch.cat(outputs, dim=1))))
        x = torch.cat([z, self.P(user_id)], dim=1)
        if item_id.ndim == 2:  # A list of items per user
            x = x.unsqueeze(1)
        bias = self.b(item_id).squeeze(-1)
        return (x * self.Q_prime(item_id)).sum(-1) + bias
```

## Sequential Dataset with Negative Sampling
To process the sequential interaction data, we need to reimplement the `Dataset` class. The following code creates a new dataset class named `SeqDataset`. In each sample, it outputs the user identity, his previous $L$ interacted items as a sequence and the next item he interacts as the target. The following figure demonstrates the data loading process for one user. Suppose that this user liked 9 movies, we organize these nine movies in chronological order. The latest movie is left out as the test item. For the remaining eight movies, we can get three training samples, with each sample containing a sequence of five ($L=5$) movies and its subsequent item as the target item. Negative samples are also included in the customized dataset.

![Illustration of the data generation process](../img/rec-seq-data.svg)

We reuse the negative sampler from `PRDataset`. For each user we slide a window of length $L+1$ over the chronological training history. The last $L$ training items also form the context for predicting the held-out test item. For short histories we pad on the left with a separate index, `num_items`, so that item 0 remains a valid movie.

```{.python .input}
class SeqDataset(d2l.PRDataset):
    def __init__(self, user_ids, item_ids, L, num_users, num_items,
                 candidates):
        histories = [[] for _ in range(num_users)]
        for user, item in zip(user_ids, item_ids):
            histories[user].append(item)
        users, sequences, targets = [], [], []
        self.test_seq = torch.full((num_users, L), num_items, dtype=torch.long)
        for user, history in enumerate(histories):
            if not history:
                continue
            padding = [num_items] * max(0, L + 1 - len(history))
            history = padding + history
            self.test_seq[user] = torch.tensor(history[-L:])
            for t in range(len(history) - 1, L - 1, -1):
                users.append(user)
                sequences.append(history[t-L:t])
                targets.append(history[t])
        self.seq_items = torch.tensor(sequences, dtype=torch.long)
        super().__init__(users, targets, candidates, num_items)

    def __getitem__(self, idx):
        user, pos, neg = super().__getitem__(idx)
        return user, self.seq_items[idx], pos, neg
```

## Load the MovieLens 100K dataset

Afterwards, we read and split the MovieLens 100K dataset in sequence-aware mode and load the training data with sequential dataloader implemented above.

```{.python .input}
L, batch_size = 5, 4096
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, _, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
_, _, _, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_seq_data = SeqDataset(users_train, items_train, L, num_users,
                            num_items, candidates)
train_iter = torch.utils.data.DataLoader(train_seq_data, batch_size,
                                         shuffle=True)
test_seq_iter = train_seq_data.test_seq
train_seq_data[0]
```

The four elements are the user index, the five previous items, the next observed item, and a sampled negative item.

## Train the Model
Now, let's train the model. As for NeuMF, we use Adam, $k=10$, and the BPR loss. Here we set the learning rate to 0.04 and train for eight epochs.

```{.python .input}
devices = d2l.try_all_gpus() or [d2l.cpu()]
net = Caser(10, num_users, num_items, L).apply(d2l.init_recsys).to(devices[0])
lr, num_epochs, wd = 0.04, 8, 1e-5
loss = d2l.BPRLoss()
trainer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
d2l.train_ranking(net, train_iter, test_iter, loss, trainer, test_seq_iter,
                  num_users, num_items, num_epochs, devices,
                  d2l.evaluate_ranking, candidates)
```

## Summary
* Inferring a user's short-term and long-term interests can make prediction of the next item that he preferred more effectively.
* Convolutional neural networks can be utilized to capture users' short-term interests from sequential interactions.

## Exercises

* Conduct an ablation study by removing one of the horizontal and vertical convolutional networks, which component is the more important ?
* Vary the hyperparameter $L$. Does longer historical interactions bring higher accuracy?
* Apart from the sequence-aware recommendation task we introduced above, there is another type of sequence-aware recommendation task called session-based recommendation :cite:`Hidasi.Karatzoglou.Baltrunas.ea.2015`. Can you explain the differences between these two tasks?


[Discussions](https://discuss.d2l.ai/t/404)
