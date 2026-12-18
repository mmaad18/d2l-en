# Pretraining GloVe
:label:`sec_glove_pretraining`

In this section, we train the GloVe model introduced in :numref:`sec_glove`
on the Penn Treebank (PTB) dataset.

```{.python .input}
from collections import defaultdict
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from d2l import torch as d2l
```

## Preprocessing the Dataset

First, we read the PTB dataset, build a vocabulary, and map each token to
its index in the vocabulary.

```{.python .input}
sentences = d2l.read_ptb()
vocab = d2l.Vocab(sentences, min_freq=10)
corpus = [vocab[line] for line in sentences]
```

### Constructing Cooccurrence Counts

Let $x_{ij}$ be the number of times word $j$ occurs in the context of
word $i$. Distant words tend to tell us less about each other than nearby
words, so we weight each occurrence by $1/d$, where $d$ is the distance
between the two words.

Rather than allocate a square matrix with one row and column per word,
we store only pairs that occur together. We scan the words to the right
of each position and update both directions of each pair.

```{.python .input}
def get_cooccurrence_counts(corpus, window_size):
    counts = defaultdict(float)
    for line in corpus:
        for i, center in enumerate(line):
            for j in range(i + 1, min(i + window_size + 1, len(line))):
                context = line[j]
                counts[center, context] += 1 / (j - i)
                counts[context, center] += 1 / (j - i)
    return [(i, j, count) for (i, j), count in counts.items()]
```

Consider two sentences of 5 and 2 words, respectively, and a context
window of 4. Notice that words 0 and 4 contribute only $1/4$ to each
other's counts. Words 4 and 5 never occur in the same sentence.

```{.python .input}
tiny_dataset = [list(range(5)), list(range(5, 7))]
print('dataset', tiny_dataset)
for center, context, count in get_cooccurrence_counts(tiny_dataset, 4):
    print(f'center: {center}, context: {context}, cooccurrence: {count:.2f}')
```

How many distinct center–context pairs do we observe in PTB with a
window of 5?

```{.python .input}
print('# center-context pairs:', len(get_cooccurrence_counts(corpus, 5)))
```

### Loading Minibatches

For training, we include words that occur at least five times and widen
the window to 10. Each example contains a center index, a context index,
and their weighted cooccurrence count.

```{.python .input}
def load_data_ptb_glove(batch_size, window_size):
    sentences = d2l.read_ptb()
    vocab = d2l.Vocab(sentences, min_freq=5)
    corpus = [vocab[line] for line in sentences]
    pairs = get_cooccurrence_counts(corpus, window_size)
    return DataLoader(pairs, batch_size, shuffle=True), vocab

batch_size, window_size = 1024, 10
data_iter, vocab = load_data_ptb_glove(batch_size, window_size)
```

Let's inspect the first minibatch.

```{.python .input}
names = ['center', 'context', 'cooccurrence']
for name, data in zip(names, next(iter(data_iter))):
    print(name, 'shape:', data.shape)
```

## The GloVe Model

GloVe fits the logarithm of each nonzero cooccurrence count by
minimizing the following weighted squared error:

$$\sum_{i,j:\,x_{ij}>0}
h(x_{ij}) \left(\mathbf{u}_j^\top \mathbf{v}_i + b_i + c_j -
\log x_{ij}\right)^2.$$

### Weighting Function

The weighting function downweights rare pairs, whose counts are less
reliable, and caps the weight of frequent pairs at 1:

$$h(x)=\begin{cases}
(x/x_{\max})^\alpha & x < x_{\max},\\
1 & \text{otherwise}.
\end{cases}$$

```{.python .input}
def compute_weight(x, x_max=30, alpha=0.75):
    return (torch.as_tensor(x) / x_max).pow(alpha).clamp(max=1)
```

Let's set $x_{\max}=2$ and $\alpha=0.75$ for the first five pairs in
our tiny dataset.

```{.python .input}
for center, context, count in get_cooccurrence_counts(tiny_dataset, 4)[:5]:
    weight = compute_weight(count, x_max=2, alpha=0.75)
    print(f'center: {center}, context: {context}, '
          f'cooccurrence: {count:.2f}, weight: {weight:.2f}')
```

### Bias Terms

Each word $w_i$ has two scalar biases: $b_i$ when it is a center word and
$c_i$ when it is a context word. We can store each set of biases in an
embedding layer with one column and one row per word. For example,
consider a vocabulary of 20 words.

```{.python .input}
embed_bias = nn.Embedding(num_embeddings=20, embedding_dim=1)
embed_bias.weight
```

Passing word indices to the layer selects the corresponding rows.

```{.python .input}
x = torch.tensor([1, 2, 3])
embed_bias(x)
```

### GloVe Forward Calculation

Both `center` and `context` have shape (batch size,). The two vector
lookups yield matrices of shape (batch size, embedding dimension).
Multiplying corresponding elements and summing over the last dimension
gives one inner product per pair. Adding the biases completes the
prediction of $\log x_{ij}$.

```{.python .input}
def GloVe(center, context, cooccurrence, embed_v, embed_u,
          bias_v, bias_u, x_max, alpha):
    v, u = embed_v(center), embed_u(context)
    b, c = bias_v(center).squeeze(-1), bias_u(context).squeeze(-1)
    prediction = (v * u).sum(dim=-1) + b + c
    weight = compute_weight(cooccurrence, x_max, alpha)
    return weight * (prediction - cooccurrence.log()).square()
```

Verify that we obtain one loss per pair.

```{.python .input}
embed_word = nn.Embedding(20, 4)
GloVe(torch.tensor([1, 2]), torch.tensor([2, 3]), torch.ones(2),
      embed_word, embed_word, embed_bias, embed_bias, x_max=2, alpha=0.75).shape
```

## Training

### Initializing Model Parameters

We register the two word embedding tables and two bias tables in a
`ModuleList`. We start with small random 100-dimensional word vectors
and zero biases.

```{.python .input}
embed_size = 100
net = nn.ModuleList([nn.Embedding(len(vocab), size)
                     for size in (embed_size, embed_size, 1, 1)])
for table in net[:2]:
    nn.init.uniform_(table.weight, -0.07, 0.07)
for table in net[2:]:
    nn.init.zeros_(table.weight)
```

### Optimizing the Loss

We use AdaGrad to minimize the average weighted squared error in each
minibatch. The loss already accounts for the frequency of each pair,
so we visit each distinct pair once per epoch.

```{.python .input}
def train(net, data_iter, lr, num_epochs, x_max, alpha, device=d2l.try_gpu()):
    net.to(device)
    net.train()
    optimizer = torch.optim.Adagrad(net.parameters(), lr=lr)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss', xlim=[0, num_epochs])
    for epoch in range(num_epochs):
        timer = d2l.Timer()
        metric = d2l.Accumulator(2)  # Sum of losses, number of pairs
        for i, batch in enumerate(data_iter, 1):
            center, context, count = [x.to(device) for x in batch]
            optimizer.zero_grad()
            losses = GloVe(center, context, count.float(), *net, x_max, alpha)
            losses.mean().backward()
            optimizer.step()
            metric.add(losses.detach().sum(), losses.numel())
            if i % 50 == 0 or i == len(data_iter):
                animator.add(epoch + i / len(data_iter), (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.0f} pairs/sec on {device}')
```

```{.python .input}
lr, num_epochs = 0.1, 5
x_max, alpha = 100, 0.75
train(net, data_iter, lr, num_epochs, x_max, alpha)
```

## Applying the GloVe Model

The cooccurrence counts are symmetric, so the two sets of word vectors
play interchangeable roles in the objective. They need not be identical:
we initialized them independently. A common choice for the final word
vector is the sum $\mathbf{v}_i + \mathbf{u}_i$. We can use cosine
similarity to find words close to "chip" in this space.

```{.python .input}
@torch.no_grad()
def get_similar_tokens(query_token, k, embed_v, embed_u, vocab):
    W = embed_v.weight + embed_u.weight
    query = vocab[query_token]
    cos = F.cosine_similarity(W, W[query], dim=1)
    exclude = {query, vocab.unk}
    cos[list(exclude)] = -torch.inf
    for i in cos.topk(min(k, len(vocab) - len(exclude))).indices.tolist():
        print(f'cosine sim={cos[i]:.3f}: {vocab.idx_to_token[i]}')

get_similar_tokens('chip', 3, net[0], net[1], vocab)
```

## Summary

* GloVe learns word vectors and biases from distance-weighted cooccurrence
  counts. Only nonzero counts enter the loss.
* We can combine the center and context embeddings to compare words.

## Exercises

1. What happens to the counts for the tiny dataset if the window size is 1?
1. Compare the neighbors of "chip" using just the center vectors, just
   the context vectors, and their sum.
