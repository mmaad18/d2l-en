# Pretraining fastText
:label:`sec_fasttext_pretraining`

In :numref:`sec_word2vec`, we represented each word by a separate vector.
Here we train a variant of the skip-gram model using the subwords introduced
in :numref:`sec_fasttext`. In this example, both center and context words
share information with other words through their character $n$-grams.

```{.python .input}
from functools import partial
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader
from d2l import torch as d2l
```

## From Words to Subwords

We mark the beginning and end of a word with `<` and `>` and keep the
whole marked word along with its distinct character $n$-grams of lengths
3 through 6. For instance, `chip` and `chips` share the prefix `<ch`,
but only the first word ends in `ip>`. We leave special tokens intact.

```{.python .input}
def compute_subword(token):
    if token.startswith('<') and token.endswith('>'):
        return [token]
    word = '<' + token + '>'
    subwords = [word]
    for n in range(3, 7):
        subwords.extend(word[i:i+n] for i in range(len(word) - n + 1))
    return list(dict.fromkeys(subwords))  # Keep the whole word first

compute_subword('chip')
```

Word indices and subword indices belong to different vocabularies. We
reserve a padding index in the subword vocabulary and store up to 64
subword indices for each word. This lets us transform an entire minibatch
of word indices by indexing a single table.

```{.python .input}
def token_transform(token, subword_to_idx):
    indices = [subword_to_idx[s] for s in compute_subword(token)]
    return d2l.truncate_pad(indices, 64, subword_to_idx['<pad>'])

def get_subword_map(vocab):
    subword_to_idx = {'<pad>': 0}
    for token in vocab.idx_to_token:
        for subword in compute_subword(token):
            subword_to_idx.setdefault(subword, len(subword_to_idx))
    rows = [token_transform(token, subword_to_idx)
            for token in vocab.idx_to_token]
    return torch.tensor(rows), subword_to_idx
```

As in :numref:`sec_word2vec_data`, we group each center word with its
context words and noise words. `d2l.batchify` pads these lists to the
same length and returns a mask and binary labels. We replace the padded
word positions with the padding token before looking up their subwords.

```{.python .input}
def batchify(data, vocab, subword_map):
    centers, contexts_negatives, masks, labels = d2l.batchify(data)
    contexts_negatives[masks == 0] = vocab['<pad>']
    return (subword_map[centers], subword_map[contexts_negatives],
            masks, labels.float())
```

We build the vocabulary from the Penn Treebank (PTB) dataset, subsample
frequent words, and sample noise words using the original word counts.

```{.python .input}
def load_data_ptb(batch_size, max_window_size, num_noise_words):
    sentences = d2l.read_ptb()
    vocab = d2l.Vocab(sentences, min_freq=10, reserved_tokens=['<pad>'])
    subsampled, counter = d2l.subsample(sentences, vocab)
    corpus = [vocab[line] for line in subsampled]
    centers, contexts = d2l.get_centers_and_contexts(corpus, max_window_size)
    negatives = d2l.get_negatives(contexts, vocab, counter, num_noise_words)
    subword_map, subword_to_idx = get_subword_map(vocab)
    collate = partial(batchify, vocab=vocab, subword_map=subword_map)
    data_iter = DataLoader(list(zip(centers, contexts, negatives)),
                           batch_size, shuffle=True, collate_fn=collate)
    return data_iter, vocab, subword_to_idx
```

```{.python .input}
batch_size, max_window_size, num_noise_words = 512, 5, 5
data_iter, vocab, subword_to_idx = load_data_ptb(
    batch_size, max_window_size, num_noise_words)
```

```{.python .input}
names = ['centers', 'contexts_negatives', 'masks', 'labels']
for name, data in zip(names, next(iter(data_iter))):
    print(name, 'shape:', data.shape)
```

## The Skip-Gram Model

### Embedding Layer

Each row of the weight matrix of `nn.Embedding` is a learnable vector.
For example, an embedding layer with 20 entries and 4-dimensional vectors
has the following weights.

```{.python .input}
embed = nn.Embedding(num_embeddings=20, embedding_dim=4)
embed.weight
```

### Skip-Gram Forward Calculation

The center indices have shape (batch size, 1, 64) and the context and
noise indices have shape (batch size, `max_len`, 64). We average the
subword vectors of each word, ignoring padding. `F.embedding_bag` does
this without materializing a separate vector for every padded position.
It expects one row per word, so we flatten the first two axes for the
lookup and restore them afterwards.

```{.python .input}
def word_vectors(indices, embed, padding):
    rows = indices.reshape(-1, indices.shape[-1])
    vectors = F.embedding_bag(rows, embed.weight, mode='mean',
                              padding_idx=padding)
    return vectors.reshape(*indices.shape[:-1], embed.embedding_dim)

def skip_gram(center, contexts_and_negatives, embed_v, embed_u, padding):
    v = word_vectors(center, embed_v, padding)
    u = word_vectors(contexts_and_negatives, embed_u, padding)
    return torch.bmm(v, u.transpose(1, 2))
```

Each output is the inner product of a center vector and a context or
noise vector. Verify that the shape is (batch size, 1, `max_len`).

```{.python .input}
padding = subword_to_idx['<pad>']
skip_gram(torch.ones((2, 1, 64), dtype=torch.long),
          torch.ones((2, 6, 64), dtype=torch.long), embed, embed, padding).shape
```

## Training

### Binary Cross-Entropy Loss

Negative sampling treats each context word as a positive example and each
noise word as a negative example. `BCEWithLogitsLoss` combines the sigmoid
and binary cross-entropy operations. We request a loss for every position
so we can mask out padding in the lists of context and noise words.

```{.python .input}
loss = nn.BCEWithLogitsLoss(reduction='none')
```

The following examples have identical logits and labels, but the second
mask discards half the losses. Averaging over all four positions gives
different results.

```{.python .input}
pred = torch.full((2, 4), 0.5)
label = torch.tensor([[1., 0., 1., 0.]] * 2)
mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
(loss(pred, label) * mask).mean(dim=1)
```

Instead, we divide each sum by the number of valid positions.

```{.python .input}
def masked_loss(pred, label, mask):
    return (loss(pred, label) * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)

masked_loss(pred, label, mask)
```

### Initializing Model Parameters

We use separate subword embedding tables for center and context words.
`nn.ModuleList` registers both tables without applying one after the other.

```{.python .input}
embed_size = 100
net = nn.ModuleList([nn.Embedding(len(subword_to_idx), embed_size,
                                  padding_idx=padding) for _ in range(2)])
```

### Training with Negative Sampling

We minimize the average of the normalized losses over the center words
in each minibatch.

```{.python .input}
def train(net, data_iter, lr, num_epochs, device=d2l.try_gpu()):
    net.to(device)
    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=lr)
    animator = d2l.Animator(xlabel='epoch', ylabel='loss', xlim=[0, num_epochs])
    for epoch in range(num_epochs):
        timer = d2l.Timer()
        metric = d2l.Accumulator(2)  # Sum of losses, number of center words
        for i, batch in enumerate(data_iter, 1):
            center, context_negative, mask, label = [x.to(device) for x in batch]
            optimizer.zero_grad()
            pred = skip_gram(center, context_negative, net[0], net[1],
                             net[0].padding_idx)
            losses = masked_loss(pred.squeeze(1), label, mask)
            losses.mean().backward()
            optimizer.step()
            metric.add(losses.detach().sum(), losses.numel())
            if i % 50 == 0 or i == len(data_iter):
                animator.add(epoch + i / len(data_iter), (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.0f} tokens/sec on {device}')
```

```{.python .input}
lr, num_epochs = 0.01, 5
train(net, data_iter, lr, num_epochs)
```

## Finding Similar Words

We must compose the query vector from its subwords just as we did during
training. A word index alone does not identify a row in the subword
embedding table. We rank the other words by cosine similarity, excluding
the query and the special tokens.

```{.python .input}
@torch.no_grad()
def get_similar_tokens(query_token, k, embed, vocab, subword_to_idx):
    rows = [token_transform(token, subword_to_idx)
            for token in vocab.idx_to_token]
    indices = torch.tensor(rows, device=embed.weight.device)
    W = word_vectors(indices, embed, subword_to_idx['<pad>'])
    query = vocab[query_token]
    cos = F.cosine_similarity(W, W[query], dim=1)
    exclude = {query, vocab.unk, vocab['<pad>']}
    cos[list(exclude)] = -torch.inf
    for i in cos.topk(min(k, len(vocab) - len(exclude))).indices.tolist():
        print(f'cosine sim={cos[i]:.3f}: {vocab.idx_to_token[i]}')
```

```{.python .input}
get_similar_tokens('chip', 3, net[0], vocab, subword_to_idx)
```
