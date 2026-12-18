# Finding Synonyms and Analogies
:label:`sec_synonyms`

In :numref:`sec_word2vec_pretraining` we trained a word2vec model on a
small dataset and searched for synonyms using the cosine similarity of
word vectors. In practice, word vectors pretrained on a large corpus can
often be applied to downstream natural language processing tasks. Here we
use these pretrained vectors to find synonyms and analogies.

```{.python .input}
import os
import matplotlib.pyplot as plt
import torch
from d2l import torch as d2l
```

## Using Pretrained Word Vectors

The [GloVe website](https://nlp.stanford.edu/projects/glove/) provides
pretrained vectors of several dimensions. The
[fastText website](https://fasttext.cc/) offers embeddings in multiple
languages. Here we list three GloVe models and the 300-dimensional
English fastText model `wiki.en`. The `d2l` package already registers
the download locations and checksums for these files.

```{.python .input}
for name in ['glove.6b.50d', 'glove.6b.100d', 'glove.42b.300d', 'wiki.en']:
    print(name, d2l.DATA_HUB[name][0])
```

Let's implement a `TokenEmbedding` class to load either format. Each
line of `vec.txt` contains a token followed by the coordinates of its
vector. The optional fastText header gives the vocabulary size and
vector dimension instead. We reserve the first row for a zero vector
representing unknown words.

```{.python .input}
class TokenEmbedding:
    def __init__(self, embedding_name):
        self.idx_to_token, self.idx_to_vec = self._load_embedding(embedding_name)
        self.unknown_idx = 0
        self.token_to_idx = {token: i for i, token in enumerate(self.idx_to_token)}

    def _load_embedding(self, embedding_name):
        tokens, vectors = ['<unk>'], []
        data_dir = d2l.download_extract(embedding_name)
        with open(os.path.join(data_dir, 'vec.txt'), encoding='utf-8') as f:
            for line in f:
                fields = line.rstrip().split(' ')
                if len(fields) <= 2:  # Skip the fastText header and blank lines
                    continue
                tokens.append(fields[0])
                vectors.append([float(x) for x in fields[1:]])
        vectors.insert(0, [0.] * len(vectors[0]))
        return tokens, torch.tensor(vectors, dtype=torch.float32)

    def __getitem__(self, tokens):
        indices = [self.token_to_idx.get(token, self.unknown_idx)
                   for token in tokens]
        return self.idx_to_vec[indices]

    def __len__(self):
        return len(self.idx_to_token)
```

We use 50-dimensional GloVe embeddings pretrained on Wikipedia and
Gigaword. The first time we create the instance, the embedding file is
downloaded automatically.

```{.python .input}
glove_6b50d = TokenEmbedding('glove.6b.50d')
```

The dictionary contains $400{,}000$ words and a special unknown token.

```{.python .input}
len(glove_6b50d)
```

We can look up a word's index and recover the word from its index.

```{.python .input}
idx = glove_6b50d.token_to_idx['beautiful']
idx, glove_6b50d.idx_to_token[idx]
```

## Applying Pretrained Word Vectors

### Finding Synonyms

We use cosine similarity to find the $k$ nearest neighbors of a query
vector $\mathbf{x}$. Each row of `W` represents one word. A matrix–vector
product computes all the dot products at once. We bound the denominator
away from zero and exclude any specified rows before ranking the results.
We will reuse this search for analogies.

```{.python .input}
def knn(W, x, k, exclude=()):
    x = x.reshape(-1)
    norms = torch.linalg.vector_norm(W, dim=1) * torch.linalg.vector_norm(x)
    cos = (W @ x) / norms.clamp_min(1e-9)
    exclude = set(exclude)
    cos[list(exclude)] = -torch.inf
    values, indices = cos.topk(min(k, len(W) - len(exclude)))
    return indices, values
```

When looking for synonyms we exclude the query itself and the unknown
token. Excluding the query by index also works when two words have
identical vectors.

```{.python .input}
def get_similar_tokens(query_token, k, embed):
    query = embed.token_to_idx[query_token]
    topk, cos = knn(embed.idx_to_vec, embed[[query_token]], k,
                    exclude=[query, embed.unknown_idx])
    for i, score in zip(topk.tolist(), cos.tolist()):
        print(f'cosine sim={score:.3f}: {embed.idx_to_token[i]}')
```

Let's find the three nearest neighbors of "chip".

```{.python .input}
get_similar_tokens('chip', 3, glove_6b50d)
```

Next, we search for synonyms of "baby" and "beautiful".

```{.python .input}
get_similar_tokens('baby', 3, glove_6b50d)
```

```{.python .input}
get_similar_tokens('beautiful', 3, glove_6b50d)
```

### Finding Analogies

Consider the analogy "man is to woman as son is to daughter." In general,
given the first three words in $a : b :: c : d$, we want to find $d$.
If the relationship between the first two words is represented by the
offset $\mathrm{vec}(b)-\mathrm{vec}(a)$, adding this offset to
$\mathrm{vec}(c)$ gives a query vector for the missing word. We look
for the word whose vector is most similar to this query.

```{.python .input}
def get_analogy(token_a, token_b, token_c, embed):
    a, b, c = embed[[token_a, token_b, token_c]]
    topk, _ = knn(embed.idx_to_vec, c + b - a, 1, exclude=[embed.unknown_idx])
    return embed.idx_to_token[topk.item()]
```

Try the example above.

```{.python .input}
get_analogy('man', 'woman', 'son', glove_6b50d)
```

Capital and country: "beijing" is to "china" as "tokyo" is to "japan".

```{.python .input}
get_analogy('beijing', 'china', 'tokyo', glove_6b50d)
```

Adjective and superlative: "bad" is to "worst" as "big" is to "biggest".

```{.python .input}
get_analogy('bad', 'worst', 'big', glove_6b50d)
```

Present and past tense: "do" is to "did" as "go" is to "went".

```{.python .input}
get_analogy('do', 'did', 'go', glove_6b50d)
```

### Visualizing Word Pairs

We can visualize the offsets using principal component analysis (PCA).
After subtracting the mean vector, we project the words onto the first
two right singular vectors of the centered matrix. Each line in the plot
connects the two words of a pair.

```{.python .input}
def visualization(token_pairs, embed):
    vectors = torch.cat([embed[pair] for pair in token_pairs])
    centered = vectors - vectors.mean(dim=0)
    _, _, Vh = torch.linalg.svd(centered, full_matrices=False)
    points = (centered @ Vh[:2].T).reshape(-1, 2, 2)
    plt.figure(figsize=(7, 5))
    for pair, coords in zip(token_pairs, points.tolist()):
        (x1, y1), (x2, y2) = coords
        plt.plot([x1, x2], [y1, y2], 'o-')
        plt.annotate(pair[0], xy=(x1, y1))
        plt.annotate(pair[1], xy=(x2, y2))
    plt.show()
```

```{.python .input}
token_pairs = [['man', 'woman'], ['son', 'daughter'], ['king', 'queen'],
               ['uncle', 'aunt'], ['sir', 'madam'], ['sister', 'brother']]
visualization(token_pairs, glove_6b50d)
```

## Summary

* Word vectors pretrained on a large corpus can often be applied to
  downstream natural language processing tasks.
* We can use cosine similarity to search for synonyms and vector offsets
  to form queries for analogies.

## Exercises

1. Try the same examples with `TokenEmbedding('wiki.en')`.
1. If the dictionary is extremely large, how can we accelerate the search
   for synonyms and analogies?

## [Discussions](https://discuss.d2l.ai/t/1336)
