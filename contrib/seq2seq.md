# Sequence to Sequence
:label:`sec_seq2seq`

The sequence-to-sequence (seq2seq) model uses an encoder–decoder architecture
to generate an output sequence from an input sequence, as illustrated in
:numref:`fig_seq2seq`. Both the encoder and the decoder use recurrent neural
networks (RNNs) to handle sequences of variable length. The final state of
the encoder initializes the decoder, passing information from the input
sequence to the output sequence.

![The sequence-to-sequence model architecture.](../img/seq2seq.svg)
:label:`fig_seq2seq`

:numref:`fig_seq2seq_details` shows the layers of the encoder and decoder.

![Layers in the encoder and the decoder.](../img/seq2seq-details.svg)
:label:`fig_seq2seq_details`

In this section we implement a seq2seq model and train it to translate
English sentences into French.

```{.python .input}
from dataclasses import dataclass
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from d2l import torch as d2l
```

## Encoder

The encoder transforms an input of variable length into a fixed-length
context vector $\mathbf{c}$. Suppose that we have an input sequence
$x_1, \ldots, x_T$, where $x_t$ is the $t^\mathrm{th}$ word. At time step
$t$, the RNN takes two vectors as input: the feature vector $\mathbf{x}_t$
of $x_t$ and the previous hidden state $\mathbf{h}_{t-1}$. Let $f$ denote
the transformation that produces the new hidden state:

$$\mathbf{h}_t = f(\mathbf{x}_t, \mathbf{h}_{t-1}).$$

The encoder summarizes the hidden states in the context vector
$\mathbf{c}$ using a function $q$:

$$\mathbf{c} = q(\mathbf{h}_1, \ldots, \mathbf{h}_T).$$

For example, if $q(\mathbf{h}_1, \ldots, \mathbf{h}_T) = \mathbf{h}_T$,
the context vector is the final hidden state.

So far we have described a unidirectional RNN, where each hidden state
depends only on the current and preceding inputs. We could also encode
the input with a bidirectional RNN. Here we use a multilayer unidirectional
LSTM, which maintains both a hidden state and a memory cell.

The encoder takes a matrix of source word indices of shape (batch size,
sequence length). An embedding layer maps the indices to feature vectors.
By default, `nn.LSTM` expects time steps on the first axis and initializes
both parts of its state to zero. When we supply valid lengths, we pack the
sequences so that each final state corresponds to the last real token,
not to padding. PyTorch expects these lengths on the CPU.

```{.python .input}
class Seq2SeqEncoder(d2l.Encoder):
    def __init__(self, vocab_size, embed_size, num_hiddens, num_layers,
                 dropout=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.LSTM(embed_size, num_hiddens, num_layers, dropout=dropout)

    def forward(self, X, valid_len=None):
        embs = self.embedding(X).transpose(0, 1)
        if valid_len is None:
            return self.rnn(embs)
        packed = pack_padded_sequence(embs, valid_len.cpu(), enforce_sorted=False)
        outputs, state = self.rnn(packed)
        outputs, _ = pad_packed_sequence(outputs, total_length=X.shape[1])
        return outputs, state
```

Let's create a minibatch of four sequences with seven time steps and use
two LSTM layers with 16 hidden units each. The top layer returns an output
of shape (number of time steps, batch size, number of hidden units).

```{.python .input}
encoder = Seq2SeqEncoder(vocab_size=10, embed_size=8, num_hiddens=16,
                         num_layers=2)
X = torch.zeros((4, 7), dtype=torch.long)
output, state = encoder(X)
output.shape
```

The LSTM state is a tuple containing the final hidden states and memory
cells for all layers. Both have shape (number of layers, batch size,
number of hidden units). In contrast, a GRU returns just a hidden state
tensor of this shape.

```{.python .input}
len(state), state[0].shape, state[1].shape
```

## Decoder
:label:`sec_seq2seq_decoder`

The context vector $\mathbf{c}$ encodes information about the input
$x_1, \ldots, x_T$. Suppose the target sequence is $y_1, \ldots, y_{T'}$.
At each time step $t'$, the conditional probability of $y_{t'}$ depends on
the previous output tokens and the context:

$$P(y_{t'} \mid y_1, \ldots, y_{t'-1}, \mathbf{c}).$$

We can use another RNN as the decoder. In general, its state update can
depend on the feature vector $\mathbf{y}_{t'-1}$ of the previous token,
the context vector $\mathbf{c}$, and the previous state
$\mathbf{s}_{t'-1}$:

$$\mathbf{s}_{t'} = g(\mathbf{y}_{t'-1}, \mathbf{c}, \mathbf{s}_{t'-1}).$$

In this implementation the context enters through the initial state:
we pass the encoder's final hidden states and memory cells directly to
the decoder. This requires the same number of layers and hidden units
in both LSTMs. After each time step a linear layer maps the decoder
output to one score (logit) per word in the target vocabulary.

```{.python .input}
class Seq2SeqDecoder(d2l.Decoder):
    def __init__(self, vocab_size, embed_size, num_hiddens, num_layers,
                 dropout=0):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_size)
        self.rnn = nn.LSTM(embed_size, num_hiddens, num_layers, dropout=dropout)
        self.dense = nn.Linear(num_hiddens, vocab_size)

    def init_state(self, enc_outputs, *args):
        return enc_outputs[1]

    def forward(self, X, state):
        embs = self.embedding(X).transpose(0, 1)
        outputs, state = self.rnn(embs, state)
        return self.dense(outputs).transpose(0, 1), state
```

With the same hyperparameters as the encoder, the decoder returns
logits of shape (batch size, sequence length, vocabulary size).

```{.python .input}
decoder = Seq2SeqDecoder(vocab_size=10, embed_size=8,
                         num_hiddens=16, num_layers=2)
state = decoder.init_state(encoder(X))
out, state = decoder(X, state)
out.shape, len(state), state[0].shape, state[1].shape
```

## The Loss Function

As in language modeling, we use cross-entropy to compare the predicted
distribution at each time step with the target word. We pad sentences
to make them the same length, but we do not want the model to learn to
predict padding.

Given valid lengths `valid_len`, `d2l.sequence_mask` sets
`X[i, valid_len[i]:]` to zero in place for each sequence $i$.

```{.python .input}
X = torch.tensor([[1, 2, 3], [4, 5, 6]])
d2l.sequence_mask(X, torch.tensor([1, 2]))
```

For a higher-dimensional tensor, the mask applies to all remaining axes.
We can also specify another fill value, such as $-1$.

```{.python .input}
X = torch.ones((2, 3, 4))
d2l.sequence_mask(X, torch.tensor([1, 2]), value=-1)
```

`F.cross_entropy` expects the class axis second. With `reduction='none'`,
it returns one loss per target token. We zero out the padded positions
and average over the full sequence width to get a loss per example.

```{.python .input}
class MaskedSoftmaxCELoss(nn.Module):
    def forward(self, pred, label, valid_len):
        # pred: (batch_size, seq_len, vocab_size); label: (batch_size, seq_len)
        losses = F.cross_entropy(pred.transpose(1, 2), label, reduction='none')
        weights = d2l.sequence_mask(torch.ones_like(losses), valid_len)
        return (losses * weights).mean(dim=1)
```

For a sanity check, we create three identical sequences and keep four,
two, and zero tokens, respectively. The first loss should be twice the
second, and the last loss should be zero.

```{.python .input}
loss = MaskedSoftmaxCELoss()
loss(torch.ones((3, 4, 10)), torch.ones((3, 4), dtype=torch.long),
     torch.tensor([4, 2, 0]))
```

## Training
:label:`sec_seq2seq_training`

The translation data loader supplies the target tokens, including the
end-of-sequence token `<eos>` when there is room, but no beginning-of-sequence
token `<bos>`. To predict $y_1,\ldots,y_n$, we feed the decoder `<bos>`,
$y_1,\ldots,y_{n-1}$. Providing the previous ground-truth token during
training is called *teacher forcing*.

`d2l.EncoderDecoder` connects the encoder and decoder and returns just
the logits. To report the loss per valid target token, we undo the
average over the padded width and divide the total loss by the number
of valid tokens. We clip the gradient norm before each Adam update.

```{.python .input}
def train_s2s_ch9(model, data_iter, lr, num_epochs, tgt_vocab, device):
    for param in model.parameters():
        if param.ndim > 1:
            nn.init.xavier_uniform_(param)
        else:
            nn.init.zeros_(param)
    model.to(device)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss = MaskedSoftmaxCELoss()
    animator = d2l.Animator(xlabel='epoch', ylabel='loss', xlim=[0, num_epochs])
    for epoch in range(1, num_epochs + 1):
        timer = d2l.Timer()
        metric = d2l.Accumulator(2)  # Sum of losses, number of valid tokens
        for X, X_vlen, Y, Y_vlen in data_iter:
            X, Y, Y_vlen = X.to(device), Y.to(device), Y_vlen.to(device)
            bos = torch.full_like(Y[:, :1], tgt_vocab['<bos>'])
            dec_input = torch.cat((bos, Y[:, :-1]), dim=1)
            optimizer.zero_grad()
            Y_hat = model(X, dec_input, X_vlen)
            total = loss(Y_hat, Y, Y_vlen).sum() * Y.shape[1]
            num_tokens = Y_vlen.sum()
            (total / num_tokens).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1)
            optimizer.step()
            metric.add(total.detach(), num_tokens)
        if epoch % 10 == 0 or epoch == num_epochs:
            animator.add(epoch, (metric[0] / metric[1],))
    print(f'loss {metric[0] / metric[1]:.3f}, '
          f'{metric[1] / timer.stop():.0f} tokens/sec on {device}')
```

Now we can load the translation data, create the model, and train it.

```{.python .input}
embed_size, num_hiddens, num_layers, dropout = 32, 32, 2, 0.0
batch_size, num_steps = 64, 10
lr, num_epochs, device = 0.005, 300, d2l.try_gpu()

train_iter, src_vocab, tgt_vocab = d2l.load_data_nmt(batch_size, num_steps)
encoder = Seq2SeqEncoder(
    len(src_vocab), embed_size, num_hiddens, num_layers, dropout)
decoder = Seq2SeqDecoder(
    len(tgt_vocab), embed_size, num_hiddens, num_layers, dropout)
model = d2l.EncoderDecoder(encoder, decoder)
train_s2s_ch9(model, train_iter, lr, num_epochs, tgt_vocab, device)
```

## Predicting

At prediction time we still start with `<bos>`, but the ground-truth
tokens are unavailable. *Greedy search* feeds the most likely prediction
back into the decoder at each step, as in :numref:`fig_seq2seq_predict`.

![Predicting a sequence with greedy search.](../img/seq2seq-predict.svg)
:label:`fig_seq2seq_predict`

What if a less likely first word leads to a better translation? *Beam
search* keeps several candidate sequences at each step. Each node records
the decoder state, the last token, and a link to the previous node.
We sum the conditional log probabilities along a path and divide by the
number of predicted tokens to compare paths of different lengths.

```{.python .input}
@dataclass
class BeamSearchNode:
    state: tuple
    previous: 'BeamSearchNode | None'
    token: int
    log_prob: float
    length: int

    def score(self):
        return self.log_prob / max(1, self.length)
```

We keep completed candidates without expanding them and stop when all
remaining candidates end in `<eos>` or we reach `num_steps`. In either
case, we trace the best path back to the start. A beam width of 1 gives
greedy search.

```{.python .input}
@torch.no_grad()
def predict_s2s_ch9_beam(model, src_sentence, src_vocab, tgt_vocab, num_steps,
                         beam_width, device):
    model.eval()
    tokens = d2l.preprocess_nmt(src_sentence).split()
    X, valid_len = d2l.build_array_nmt([tokens], src_vocab, num_steps)
    enc_outputs = model.encoder(X.to(device), valid_len)
    state = model.decoder.init_state(enc_outputs, valid_len)
    bos, eos, pad = tgt_vocab[['<bos>', '<eos>', '<pad>']]
    beam = [BeamSearchNode(state, None, bos, 0.0, 0)]
    for _ in range(num_steps):
        candidates = []
        for node in beam:
            if node.token == eos:
                candidates.append(node)
                continue
            dec_X = torch.tensor([[node.token]], device=device)
            logits, state = model.decoder(dec_X, node.state)
            log_probs = F.log_softmax(logits[0, 0], dim=0)
            log_probs[[bos, pad]] = -torch.inf
            values, indices = log_probs.topk(min(beam_width, len(tgt_vocab) - 2))
            for log_p, token in zip(values.tolist(), indices.tolist()):
                candidates.append(BeamSearchNode(
                    state, node, token, node.log_prob + log_p, node.length + 1))
        beam = sorted(candidates, key=BeamSearchNode.score, reverse=True)[:beam_width]
        if all(node.token == eos for node in beam):
            break
    node = beam[0]
    words = []
    while node.previous is not None:
        if node.token != eos:
            words.append(tgt_vocab.idx_to_token[node.token])
        node = node.previous
    return ' '.join(reversed(words))
```

Compare greedy search with a beam of three candidates.

```{.python .input}
for sentence in ['Go .', 'Wow !', "I'm OK .", 'I won !']:
    for width in (1, 3):
        translation = predict_s2s_ch9_beam(
            model, sentence, src_vocab, tgt_vocab, num_steps, width, device)
        print(f'{sentence} => {translation} (beam width {width})')
```

## Summary

* A seq2seq model uses an encoder and a decoder to generate an output
  sequence from an input sequence.
* With multilayer LSTMs, the encoder passes both hidden states and memory
  cells to the decoder.
* Teacher forcing uses the previous target token during training. Greedy
  and beam search use the model's predictions instead.

## Exercises

1. What are some uses of seq2seq besides neural machine translation?
1. What happens if an input sequence is longer than `num_steps`?
1. What might happen if we do not mask the padding tokens in the loss?

## [Discussions](https://discuss.d2l.ai/t/1062)
