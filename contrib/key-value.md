# Distributed Key-Value Store
:label:`sec_key_value`

A key-value store lets workers share data. For example, each worker can
*push* its gradients to a common key and *pull* the updated parameters.
In a distributed system, the workers might run on different GPUs or
computers. Here we implement the same operations locally with PyTorch
tensors so we can observe each update without starting multiple processes.

## Initialization

We will associate an integer key with a tensor, such as the following
two-by-three matrix.

```{.python .input}
import torch
```

```{.python .input}
torch.ones((2, 3))
```

Our store keeps a private copy of each initial tensor. A push combines
contributions on the device of the stored tensor. A pull copies the result
into one or more caller-provided tensors. A list of keys specifies a
separate operation for each key, whereas a list of tensors for *one* key
specifies the contributions or destinations of several workers.

```{.python .input}
class KVStore:
    """A synchronous, in-process key-value store for tensors."""
    def __init__(self):
        self.values = {}
        self.updater = None

    def init(self, key, value):
        """Initialize each key with an independent copy of its value."""
        if isinstance(key, (list, tuple)):
            for k, v in zip(key, value, strict=True):
                self.init(k, v)
        else:
            self.values[key] = value.detach().clone()

    def set_updater(self, updater):
        """Register a function that updates the stored tensor in place."""
        self.updater = updater

    @torch.no_grad()
    def push(self, key, value):
        """Sum worker contributions before applying one update per key."""
        if isinstance(key, (list, tuple)):
            for k, v in zip(key, value, strict=True):
                self.push(k, v)
            return
        stored = self.values[key]
        inputs = value if isinstance(value, (list, tuple)) else [value]
        total = torch.zeros_like(stored)
        for x in inputs:
            if x.shape != stored.shape:
                raise ValueError('Each input must match the stored shape')
            total.add_(x.to(stored))
        if self.updater is None:
            stored.copy_(total)
        else:
            self.updater(key, total, stored)

    @torch.no_grad()
    def pull(self, key, out):
        """Copy a value to every destination, possibly on other devices."""
        if isinstance(key, (list, tuple)):
            for k, dest in zip(key, out, strict=True):
                self.pull(k, dest)
            return
        outputs = out if isinstance(out, (list, tuple)) else [out]
        for dest in outputs:
            dest.copy_(self.values[key])

help(KVStore)
```

Let's initialize key 3 with a tensor of twos and pull it into `a`.

```{.python .input}
kv = KVStore()
shape = (2, 3)
kv.init(3, torch.full(shape, 2.0))
a = torch.zeros(shape)
kv.pull(3, out=a)
print(a)
```

## Push, Aggregate, and Update

By default, pushing a new tensor with the same shape replaces the value
at the key.

```{.python .input}
kv.push(3, torch.full(shape, 8.0))
kv.pull(3, out=a)
print(a)
```

Now four workers each push a tensor of ones in a single call. The store
sums their contributions before replacing the stored value, so we get
fours, not twelves. We simulate all four workers on the CPU; on a machine
with GPUs, we could also include devices such as `torch.device('cuda:0')`.

```{.python .input}
devices = [torch.device('cpu')] * 4
b = [torch.ones(shape, device=device) for device in devices]
kv.push(3, b)
kv.pull(3, out=a)
print(a)
```

We can change how the store combines the incoming sum with its current
value by registering an *updater*. Registering the function alone does
not change the stored value.

```{.python .input}
def update(key, incoming, stored):
    print(f'update on key: {key}')
    stored.add_(incoming, alpha=2)

kv.set_updater(update)
kv.pull(3, out=a)
print(a)
```

The next push adds twice the incoming value to the stored value, giving
$4 + 2 \times 1 = 6$.

```{.python .input}
kv.push(3, torch.ones(shape))
kv.pull(3, out=a)
print(a)
```

## Pull

To distribute the updated value to all four workers, pass a list of
destination tensors to `pull`.

```{.python .input}
b = [torch.zeros(shape, device=device) for device in devices]
kv.pull(3, out=b)
print(b[1])
```

## Handling a List of Key-Value Pairs

For a single worker, we supply one tensor per key. Our updater is still
active, so each value becomes $1 + 2 \times 1 = 3$.

```{.python .input}
keys = [5, 7, 9]
kv.init(keys, [torch.ones(shape) for _ in keys])
kv.push(keys, [torch.ones(shape) for _ in keys])
b = [torch.zeros(shape) for _ in keys]
kv.pull(keys, out=b)
print(b[1])
```

For multiple workers, the outer list indexes keys and the inner lists
index workers. Each key now receives four contributions, so the updated
value is $3 + 2 \times 4 = 11$ on every worker.

```{.python .input}
b = [[torch.ones(shape, device=device) for device in devices] for _ in keys]
kv.push(keys, b)
kv.pull(keys, out=b)
print(b[1][1])
```
