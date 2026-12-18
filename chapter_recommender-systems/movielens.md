#  The MovieLens Dataset

There are a number of datasets that are available for recommendation research. Amongst them, the [MovieLens](https://movielens.org/) dataset is probably one of the more popular ones. MovieLens is a non-commercial web-based movie recommender system. It is created in 1997 and run by GroupLens, a research lab at the University of Minnesota, in order to gather movie rating data for research purposes.  MovieLens data has been critical for several research studies including personalized recommendation and social psychology.


## Getting the Data


The MovieLens dataset is hosted by the [GroupLens](https://grouplens.org/datasets/movielens/) website. Several versions are available. We will use the MovieLens 100K dataset :cite:`Herlocker.Konstan.Borchers.ea.1999`.  This dataset is comprised of $100,000$ ratings, ranging from 1 to 5 stars, from 943 users on 1682 movies. It has been cleaned up so that each user has rated at least 20 movies. Some simple demographic information such as age, gender, genres for the users and items are also available. We can download [ml-100k.zip](https://files.grouplens.org/datasets/movielens/ml-100k.zip) and extract `u.data`, which contains all $100,000$ ratings in tab-separated format. The [README](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt) describes the other files in the archive.

To begin with, let's import the packages required to run this section's experiments.

```{.python .input}
import os
import numpy as np
import pandas as pd
import torch
from d2l import torch as d2l
```

Then, we download the MovieLens 100k dataset and load the interactions as `DataFrame`.

```{.python .input}
#@save
d2l.DATA_HUB['ml-100k'] = (
    'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
    'cd4dcac4241c8a4ad7badc7ca635da8a69dddb83')
```

```{.python .input}
#@save
def read_data_ml100k():
    data_dir = d2l.download_extract('ml-100k')
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    data = pd.read_csv(os.path.join(data_dir, 'u.data'), sep='\t',
                       names=names, engine='python')
    num_users = data.user_id.unique().shape[0]
    num_items = data.item_id.unique().shape[0]
    return data, num_users, num_items
```

## Statistics of the Dataset

Let's load up the data and inspect the first five records manually. It is an effective way to learn the data structure and verify that they have been loaded properly.

```{.python .input}
data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f'number of users: {num_users}, number of items: {num_items}')
print(f'matrix sparsity: {sparsity:f}')
print(data.head(5))
```

We can see that each line consists of four columns, including "user id" 1-943, "item id" 1-1682, "rating" 1-5 and "timestamp". We can construct an interaction matrix of size $n \times m$, where $n$ and $m$ are the number of users and the number of items respectively. This dataset only records the existing ratings, so we can also call it rating matrix and we will use interaction matrix and rating matrix interchangeably in case that the values of this matrix represent exact ratings. Most of the values in the rating matrix are unknown as users have not rated the majority of movies. We also show the sparsity of this dataset. The sparsity is defined as `1 - number of nonzero entries / ( number of users * number of items)`. Clearly, the interaction matrix is extremely sparse (i.e., sparsity = 93.695%). Real world datasets may suffer from a greater extent of sparsity and has been a long-standing challenge in building recommender systems. A viable solution is to use additional side information such as user/item features to alleviate the sparsity.

We then plot the distribution of the count of different ratings. As expected, it appears to be a normal distribution, with most ratings centered at 3-4.

```{.python .input}
d2l.plt.hist(data['rating'], bins=5, ec='black')
d2l.plt.xlabel('Rating')
d2l.plt.ylabel('Count')
d2l.plt.title('Distribution of Ratings in MovieLens 100K')
d2l.plt.show()
```

## Splitting the dataset

We split the dataset into training and test sets. The following function provides two split modes including `random` and `seq-aware`. In the `random` mode, the function splits the 100k interactions randomly without considering timestamp and uses the 90% of the data as training samples and the rest 10% as test samples by default. In the `seq-aware` mode, we leave out the item that a user rated most recently for test, and users' historical interactions as training set.  User historical interactions are sorted from oldest to newest based on timestamp. This mode will be used in the sequence-aware recommendation section.

```{.python .input}
#@save
def split_data_ml100k(data, num_users, num_items,
                      split_mode='random', test_ratio=0.1):
    """Split the dataset in random mode or seq-aware mode."""
    if split_mode == 'seq-aware':
        data = data.sort_values(['user_id', 'timestamp'])
        # Keep the last interaction of each user for testing.
        train_mask = data.duplicated('user_id', keep='last')
    else:
        train_mask = np.random.rand(len(data)) < 1 - test_ratio
    return data[train_mask], data[~train_mask]
```

Note that it is good practice to use a validation set in practice, apart from only a test set. However, we omit that for the sake of brevity. In this case, our test set can be regarded as our held-out validation set.

## Loading the data

After splitting the dataset, we convert the user and item IDs to zero-based indices for embedding lookups. For `explicit` feedback we store ratings in a tensor with one row per item and one column per user. This is the transpose of the user-item matrix, so we can easily load minibatches of items for AutoRec. Zeros denote missing ratings. For `implicit` feedback we count any rating as an interaction and keep a list of items for each user, in the order in which they appear in the data.

```{.python .input}
#@save
def load_data_ml100k(data, num_users, num_items, feedback='explicit'):
    users = (data.user_id - 1).tolist()
    items = (data.item_id - 1).tolist()
    if feedback == 'explicit':
        scores = data.rating.tolist()
        inter = torch.zeros((num_items, num_users))
        inter[items, users] = torch.tensor(scores, dtype=torch.float32)
    else:
        scores, inter = [1] * len(data), {}
        for user, item in zip(users, items):
            inter.setdefault(user, []).append(item)
    return users, items, scores, inter
```

Finally, we combine these steps for use in the next section. We pass integer indices and floating-point targets to `d2l.load_array`, which wraps the tensors in a `TensorDataset` and a `DataLoader`. We shuffle only the training set and keep the last minibatch even if it is smaller than `batch_size`.

```{.python .input}
#@save
def split_and_load_ml100k(split_mode='seq-aware', feedback='explicit',
                          test_ratio=0.1, batch_size=256):
    data, num_users, num_items = read_data_ml100k()
    train_data, test_data = split_data_ml100k(
        data, num_users, num_items, split_mode, test_ratio)

    def data_iter(frame, is_train):
        users, items, scores, _ = load_data_ml100k(
            frame, num_users, num_items, feedback)
        tensors = (torch.tensor(users, dtype=torch.long),
                   torch.tensor(items, dtype=torch.long),
                   torch.tensor(scores, dtype=torch.float32))
        return d2l.load_array(tensors, batch_size, is_train)

    train_iter = data_iter(train_data, True)
    test_iter = data_iter(test_data, False)
    return num_users, num_items, train_iter, test_iter
```

## Summary

* MovieLens datasets are widely used for recommendation research. It is public available and free to use.
* We define functions to download and preprocess the MovieLens 100k dataset for further use in later sections.


## Exercises

* What other similar recommendation datasets can you find?
* Go through the [https://movielens.org/](https://movielens.org/) site for more information about MovieLens.

[Discussions](https://discuss.d2l.ai/t/399)
