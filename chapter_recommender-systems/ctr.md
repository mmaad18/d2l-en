# Feature-Rich Recommender Systems

Interaction data is the most basic indication of users' preferences and interests. It plays a critical role in former introduced models. Yet, interaction data is usually extremely sparse and can be noisy at times. To address this issue, we can integrate side information such as features of items, profiles of users, and even in which context that the interaction occurred into the recommendation model. Utilizing these features are helpful in making recommendations in that these features can be an effective predictor of users interests especially when interaction data is lacking. As such, it is essential for recommendation models also have the capability to deal with those features and give the model some content/context awareness. To demonstrate this type of recommendation models, we introduce another task on click-through rate (CTR) for online advertisement recommendations :cite:`McMahan.Holt.Sculley.ea.2013` and present an anonymous advertising dataset. Targeted advertisement services have attracted widespread attention and are often framed as recommendation engines. Recommending advertisements that match users' personal taste and interest is important for click-through rate improvement.


Digital marketers use online advertising to display advertisements to customers. Click-through rate is a metric that measures the number of clicks advertisers receive on their ads per number of impressions and it is expressed as a percentage calculated with the formula: 

$$ \textrm{CTR} = \frac{\#\textrm{Clicks}} {\#\textrm{Impressions}} \times 100 \% .$$

Click-through rate is an important signal that indicates the effectiveness of prediction algorithms. Click-through rate prediction is a task of predicting the likelihood that something on a website will be clicked. Models on CTR prediction can not only be employed in targeted advertising systems but also in general item (e.g., movies, news, products) recommender systems, email campaigns, and even search engines. It is also closely related to user satisfaction, conversion rate, and can be helpful in setting campaign goals as it can help advertisers to set realistic expectations.

```{.python .input}
import collections
import os
import torch
from d2l import torch as d2l
```

## An Online Advertising Dataset

With the considerable advancements of Internet and mobile technology, online advertising has become an important source of revenue. It is important to display relevant advertisements that pique users' interests so that casual visitors can be converted into paying customers. In our online advertising dataset, the first column indicates whether the ad was clicked (1) or not (0). The remaining 34 columns are categorical features. They might represent the advertisement ID, site or application ID, device ID, time, user profiles and so on. Their actual meanings are undisclosed for privacy reasons.

The following code downloads the dataset from our server and saves it into the local data folder.

```{.python .input}
#@save
d2l.DATA_HUB['ctr'] = (d2l.DATA_URL + 'ctr.zip',
                       'e18327c48c8e8e5c23da714dd614e390d369843f')
```

```{.python .input}
data_dir = d2l.download_extract('ctr')
```

There are a training set and a test set, consisting of 15000 and 3000 samples/lines, respectively.

## Dataset Wrapper

`CTRDataset` reads the tab-separated records and builds a vocabulary for each field. We assign a common index within each field to values that occur fewer than `min_threshold` times or are absent from the training set. Adding the cumulative sizes of the preceding vocabularies gives each field a distinct range of indices in a single embedding table.

```{.python .input}
#@save
class CTRDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, feat_mapper=None, defaults=None,
                 min_threshold=4, num_feat=34):
        rows, labels = [], []
        with open(data_path) as f:
            for line in f:
                values = line.rstrip('\n').split('\t')
                if len(values) != num_feat + 1:
                    continue
                labels.append(float(values[0]))
                rows.append(values[1:])

        fields = range(1, num_feat + 1)
        if feat_mapper is None:
            feat_mapper = {}
            for i in fields:
                counts = collections.Counter(row[i - 1] for row in rows)
                kept = [v for v, n in counts.items() if n >= min_threshold]
                feat_mapper[i] = {v: j for j, v in enumerate(kept)}
        if defaults is None:
            defaults = {i: len(feat_mapper[i]) for i in fields}
        self.feat_mapper, self.defaults = feat_mapper, defaults
        self.field_dims = torch.tensor([len(feat_mapper[i]) + 1
                                        for i in fields])
        self.offsets = self.field_dims.cumsum(0) - self.field_dims
        indices = [[feat_mapper[i].get(v, defaults[i])
                    for i, v in enumerate(row, 1)] for row in rows]
        indices = torch.tensor(indices, dtype=torch.long).reshape(-1, num_feat)
        self.features = indices + self.offsets
        self.labels = torch.tensor(labels, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.features[idx], self.labels[idx]
```

The following example loads the training data and prints the first record.

```{.python .input}
train_data = CTRDataset(os.path.join(data_dir, 'train.csv'))
train_data[0]
```

Each of the 34 indices identifies the active entry in a one-hot vector. The label $0$ means the ad was not clicked. We can adapt `CTRDataset` to other datasets such as the Criteo display advertising challenge [dataset](https://labs.criteo.com/2014/02/kaggle-display-advertising-challenge-dataset/) and the Avazu click-through rate prediction [dataset](https://www.kaggle.com/c/avazu-ctr-prediction).

## Summary 
* Click-through rate is an important metric that is used to measure the effectiveness of advertising systems and recommender systems.
* Click-through rate prediction is usually converted to a binary classification problem. The target is to predict whether an ad/item will be clicked or not based on given features.

## Exercises

* Can you load the Criteo and Avazu dataset with the provided `CTRDataset`. It is worth noting that the Criteo dataset consisting of real-valued features so you may have to revise the code a bit.

[Discussions](https://discuss.d2l.ai/t/405)
