import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanrho
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

embedding_file_suffix = "microsoft_harrier-oss-v1-0.6b"
# embedding_file_suffix = "Qwen_Qwen3-Embedding-0.6B"
# embedding_file_suffix = "microsoft_harrier-oss-v1-270m"

X = np.load(f"embeddings_{embedding_file_suffix}.npy")
meta = pd.read_csv(f"meta_{embedding_file_suffix}.csv")
y = meta["y"].to_numpy()
groups = meta["channel_id"].to_numpy()

fractions = [0.1, 0.25, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
alphas = [0.1, 1, 5, 10]
results = {(alpha, fraction): [] for alpha in alphas for fraction in fractions}
n_channels = {}

rng = np.random.default_rng(17)
splitter = GroupShuffleSplit(n_splits=20, test_size=0.2, random_state=17)

for train_idx, test_idx in splitter.split(X, groups=groups):
    channels = np.unique(groups[train_idx])
    rng.shuffle(channels)

    for fraction in fractions:
        n = int(len(channels) * fraction)
        chosen = channels[:n]
        mask = np.isin(groups[train_idx], chosen)
        sub_idx = train_idx[mask]

        for alpha in alphas:
            model = Ridge(alpha=alpha)
            model.fit(X[sub_idx], y[sub_idx])
            pred = model.predict(X[test_idx])
            results[(alpha, fraction)].append(spearmanrho(pred, y[test_idx]).statistic)

        n_channels[fraction] = n

for alpha in alphas:
    xs, means, stds = [], [], []
    for fraction in fractions:
        scores = results[(alpha, fraction)]
        xs.append(n_channels[fraction])
        means.append(np.mean(scores))
        stds.append(np.std(scores))
        print(f"alpha {alpha:>6} {n_channels[fraction]} Channels:", round(means[-1], 3), "+/-", round(stds[-1], 3))
    plt.errorbar(xs, means, yerr=stds, marker="o", capsize=3, label=f"alpha {alpha}")

plt.xscale("log")
plt.xlabel("training channels")
plt.ylabel("spearman rho on new channels")
plt.legend()
plt.savefig("learning_curve.png", dpi=150)