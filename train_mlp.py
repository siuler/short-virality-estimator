import numpy as np
import pandas as pd
import torch
from torch import nn
from scipy.stats import spearmanrho
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit

SUFFIX = "microsoft_harrier-oss-v1-0.6b"
X = np.load(f"embeddings_{SUFFIX}.npy").astype(np.float32)
meta = pd.read_csv(f"meta_{SUFFIX}.csv")
y = meta["y"].to_numpy().astype(np.float32)
groups = meta["channel_id"].to_numpy()

torch.manual_seed(17)

def make_model():
    return nn.Sequential(
        nn.Linear(1024, 256),
        nn.ReLU(),
        nn.Dropout(0.2),
        nn.Linear(256, 1),
    )

def train_mlp(X_fit, y_fit, X_val, y_val, epochs=200, patience=30):
    model = make_model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    loss_fn = nn.MSELoss()

    Xt = torch.from_numpy(X_fit)
    yt = torch.from_numpy(y_fit)
    Xv = torch.from_numpy(X_val)
    y_mean = yt.mean()

    best_rho, best_state, wait = -1.0, None, 0

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(Xt))
        for start in range(0, len(Xt), 64):
            idx = order[start:start+64]
            pred = model(Xt[idx]).squeeze(1) + y_mean
            loss = loss_fn(pred, yt[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            pred_val = (model(Xv).squeeze(1) + y_mean).numpy()
        rho = spearmanrho(pred_val, y_val).statistic

        if rho > best_rho:
            best_rho, wait = rho, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    model.eval()
    return model, y_mean, epoch

results = {"mlp": [], "ridge": []}
outer = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=17)

for i, (train_idx, test_idx) in enumerate(outer.split(X, groups=groups)):
    inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=i)
    fit_pos, val_pos = next(inner.split(X[train_idx], groups=groups[train_idx]))
    fit_idx = train_idx[fit_pos]
    val_idx = train_idx[val_pos]

    model, y_mean, last_epoch = train_mlp(X[fit_idx], y[fit_idx], X[val_idx], y[val_idx])
    with torch.no_grad():
        pred_mlp = (model(torch.from_numpy(X[test_idx])).squeeze(1) + y_mean).numpy()

    ridge = Ridge(alpha=5).fit(X[train_idx], y[train_idx])
    pred_ridge = ridge.predict(X[test_idx])

    r_mlp = spearmanrho(pred_mlp, y[test_idx]).statistic
    r_ridge = spearmanrho(pred_ridge, y[test_idx]).statistic
    results["mlp"].append(r_mlp)
    results["ridge"].append(r_ridge)
    print(f"Split {i}: MLP {r_mlp:.3f} (Stopp nach Epoche {last_epoch}), Ridge {r_ridge:.3f}")

for name, scores in results.items():
    print(f"{name:>5}: {np.mean(scores):.3f} +/- {np.std(scores):.3f}")