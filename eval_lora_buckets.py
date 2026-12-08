import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoTokenizer
from config import EMBEDDING_MODEL, EMBEDDING_SUFFIX
from data_loader import load_data
from lora_model import ViralityModel

DEVICE = "mps"
MAX_LEN = 512
BATCH = 16
SEED = 17

df = load_data()
texts = df["text"].to_numpy()
y = df["y"].to_numpy().astype(np.float32)
groups = df["channel_id"].to_numpy()
vids = df["video_id"].to_numpy()

outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trainval_idx, test_idx = next(outer.split(texts, groups=groups))
inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
tr, va = next(inner.split(trainval_idx, groups=groups[trainval_idx]))
train_idx, val_idx = trainval_idx[tr], trainval_idx[va]
print("train", len(train_idx), " val", len(val_idx), " test", len(test_idx))

# LoRA predictions
tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
model = ViralityModel().to(DEVICE)
model.load_state_dict(torch.load("data/lora_best.pt"), strict=False)
model.eval()
preds = []
with torch.no_grad():
    for i in range(0, len(test_idx), BATCH):
        b = test_idx[i:i + BATCH]
        enc = tokenizer(list(texts[b]), padding=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        preds.append(model(enc["input_ids"], enc["attention_mask"]).cpu().numpy())
pred_lora = np.concatenate(preds)

# Ridge baseline on precomputed embeddings
meta = pd.read_csv(f"data/meta_{EMBEDDING_SUFFIX}.csv")
X = np.load(f"data/embeddings_{EMBEDDING_SUFFIX}.npy")
row = {v: i for i, v in enumerate(meta["video_id"])}
tr_rows = [row[v] for v in vids[train_idx] if v in row]
ridge = Ridge(alpha=5).fit(X[tr_rows], meta["y"].to_numpy()[tr_rows])
pred_ridge = np.full(len(test_idx), np.nan)
te_mask = np.array([v in row for v in vids[test_idx]])
pred_ridge[te_mask] = ridge.predict(X[[row[v] for v in vids[test_idx][te_mask]]])

LABELS = {1: "<100", 2: "100-1k", 3: "1k-10k", 4: "10k-100k",
          5: "100k-1M", 6: "1M-10M", 7: ">10M"}
ORDER = list(LABELS.values())


def to_bucket(values):
    return np.clip(np.floor(values), 1, 7).astype(int)


y_test = y[test_idx]
true_b = to_bucket(y_test)
results = {}
for name, pred in [("Ridge", pred_ridge), ("LoRA", pred_lora)]:
    m = ~np.isnan(pred)
    pb = to_bucket(pred[m])
    tb = true_b[m]
    rho = spearmanr(pred[m], y_test[m]).statistic
    exact = np.mean(tb == pb)
    near = np.mean(np.abs(tb - pb) <= 1)
    print(f"{name:5s}  Spearman {rho:.3f}   exact {exact:.1%}   ±1 {near:.1%}   (n={m.sum()})")
    results[name] = (tb, pb, rho, exact)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
for ax, (name, (tb, pb, rho, exact)) in zip(axes, results.items()):
    counts = pd.crosstab(pd.Series(tb).map(LABELS), pd.Series(pb).map(LABELS))
    counts = counts.reindex(index=ORDER, columns=ORDER, fill_value=0)
    pct = counts.div(counts.sum(axis=1).replace(0, 1), axis=0)
    ax.imshow(pct.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(ORDER)):
        for j in range(len(ORDER)):
            v = pct.values[i, j]
            ax.text(j, i, f"{v:.0%}\n({counts.values[i, j]})", ha="center", va="center",
                    fontsize=8, color="white" if v > 0.5 else "black")
    ax.set_xticks(range(len(ORDER)), ORDER, rotation=45, ha="right")
    ax.set_yticks(range(len(ORDER)), ORDER)
    ax.set_xlabel("predicted bucket")
    ax.set_ylabel("true bucket")
    ax.set_title(f"{name}  (Spearman {rho:.3f}, exact {exact:.1%})")
plt.tight_layout()
plt.savefig("confusion_buckets_lora.png", dpi=150)

pd.DataFrame({
    "video_id": vids[test_idx],
    "channel_id": groups[test_idx],
    "y": y_test,
    "pred_lora": pred_lora,
    "pred_ridge": pred_ridge,
}).to_csv("data/test_predictions.csv", index=False)
print("saved confusion_buckets_lora.png and data/test_predictions.csv")
