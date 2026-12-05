import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
import matplotlib.pyplot as plt

SUFFIX = "microsoft_harrier-oss-v1-0.6b"
X = np.load(f"embeddings_{SUFFIX}.npy")
meta = pd.read_csv(f"meta_{SUFFIX}.csv")
y = meta["y"].to_numpy()
groups = meta["channel_id"].to_numpy()

pred = np.zeros(len(y))

for train_idx, test_idx, in GroupKFold(n_splits=5).split(X, groups=groups):
    model = Ridge(alpha=5).fit(X[train_idx], y[train_idx])
    pred[test_idx] = model.predict(X[test_idx])

LABELS = {1: "<100", 2: "100-1k", 3: "1k-10k", 4: "10k-100k",
          5: "100k-1M", 6: "1M-10M", 7: ">10M"}
ORDER = list(LABELS.values())

def to_bucket(values):
    return np.clip(np.floor(values), 1, 7).astype(int)

true_b = to_bucket(y)
pred_b = to_bucket(pred)

exact = np.mean(true_b == pred_b)
near = np.mean(np.abs(true_b - pred_b) <= 1)
most_common = pd.Series(true_b).mode()[0]
baseline = np.mean(true_b == most_common)

print(f"Genau richtiger Bucket:   {exact:.1%}")
print(f"Höchstens 1 Bucket daneben: {near:.1%}")
print(f"Zum Vergleich, immer '{LABELS[most_common]}' raten: {baseline:.1%}")

table = pd.crosstab(pd.Series(true_b, name="echt").map(LABELS),
                    pd.Series(pred_b, name="vorhergesagt").map(LABELS))
table = table.reindex(index=ORDER, columns=ORDER, fill_value=0)
print("\nZeilen = echter Bucket, Spalten = vorhergesagter Bucket")
print(table)

per_bucket = pd.DataFrame({"bucket": true_b, "richtig": true_b == pred_b})
per_bucket = per_bucket.groupby("bucket")["richtig"].agg(["count", "mean"])
per_bucket.index = per_bucket.index.map(LABELS)
per_bucket.columns = ["Videos", "davon richtig"]
print(per_bucket)

share = table.div(table.sum(axis=1), axis=0)

fig, ax = plt.subplots(figsize=(8, 6.5))
im = ax.imshow(share.to_numpy(), cmap="Blues", vmin=0, vmax=1)

ax.set_xticks(range(len(ORDER)))
ax.set_xticklabels(ORDER, rotation=45, ha="right")
ax.set_yticks(range(len(ORDER)))
ax.set_yticklabels(ORDER)
ax.set_xlabel("vorhergesagt")
ax.set_ylabel("echt")
ax.set_title(f"Ridge auf Harrier: {exact:.0%} exakt, {near:.0%} ±1 Bucket")

for row in range(len(ORDER)):
    for col in range(len(ORDER)):
        count = table.iloc[row, col]
        if count == 0:
            continue
        pct = share.iloc[row, col]
        color = "white" if pct > 0.5 else "black"
        ax.text(col, row, f"{pct:.0%}\n{count}", ha="center", va="center",
                fontsize=8, color=color)

fig.colorbar(im, ax=ax, label="Anteil der Zeile")
plt.tight_layout()
plt.savefig("confusion_buckets.png", dpi=150)
plt.show()