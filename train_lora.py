import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanrho
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from transformers import AutoTokenizer
from config import EMBEDDING_MODEL, EMBEDDING_SUFFIX
from data_loader import load_data
from lora_model import ViralityModel

DEVICE = "mps"
MAX_LEN = 512
BATCH = 16
EPOCHS = 2
LR_LORA = 2e-4
LR_HEAD = 1e-3
EVAL_EVERY = 200
TRAIN_LIMIT = None
SEED = 17

torch.manual_seed(SEED)
rng = np.random.default_rng(SEED)

df = load_data()
texts = df["text"].to_numpy()
y = df["y"].to_numpy().astype(np.float32)
groups = df["channel_id"].to_numpy()

outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
trainval_idx, test_idx = next(outer.split(texts, groups=groups))
inner = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=SEED)
tr, va = next(inner.split(trainval_idx, groups=groups[trainval_idx]))
train_idx, val_idx = trainval_idx[tr], trainval_idx[va]
if TRAIN_LIMIT:
    train_idx = rng.choice(train_idx, TRAIN_LIMIT, replace=False)
print("train", len(train_idx), " val", len(val_idx), " test", len(test_idx))

tokenizer = AutoTokenizer.from_pretrained(EMBEDDING_MODEL)
model = ViralityModel().to(DEVICE)
# we set the initial bias to the mean value of all our training outcomes.
# That way the model only has to learn how far above or below average the scrip will rank.
# That reduces the initial error, so the first updates aren't dominated by that avoidable gap.
model.head.bias.data.fill_(float(y[train_idx].mean()))

optimizer = torch.optim.AdamW([
    {"params": [p for p in model.encoder.parameters() if p.requires_grad], "lr": LR_LORA},
    {"params": model.head.parameters(), "lr": LR_HEAD},
], weight_decay=0.01)


def batches(idx, shuffle):
    if shuffle:
        idx = rng.permutation(idx)
    for i in range(0, len(idx), BATCH):
        b = idx[i:i + BATCH]
        enc = tokenizer(list(texts[b]), padding=True, truncation=True,
                        max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
        yield enc, torch.tensor(y[b], device=DEVICE)


def predict(idx):
    model.eval()
    preds = []
    with torch.no_grad():
        for enc, _ in batches(idx, shuffle=False):
            preds.append(model(enc["input_ids"], enc["attention_mask"]).cpu().numpy())
    model.train()
    return np.concatenate(preds)


def trainable_state():
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


best_rho, best_state, step = -1.0, None, 0
start = time.time()


def evaluate():
    global best_rho, best_state
    rho = spearmanrho(predict(val_idx), y[val_idx]).statistic
    print(f"  VAL Spearman {rho:.3f}  ({best_rho:.3f} best so far)")
    if rho > best_rho:
        best_rho, best_state = rho, trainable_state()
        torch.save(best_state, "data/lora_best.pt")

model.train()
for epoch in range(EPOCHS):
    for enc, yb in batches(train_idx, shuffle=True):
        pred = model(enc["input_ids"], enc["attention_mask"])
        loss = F.mse_loss(pred, yb)
        loss.backward()                                      
        optimizer.step()                                     
        optimizer.zero_grad()
        step += 1
        if step % 10 == 0:
            torch.mps.empty_cache()
        if step % 20 == 0:
            mem = torch.mps.driver_allocated_memory() / 1e9
            print(f"epoch {epoch} step {step} loss {loss.item():.3f}  {time.time() - start:.0f}s  {mem:.1f} GB")
        if step % EVAL_EVERY == 0:
            evaluate()
    evaluate()

model.load_state_dict(best_state, strict=False)
rho_lora = spearmanrho(predict(test_idx), y[test_idx]).statistic

meta = pd.read_csv(f"data/meta_{EMBEDDING_SUFFIX}.csv")
X = np.load(f"data/embeddings_{EMBEDDING_SUFFIX}.npy")
row = {v: i for i, v in enumerate(meta["video_id"])}
vids = df["video_id"].to_numpy()
tr_rows = [row[v] for v in vids[train_idx] if v in row]
te_mask = np.array([v in row for v in vids[test_idx]])
te_rows = [row[v] for v in vids[test_idx][te_mask]]
ridge = Ridge(alpha=5).fit(X[tr_rows], meta["y"].to_numpy()[tr_rows])
rho_ridge = spearmanrho(ridge.predict(X[te_rows]), y[test_idx][te_mask]).statistic

print(f"\nTEST Spearman  LoRA: {rho_lora:.3f}   Ridge: {rho_ridge:.3f}"
      f"   ({te_mask.sum()} of {len(test_idx)} testvideos have an embedding)")
print(f"Duration: {(time.time() - start) / 60:.1f} min")