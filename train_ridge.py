import numpy as np
import pandas as pd
from scipy.stats import spearmanrho
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
import joblib
from config import EMBEDDING_SUFFIX, MODEL_PATH
from common import load_embeddings

X, y, groups = load_embeddings()

splitter = GroupShuffleSplit(n_splits=5, test_size=0.2, random_state=17)
scores = []
alpha = 10.0

for train_idx, test_idx in splitter.split(X, groups=groups):
    model = Ridge(alpha=alpha)
    model.fit(X[train_idx], y[train_idx])

    pred_train = model.predict(X[train_idx])
    pred_test = model.predict(X[test_idx])

    rho_train = spearmanrho(pred_train, y[train_idx]).statistic
    rho_test = spearmanrho(pred_test, y[test_idx]).statistic
    scores.append(rho_test)
    print("Train:", round(rho_train, 3), " Test:", round(rho_test, 3))

print("Test-Mittel:", round(np.mean(scores), 3),
      " Streuung:", round(np.std(scores), 3),
      f" Alpha: {alpha}")

final = Ridge(alpha=alpha)
final.fit(X, y)
joblib.dump(final, MODEL_PATH)
print(f"Model saved: {MODEL_PATH}")