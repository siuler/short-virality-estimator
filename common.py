import numpy as np
import pandas as pd
from config import EMBEDDING_SUFFIX

def load_embeddings(): 
    X = np.load(f"data/embeddings_{EMBEDDING_SUFFIX}.npy").astype("float32")
    meta = pd.read_csv(f"data/meta_{EMBEDDING_SUFFIX}.csv")
    y = meta["y"].to_numpy().astype("float32")
    groups = meta["channel_id"].to_numpy()
    return (X, y, groups)