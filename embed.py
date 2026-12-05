import numpy as np
from sentence_transformers import SentenceTransformer
from data_loader import load_data
from config import EMBEDDING_MODEL, EMBEDDING_SUFFIX

df = load_data()

model = SentenceTransformer(EMBEDDING_MODEL, device="mps")
model.max_seq_length = 1024

texts = df["text"].tolist()

X = model.encode(
    texts,
    batch_size=8,
    show_progress_bar=True,
    normalize_embeddings=True
)

print(X.shape)

np.save(f"data/embeddings_{EMBEDDING_SUFFIX}.npy", X)
df[["video_id", "channel_id", "y"]].to_csv(f"data/meta_{EMBEDDING_SUFFIX}.csv", index=False)