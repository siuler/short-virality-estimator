import numpy as np
from sentence_transformers import SentenceTransformer
from data_loader import load_data

df = load_data()

model_name = "microsoft/harrier-oss-v1-27b"
model = SentenceTransformer(model_name, device="mps")
model.max_seq_length = 1024

texts = df["text"].tolist()

X = model.encode(
    texts,
    batch_size=8,
    show_progress_bar=True,
    normalize_embeddings=True
)

print(X.shape)

normalized_model_name = model_name.replace("/", "_")
np.save(f"embeddings_{normalized_model_name}.npy", X)
df[["video_id", "channel_id", "y"]].to_csv(f"meta_{normalized_model_name}.csv", index=False)