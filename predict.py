import argparse
import sys
import joblib
from sentence_transformers import SentenceTransformer
from config import EMBEDDING_MODEL, MODEL_PATH

parser = argparse.ArgumentParser(description="Predict YouTube Shorts views from a transcript")
parser.add_argument("file", nargs="?", help="text file with the transcript (default: stdin)")
args = parser.parse_args()

if args.file:
    text = open(args.file, encoding="utf-8").read()
else:
    text = sys.stdin.read()

embedder = SentenceTransformer(EMBEDDING_MODEL, device="mps")
embedder.max_seq_length = 1024
x = embedder.encode([text], normalize_embeddings=True)   # genau wie in embed.py

model = joblib.load(MODEL_PATH)
y = model.predict(x)[0]
print(f"log10(1+views): {y:.2f}")
print(f"predicted views: ~{10**y - 1:,.0f}")