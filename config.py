EMBEDDING_MODEL = "microsoft/harrier-oss-v1-0.6b"
EMBEDDING_SUFFIX = EMBEDDING_MODEL.replace("/", "_")
TRANSCRIPT_DATABASE_PATH = "data/shorts.sqlite"
MODEL_PATH = f"data/ridge_{EMBEDDING_SUFFIX}.joblib"