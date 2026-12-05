import sqlite3
import pandas as pd
import numpy as np
from config import TRANSCRIPT_DATABASE_PATH

sql = """
    SELECT video_id, channel_id, transcript AS text, views
    FROM shorts
    WHERE julianday(last_visit_date) - julianday(published_at) BETWEEN 7 AND 540

"""

def load_data():
    con = sqlite3.connect(TRANSCRIPT_DATABASE_PATH)
    df = pd.read_sql(sql, con)
    con.close()
    df["y"] = np.log10(1 + df["views"])
    return df

if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df["channel_id"].nunique(), "Channels")
    print(df["y"].describe())
    print(df.iloc[4]["text"][:300],df.iloc[4]["video_id"][:300])
