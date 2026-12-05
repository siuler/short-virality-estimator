import sqlite3
import pandas as pd
import numpy as np

DB = "../dataset/data/text_shorts.sqlite"

sql = """
    SELECT v.video_id, v.channel_id, t.text, s.views
    FROM videos v
    JOIN transcripts t ON t.video_id = v.video_id
    JOIN (SELECT video_id, MAX(view_count) AS views, MAX(fetched_at) AS fetched_at
            FROM snapshots GROUP BY video_id) s
        ON s.video_id = v.video_id
    WHERE 
        t.status = 'ok'
        AND t.language LIKE 'en%'
        AND LENGTH(t.text) > 50
        AND v.height > v.width
        AND julianday(s.fetched_at) - julianday(v.published_at) BETWEEN 7 AND 540

"""

def load_data():
    con = sqlite3.connect(DB)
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
