import sqlite3
import pandas as pd

DB = "../dataset/data/text_shorts.sqlite"

sql = """
SELECT COUNT(*) FROM transcripts
"""

con = sqlite3.connect(DB)
df = pd.read_sql(sql, con)
con.close()
print(df.head())