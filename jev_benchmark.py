import os
import requests
import pandas as pd
from scipy.stats import spearmanrho
from data_loader import load_data

MODEL = "typesafe/jev-1.13"
URL = "https://openrouter.ai/api/alpha/decisions"
N_VIDEOS = 200
OUT = "jev_results.csv"

QUESTION = {
    "viral": {
        "type": "choice",
        "instructions": "How likely is it that this YouTube Short gets more than 1,000,000 views?",
        "criteria": {
            "yes": "yes: the Short gets more than 1,000,000 views",
            "no": "no: the Short gets 1,000,000 views or fewer",
        },
    }
}

def read_key():
    with open("../dataset/.env") as f:
        for line in f:
            if line.startswith("OPENROUTER_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"')
    raise RuntimeError("OPENROUTER_API_KEY not set")

def ask(session, key, transcript):
    body = {
        "model": MODEL,
        "state": "YouTube Short transcript:\n" + transcript[:6000],
        "questions": QUESTION
    }
    r = session.post(URL, json=body, timeout=180, headers={"Authorization": f"Bearer {key}"})
    r.raise_for_status()
    return r.json()

df = load_data()
sample = df.groupby("channel_id").sample(1, random_state=17)
sample = sample.sample(N_VIDEOS, random_state=17)

done = set()
if os.path.exists(OUT):
    done = set(pd.read_csv(OUT)["video_id"])
print(len(done), "processed already")

key = read_key()
session = requests.Session()
for i, row in enumerate(sample.itertuples(), start=1):
    if row.video_id in done:
        continue
    answer = ask(session, key, row.text)
    a = answer["answers"]
    result = pd.DataFrame([{
        "video_id": row.video_id,
        "y": row.y,
        "p_viral": a["viral"]["probabilities"]["yes"],
        "cost": answer["usage"]["cost"],
    }])
    result.to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False)
    print(f"[{i}/{N_VIDEOS}] {row.video_id}: p_viral {result.p_viral[0]:.2f}")
    
res = pd.read_csv(OUT)
print(len(res), "Videos, Kosten", round(res["cost"].sum(), 4), "$")
print("Spearman p_viral:   ", round(spearmanrho(res["p_viral"], res["y"]).statistic, 3))