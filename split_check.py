from sklearn.model_selection import GroupShuffleSplit
from data_loader import load_data

df = load_data()

splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=17)
train_idx, test_idx = next(splitter.split(df, groups=df["channel_id"]))

print(df["channel_id"].head())

train = df.iloc[train_idx]
test = df.iloc[test_idx]

print(len(train), "train videos,", train["channel_id"].nunique(), " Channels")
print(len(test), "test videos,", test["channel_id"].nunique(), " Channels")

union = set(train["channel_id"]).intersection(set(test["channel_id"]))
print(f"{len(union)} intersecting channels")

if len(union) > 0:
    raise "invalid split"