import pandas as pd

df = pd.read_json(
    "training_data.jsonl",
    lines=True
)

df.to_csv(
    "catboost_data.csv",
    index=False
)

print(df.head())
print(df.shape)