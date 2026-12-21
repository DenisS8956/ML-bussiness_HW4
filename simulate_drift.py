import pandas as pd

base = pd.read_csv("data/monitoring_base.csv")

negative = base[base["class"] == "<=50K"]
positive = base[base["class"] == ">50K"]

target_share = 0.10

n_positive = round(
    len(negative) * target_share / (1 - target_share)
)

positive_sample = positive.sample(
    n=n_positive, random_state=42
)

current = pd.concat(
    [negative, positive_sample], ignore_index=True
).sample(frac=1, random_state=42).reset_index(drop=True)

current["age"] = current["age"] + 5

current.to_csv("data/monitoring_drift.csv", index=False)

for name, data in [("BEFORE DRIFT", base),
                   ("AFTER DRIFT", current)]:
    print(f"\n{name}")
    print(f"Records: {len(data)}")
    print(f"Mean age: {data['age'].mean():.2f}")
    print("Class distribution (%):")
    print(data["class"].value_counts(normalize=True) * 100)

print("\nDrift dataset saved: data/monitoring_drift.csv")
