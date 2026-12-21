import json
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv("data/adult.csv")

train, holdout = train_test_split(
    df, test_size=0.4, random_state=42, stratify=df["class"]
)

reference, monitoring = train_test_split(
    holdout, test_size=0.5, random_state=42,
    stratify=holdout["class"]
)

train.to_csv("data/train.csv", index=False)
reference.to_csv("data/reference.csv", index=False)
monitoring.to_csv("data/monitoring_base.csv", index=False)

features = [c for c in df.columns if c not in ["class", "sex"]]

cat_features = train[features].select_dtypes(
    exclude="number"
).columns.tolist()

def prepare(data):
    X = data[features].copy()
    for col in cat_features:
        X[col] = X[col].astype("string").fillna("__MISSING__").astype(object)
    return X

X_train = prepare(train)
X_ref = prepare(reference)

y_train = (train["class"] == ">50K").astype(int)
y_ref = (reference["class"] == ">50K").astype(int)

model = CatBoostClassifier(
    iterations=400,
    depth=6,
    learning_rate=0.1,
    loss_function="Logloss",
    random_seed=42,
    verbose=100,
    allow_writing_files=False
)

model.fit(X_train, y_train, cat_features=cat_features)

pred = model.predict(X_ref).reshape(-1)

metrics = {
    "accuracy": float(accuracy_score(y_ref, pred)),
    "precision": float(precision_score(y_ref, pred, zero_division=0)),
    "recall": float(recall_score(y_ref, pred, zero_division=0)),
    "f1": float(f1_score(y_ref, pred, zero_division=0))
}

model.save_model("models/catboost.cbm")

with open("reports/baseline_metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

print("\nBASELINE METRICS")
for name, value in metrics.items():
    print(f"{name}: {value:.4f}")

print("\nModel saved: models/catboost.cbm")
