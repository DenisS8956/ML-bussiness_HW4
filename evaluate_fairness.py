import pandas as pd
from pathlib import Path
from catboost import CatBoostClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix
)

model = CatBoostClassifier()
model.load_model("models/catboost.cbm")

features = model.feature_names_

datasets = {
    "reference": "data/reference.csv",
    "monitoring_base": "data/monitoring_base.csv",
    "monitoring_drift": "data/monitoring_drift.csv"
}

group_results = []
summary_results = []

for dataset_name, path in datasets.items():

    df = pd.read_csv(path)

    X = df[features].copy()

    for index in model.get_cat_feature_indices():
        column = features[index]
        X[column] = X[column].fillna("Unknown").astype(str)

    y_true = (
        df["class"].astype(str).str.strip() == ">50K"
    ).astype(int)

    y_pred = model.predict(X).ravel().astype(int)

    df["y_true"] = y_true
    df["y_pred"] = y_pred

    df["sex"] = df["sex"].astype(str).str.strip()

    groups = []

    for sex, group in df.groupby("sex"):

        yt = group["y_true"]
        yp = group["y_pred"]

        tn, fp, fn, tp = confusion_matrix(
            yt, yp, labels=[0, 1]
        ).ravel()

        metrics = {
            "dataset": dataset_name,
            "sex": sex,
            "count": len(group),
            "actual_positive_rate": yt.mean(),
            "positive_rate": yp.mean(),
            "TPR": tp / (tp + fn) if tp + fn else 0,
            "FPR": fp / (fp + tn) if fp + tn else 0,
            "F1": f1_score(yt, yp, zero_division=0),
            "accuracy": accuracy_score(yt, yp)
        }

        groups.append(metrics)
        group_results.append(metrics)

    g = pd.DataFrame(groups).set_index("sex")

    male = g.loc["Male"]
    female = g.loc["Female"]

    summary_results.append({
        "dataset": dataset_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "F1": f1_score(y_true, y_pred, zero_division=0),
        "demographic_parity_difference": abs(
            male["positive_rate"] - female["positive_rate"]
        ),
        "equal_opportunity_difference": abs(
            male["TPR"] - female["TPR"]
        ),
        "F1_difference": abs(
            male["F1"] - female["F1"]
        )
    })

groups_df = pd.DataFrame(group_results)
summary_df = pd.DataFrame(summary_results)

Path("reports").mkdir(exist_ok=True)

groups_df.to_csv(
    "reports/fairness_groups.csv",
    index=False
)

summary_df.to_csv(
    "reports/fairness_summary.csv",
    index=False
)

print("\nFAIRNESS BY SEX")
print(groups_df.round(4).to_string(index=False))

print("\nFAIRNESS SUMMARY")
print(summary_df.round(4).to_string(index=False))

print("\nFAIRNESS ANALYSIS COMPLETED")
print("CSV: reports/fairness_groups.csv")
print("CSV: reports/fairness_summary.csv")
