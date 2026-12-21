import pandas as pd
from pathlib import Path
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset

reference = pd.read_csv("data/reference.csv")
current = pd.read_csv("data/monitoring_drift.csv")

numerical = reference.select_dtypes(
    include="number"
).columns.tolist()

categorical = [
    column for column in reference.columns
    if column not in numerical
]

definition = DataDefinition(
    numerical_columns=numerical,
    categorical_columns=categorical
)

reference_data = Dataset.from_pandas(
    reference,
    data_definition=definition
)

current_data = Dataset.from_pandas(
    current,
    data_definition=definition
)

Path("reports").mkdir(exist_ok=True)

report = Report([
    DataDriftPreset()
])

result = report.run(
    current_data=current_data,
    reference_data=reference_data
)

result.save_html("reports/drift_report.html")

Path("reports/drift_report.json").write_text(
    result.json(),
    encoding="utf-8"
)

print("\nDRIFT ANALYSIS COMPLETED")
print(f"Reference records: {len(reference)}")
print(f"Current records: {len(current)}")
print("HTML: reports/drift_report.html")
print("JSON: reports/drift_report.json")
