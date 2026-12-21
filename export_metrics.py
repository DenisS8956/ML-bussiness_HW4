import csv
import time
from pathlib import Path
from prometheus_client import Gauge, start_http_server

REPORT = (
    Path(__file__).resolve().parent
    / "reports"
    / "fairness_summary.csv"
)

model_f1 = Gauge(
    "model_f1",
    "CatBoost F1 score",
    ["dataset"]
)

model_accuracy = Gauge(
    "model_accuracy",
    "CatBoost accuracy",
    ["dataset"]
)

def update_metrics():
    with REPORT.open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        dataset = row["dataset"]

        model_f1.labels(dataset=dataset).set(
            float(row["F1"])
        )

        model_accuracy.labels(dataset=dataset).set(
            float(row["accuracy"])
        )

update_metrics()

start_http_server(8000, addr="127.0.0.1")

print("Metrics exporter started")
print("http://127.0.0.1:8000/metrics")

while True:
    time.sleep(5)
    try:
        update_metrics()
    except Exception as error:
        print(f"Update error: {error}")
