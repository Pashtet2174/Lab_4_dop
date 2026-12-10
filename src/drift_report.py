import json
from urllib.request import urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from check_api import predict_request
from project_utils import DEPLOYMENT_DIR, FEATURE_COLUMNS, load_dataset, make_split


def send_cohort(data, version):
    request_ids = []
    for start in range(0, len(data), 32):
        rows = data.iloc[start:start + 32].to_dict(orient="records")
        body = json.dumps({"instances": rows}).encode("utf-8")
        with urlopen(predict_request(body), timeout=30) as response:
            result = json.load(response)
            request_id = response.headers["X-Request-ID"]
        if not request_id or result["model_version"] != version or len(result["predictions"]) != len(rows):
            raise RuntimeError("API did not confirm the entire drift batch")
        request_ids.append(request_id)
    return request_ids


def main():
    frame, features, _ = load_dataset()
    split = make_split(len(frame))
    reference = features.iloc[split["train_indices"]]
    holdout = features.iloc[split["test_indices"]]
    shifted = holdout.loc[holdout["X6"] == 2]
    metadata = json.loads((DEPLOYMENT_DIR / "exported_model" / "metadata.json").read_text(encoding="utf-8"))
    version = metadata["model_version"]
    cohorts = {"train": reference, "holdout_requests": holdout, "x6_eq_2_requests": shifted}
    request_ids = {
        "holdout_requests": send_cohort(holdout, version),
        "x6_eq_2_requests": send_cohort(shifted, version),
    }

    distributions = []
    scores = []
    figure, axes = plt.subplots(4, 2, figsize=(13, 11), layout="constrained")
    legend = ["Обучение", "Отложенные запросы", "Запросы с X6 = 2"]
    for feature, axis in zip(FEATURE_COLUMNS, axes.flat):
        shares = pd.DataFrame({
            name: cohort[feature].value_counts(normalize=True) for name, cohort in cohorts.items()
        }).fillna(0).sort_index()
        for value, row in shares.iterrows():
            distributions.append({"feature": feature, "value": value, **row.to_dict()})
        scores.append({
            "feature": feature,
            "holdout_tv": round(float(0.5 * (shares["train"] - shares["holdout_requests"]).abs().sum()), 4),
            "shifted_tv": round(float(0.5 * (shares["train"] - shares["x6_eq_2_requests"]).abs().sum()), 4),
        })
        positions = np.arange(len(shares))
        for offset, (name, label) in enumerate(zip(cohorts, legend), start=-1):
            axis.bar(positions + offset * 0.26, shares[name] * 100, width=0.25, label=label)
        axis.set_xticks(positions, [f"{value:g}" for value in shares.index], rotation=35)
        axis.set_title(feature)
        axis.set_ylabel("Доля, %")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3)
    figure.suptitle("Распределения признаков обучения и входящих запросов")
    figure.savefig(DEPLOYMENT_DIR / "drift.png", dpi=170)
    plt.close(figure)
    pd.DataFrame(distributions).to_csv(DEPLOYMENT_DIR / "drift_distributions.csv", index=False)
    summary = {
        "model_version": version,
        "cohort_sizes": {name: len(cohort) for name, cohort in cohorts.items()},
        "request_ids": request_ids,
        "x6_eq_2_shares": {name: round(float(cohort["X6"].eq(2).mean()), 6) for name, cohort in cohorts.items()},
        "total_variation": scores,
    }
    result = json.dumps(summary, indent=2)
    (DEPLOYMENT_DIR / "drift.json").write_text(result, encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
