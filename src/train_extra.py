import json

from mlflow import MlflowClient

from project_utils import DEPLOYMENT_DIR, MODEL_NAME
from train import parse_args, register_result, train

EXPERIMENTS = [
    ["--algorithm", "ridge", "--alpha", "0.1"],
    ["--algorithm", "ridge", "--alpha", "1"],
    ["--algorithm", "ridge", "--alpha", "10"],
    ["--algorithm", "rf", "--trees", "100", "--depth", "6"],
    ["--algorithm", "rf", "--trees", "200", "--depth", "10"],
    ["--algorithm", "rf", "--trees", "300", "--depth", "14"],
]


def main():
    runs = [train(parse_args(arguments)) for arguments in EXPERIMENTS]
    runs.sort(key=lambda run: run["val_mae"])
    for run in runs[:2]:
        run["registered_version"] = register_result(run)

    version = runs[0]["registered_version"]
    MlflowClient().set_registered_model_alias(MODEL_NAME, "champion", version)
    result = {"champion_version": version, "runs_by_validation_mae": runs}
    DEPLOYMENT_DIR.mkdir(parents=True, exist_ok=True)
    (DEPLOYMENT_DIR / "training.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
