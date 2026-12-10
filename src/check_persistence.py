import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow
from mlflow import MlflowClient

from project_utils import DEPLOYMENT_DIR, EXPERIMENT_NAME, MODEL_NAME, sha256_file


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["before", "after"])
    args = parser.parse_args()
    client = MlflowClient()
    experiment = client.get_experiment_by_name(EXPERIMENT_NAME)
    champion = client.get_model_version_by_alias(MODEL_NAME, "champion")
    runs = client.search_runs([experiment.experiment_id], filter_string="attributes.status = 'FINISHED'")
    versions = client.search_model_versions(f"name = '{MODEL_NAME}'")
    with TemporaryDirectory() as directory:
        artifact = mlflow.artifacts.download_artifacts(
            artifact_uri=f"runs:/{champion.run_id}/validation_predictions.csv", dst_path=directory
        )
        artifact_hash = sha256_file(Path(artifact))

    snapshot = {
        "experiment_id": experiment.experiment_id,
        "completed_run_ids": sorted(run.info.run_id for run in runs),
        "registered_versions": sorted(int(version.version) for version in versions),
        "champion_version": champion.version,
        "champion_run_id": champion.run_id,
        "validation_artifact_sha256": artifact_hash,
    }
    result = json.dumps(snapshot, indent=2)
    (DEPLOYMENT_DIR / f"mlflow-{args.phase}.json").write_text(result, encoding="utf-8")
    print(result)
    if args.phase == "after":
        before = json.loads((DEPLOYMENT_DIR / "mlflow-before.json").read_text(encoding="utf-8"))
        if snapshot != before:
            raise AssertionError("MLflow metadata or downloaded artifact changed after recreation")
        print("PASS: Registry, runs and artifact are preserved.")


if __name__ == "__main__":
    main()
