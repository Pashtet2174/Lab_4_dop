from __future__ import annotations

import argparse
import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np

from project_utils import DEPLOYMENT_DIR, sha256_file

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")


def predict_request(data):
    return Request(
        f"{API_URL}/predict", data=data, headers={"Content-Type": "application/json"}, method="POST"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    model_dir = DEPLOYMENT_DIR / "exported_model"
    exported = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    request_body = (DEPLOYMENT_DIR / "sample_request.json").read_bytes()
    with urlopen(f"{API_URL}/health", timeout=10) as response:
        health = json.load(response)
    if health != {"status": "ok", "model_version": exported["model_version"]}:
        raise AssertionError(f"Unexpected health response: {health}")

    with urlopen(predict_request(request_body), timeout=30) as response:
        status = response.status
        result = json.load(response)
    if status != 200:
        raise AssertionError(f"Unexpected prediction status: {status}")
    expected = np.asarray(json.loads((DEPLOYMENT_DIR / "expected_predictions.json").read_text(encoding="utf-8")))
    actual = np.asarray(result["predictions"])
    if actual.shape != expected.shape or not np.allclose(actual, expected, rtol=1e-8, atol=1e-8):
        raise AssertionError(f"API predictions differ from exported model: {actual} != {expected}")
    if result["model_version"] != exported["model_version"]:
        raise AssertionError("API prediction used another model version")

    try:
        with urlopen(predict_request(b'{"instances":[{"X1":0.76}]}'), timeout=10):
            raise AssertionError("API accepted a request with missing features")
    except HTTPError as error:
        if error.code != 422:
            raise

    summary = {"health": health, "valid_request": status, "invalid_request": 422, "predictions": actual.tolist()}
    if "model_sha256" in exported:
        expected_hash = exported["model_sha256"]
        if sha256_file(model_dir / "model.pkl") != expected_hash:
            raise AssertionError("Exported model SHA-256 does not match metadata.json")
        with urlopen(f"{API_URL}/metadata", timeout=10) as response:
            served = json.load(response)
        if served["model_sha256"] != expected_hash:
            raise AssertionError("API serves a different model hash")
        summary["model_sha256"] = expected_hash

    print("PASS: API predictions match the exported model.")
    print(json.dumps(summary, indent=2))
    if args.save:
        (DEPLOYMENT_DIR / "api_check.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
