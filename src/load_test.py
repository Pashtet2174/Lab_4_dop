import argparse
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np

from check_api import predict_request
from project_utils import DEPLOYMENT_DIR


def measure_request(body, expected, version):
    started = time.perf_counter()
    try:
        with urlopen(predict_request(body), timeout=10) as response:
            if response.status != 200:
                return None, f"HTTP_{response.status}"
            result = json.load(response)
        actual = np.asarray(result["predictions"], dtype=float)
        if result["model_version"] != version:
            return None, "wrong_model_version"
        if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-8, rtol=1e-8):
            return None, "wrong_predictions"
    except HTTPError as error:
        return None, f"HTTP_{error.code}"
    except (TimeoutError, URLError, OSError) as error:
        return None, type(error).__name__
    except (KeyError, TypeError, ValueError):
        return None, "invalid_response"
    return (time.perf_counter() - started) * 1000, None


def run_load(body, expected, version, requests, concurrency):
    started = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        results = list(executor.map(lambda _: measure_request(body, expected, version), range(requests)))
    elapsed = time.perf_counter() - started
    latencies = [latency for latency, error in results if error is None]
    errors = Counter(error for _, error in results if error is not None)
    return {
        "concurrency": concurrency,
        "requests": requests,
        "successes": len(latencies),
        "failures": sum(errors.values()),
        "errors": dict(errors),
        "elapsed_seconds": round(elapsed, 3),
        "successful_requests_per_second": round(len(latencies) / elapsed, 3),
        "p50_ms": round(float(np.percentile(latencies, 50)), 3) if latencies else None,
        "p95_ms": round(float(np.percentile(latencies, 95)), 3) if latencies else None,
        "max_ms": round(max(latencies), 3) if latencies else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=int, default=200)
    args = parser.parse_args()
    if args.requests < 1:
        parser.error("--requests must be positive")

    body = (DEPLOYMENT_DIR / "sample_request.json").read_bytes()
    expected = np.asarray(json.loads((DEPLOYMENT_DIR / "expected_predictions.json").read_text(encoding="utf-8")))
    metadata = json.loads((DEPLOYMENT_DIR / "exported_model" / "metadata.json").read_text(encoding="utf-8"))
    version = metadata["model_version"]
    warmup = 8
    for _ in range(warmup):
        _, error = measure_request(body, expected, version)
        if error is not None:
            raise SystemExit(f"Warm-up request failed: {error}")

    report = {
        "model_version": version,
        "instances_per_request": len(expected),
        "warmup_requests": warmup,
        "runs": [run_load(body, expected, version, args.requests, concurrency) for concurrency in (1, 8)],
    }
    summary = json.dumps(report, indent=2)
    (DEPLOYMENT_DIR / "load_test.json").write_text(summary, encoding="utf-8")
    print(summary)
    if any(run["failures"] for run in report["runs"]):
        raise SystemExit("Load test included failed requests. See load_test.json.")


if __name__ == "__main__":
    main()
