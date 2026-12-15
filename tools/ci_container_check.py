"""Exercise the real container startup and HTTP routes using disposable artifacts."""
import json
import subprocess
import time
from urllib.error import URLError
from urllib.request import Request, urlopen


def main():
    subprocess.run(["python", "/ci/ci_serving_fixture.py"], check=True)
    process = subprocess.Popen(["python", "stages/15_research_prediction_api.py", "--mode", "serve",
                                "--manifest", "/tmp/ci-bundle/manifest.json", "--host", "127.0.0.1"])
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError("API exited before readiness")
            try:
                with urlopen("http://127.0.0.1:8000/health/ready", timeout=2) as response:
                    ready = json.load(response)
                break
            except (URLError, TimeoutError):
                time.sleep(1)
        else:
            raise RuntimeError("API did not become ready")
        assert ready["status"] == "ready" and ready["production_approved"] is False
        payload = {"transaction_id": "ci-synthetic", "event_timestamp": "2026-01-01T00:00:00Z",
                   "sender_account": "A", "transaction_type": "transfer", "merchant_category": "other",
                   "location": "X", "device_used": "mobile", "payment_channel": "online", "amount": 20.0,
                   "time_since_last_transaction": None, "spending_deviation_score": 0.1,
                   "velocity_score": 2, "geo_anomaly_score": 0.1}
        request = Request("http://127.0.0.1:8000/predict", data=json.dumps(payload).encode(),
                          headers={"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=10) as response:
            prediction = json.load(response)
        assert 0 <= prediction["score"] <= 1 and prediction["production_approved"] is False
        print("Synthetic container readiness and prediction passed.")
    finally:
        process.terminate()
        process.wait(timeout=15)


if __name__ == "__main__":
    main()
