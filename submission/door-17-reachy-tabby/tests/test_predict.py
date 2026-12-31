"""Tests for src/predict.py — REST-Round-Trip auf Expert-Data (Paket E).

MockTransport (test_rest_client-Muster) + ein Live-Smoke gated via env
``DOOR17_LIVE=1`` — default übersprungen.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx2
import numpy as np
import pandas as pd
import pytest

from src.predict import run_predict, _probe
from src.tabpfn4_rest import BASE_URL, TabPfnV4Client

TOKEN = "tabpfn_sk_test"


def _signed() -> dict:
    return {"signed_urls": ["https://upload.example/put?sig=1"],
            "required_headers": {"Content-Type": "application/octet-stream"}}


class FakeApi:
    """MockTransport handler replaying the REST contract (door-22 pattern)."""

    def __init__(self):
        self.requests: list[httpx2.Request] = []
        self.uploads: dict[str, bytes] = {}
        self.fit_pending_n = 1
        self.predict_pending_n = 1

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path

        def _json(payload, status=200):
            return httpx2.Response(status, json=payload, request=request)

        def body_json():
            content = request.content
            if not content:
                return {}
            try:
                return json.loads(content)
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}

        body = body_json()
        if path == "/tabpfn/prepare_train_set_upload":
            return _json({"train_set_upload_id": "tsu-1",
                          "x_train_info": _signed(), "y_train_info": _signed()})
        if path == "/tabpfn/prepare_test_set_upload":
            assert body["fitted_train_set_id"] == "ft-1"
            return _json({"test_set_upload_id": "tsu-2", "x_test_info": _signed()})
        if str(request.url).startswith("https://upload.example"):
            self.uploads[request.url.path] = request.content
            return httpx2.Response(200, text="ok", request=request)
        if path == "/tabpfn/fit":
            assert body["task_config"]["task"] == "classification"
            return _json({"status": "pending", "fitted_train_set_id": "ft-1",
                          "retry_in_secs": 0})
        if path == "/tabpfn/get_fit_status":
            self.fit_pending_n -= 1
            done = self.fit_pending_n <= 0
            payload = {"status": "completed" if done else "pending",
                       "fitted_train_set_id": "ft-1"}
            if done:
                payload["timings"] = {"fit_s": 0.4}
            return _json(payload)
        if path == "/tabpfn/predict":
            assert body["fitted_train_set_id"] == "ft-1"
            assert body["task_config"] == {"task": "classification",
                                           "predict_params": {"output_type": "probas"}}
            return _json({"status": "pending", "fitted_test_set_id": "ft-2",
                          "retry_in_secs": 0})
        if path == "/tabpfn/get_predict_result":
            self.predict_pending_n -= 1
            done = self.predict_pending_n <= 0
            payload = {"status": "completed" if done else "pending",
                       "fitted_test_set_id": "ft-2"}
            if done:
                # n_test = Zeilen des hochgeladenen x_test (3. Upload:
                # x_train, y_train, x_test) — sonst [2 × K] statt [3 × K].
                x_test_bytes = self.uploads.get("/put", None)
                n_test = 3
                if x_test_bytes:
                    n_test = len(pd.read_parquet(__import__("io").BytesIO(x_test_bytes)))
                payload["prediction"] = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]] + \
                    [[0.1, 0.1, 0.8]] * (n_test - 2)
                payload["metadata"] = {"classes": [0, 1, 2],
                                       "billing_model_version": "v4.1",
                                       "tabpfn_config": {"model_path": "v4_default"}}
                payload["timings"] = {"predict_s": 0.3}
            return _json(payload)
        raise AssertionError(f"unexpected path {path}")


def _client(fake: FakeApi, **kw) -> TabPfnV4Client:
    client = httpx2.Client(base_url=BASE_URL, headers={"Authorization": f"Bearer {TOKEN}"},
                           transport=httpx2.MockTransport(handler=fake),
                           timeout=httpx2.Timeout(5.0))
    return TabPfnV4Client(client=client, token=TOKEN, poll_timeout_s=2.0, **kw)


# Door-17 state space (plan §2.2): head xyz+rpy, antennas, body_yaw, phase.
X_TRAIN = pd.DataFrame({
    "f0": [10.0, 20.0, 30.0, 40.0],
    "f1": [1.0, 2.0, 3.0, 4.0],
    "f2": [5.0, 6.0, 7.0, 8.0],
    "f3": [0.1, 0.2, 0.3, 0.4],
    "f4": [0.5, 0.6, 0.7, 0.8],
    "f5": [0.9, 1.0, 1.1, 1.2],
    "f6": [0.1, 0.2, 0.3, 0.4],
    "f7": [-0.1, -0.2, -0.3, -0.4],
    "f8": [0.0, 0.1, 0.2, 0.3],
    "f9": [0.0, 0.02, 0.04, 0.06],
})
Y_TRAIN = pd.Series([0, 1, 2, 0], name="y")
X_TEST = pd.DataFrame({
    "f0": [11.0, 21.0, 31.0],
    "f1": [1.5, 2.5, 3.5],
    "f2": [5.5, 6.5, 7.5],
    "f3": [0.15, 0.25, 0.35],
    "f4": [0.55, 0.65, 0.75],
    "f5": [0.95, 1.05, 1.15],
    "f6": [0.15, 0.25, 0.35],
    "f7": [-0.15, -0.25, -0.35],
    "f8": [0.05, 0.15, 0.25],
    "f9": [0.02, 0.04, 0.06],
})


# --------------------------------------------------------------------------
# run_predict: Round-Trip (MockTransport, no network)
# --------------------------------------------------------------------------


def test_run_predict_round_trip():
    fake = FakeApi()
    client = _client(fake)
    out = run_predict(X_TRAIN, Y_TRAIN, X_TEST, client=client)
    assert out["classes"] == [0, 1, 2]
    assert out["probabilities"] == [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1],
                                    [0.1, 0.1, 0.8]]
    assert out["rows"] == {"x_train": 4, "y_train": 4, "x_test": 3}
    assert len(out["calls"]) == 7
    assert out["wall_s"] >= 0.0


def test_run_predict_task_classification():
    fake = FakeApi()
    client = _client(fake)
    run_predict(X_TRAIN, Y_TRAIN, X_TEST, client=client)
    # Verify task="classification" was sent (check request bodies)
    predict_reqs = [r for r in fake.requests if r.url.path == "/tabpfn/predict"]
    assert len(predict_reqs) == 1
    body = json.loads(predict_reqs[0].content)
    assert body["task_config"]["task"] == "classification"


# --------------------------------------------------------------------------
# _probe: CLI --probe (expert.parquet → predict_probe.json)
# --------------------------------------------------------------------------


def test_probe_creates_report(tmp_path: Path):
    """_probe: x_train=rows[:300], x_test=last 3 → reports/predict_probe.json.

    Mock-Client (FakeApi) statt Live-Client — sonst hitting der REST-API
    (Token-Budget/Rate-Limit; Daily-Limit 429 macht den Test flaky).
    """
    fake = FakeApi()
    client = _client(fake)
    # Build a small expert.parquet in tmp_path (varying features, not constant)
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    cols = [f"f{i}" for i in range(10)]
    rng = np.random.default_rng(42)
    df = pd.DataFrame(
        {
            "f0": rng.uniform(10, 20, 310),
            "f1": rng.uniform(1, 2, 310),
            "f2": rng.uniform(5, 6, 310),
            "f3": rng.uniform(0.1, 0.2, 310),
            "f4": rng.uniform(0.5, 0.6, 310),
            "f5": rng.uniform(0.9, 1.0, 310),
            "f6": rng.uniform(0.1, 0.2, 310),
            "f7": rng.uniform(-0.1, -0.05, 310),
            "f8": rng.uniform(0.0, 0.05, 310),
            "f9": rng.uniform(0.02, 0.04, 310),
            "y": [0] * 150 + [1] * 150 + [2] * 10,
        }
    )
    df.to_parquet(data_dir / "expert.parquet", index=False)

    reports_dir = tmp_path / "reports"
    out = _probe(data_dir / "expert.parquet", reports_dir, client=client)
    assert "wall_s" in out
    assert "classes" in out
    assert "probas_shape" in out
    assert "n_calls" in out
    assert "calls_ledger" in out
    assert "ts" in out
    # y values are [0]*150 + [1]*150 + [2]*10 → train has classes {0,1} (300 rows),
    # x_test = last 3 rows (y=2) but TabPFN learns classes from y_train, not y_test.
    k = len(out["classes"])
    assert out["probas_shape"] == [3, k]  # x_test=3 rows, K = len(classes)
    assert all(out["checks"].values())

    # Verify file written
    out_path = reports_dir / "predict_probe.json"
    assert out_path.exists()
    report = json.loads(out_path.read_text())
    assert report["wall_s"] >= 0.0


# --------------------------------------------------------------------------
# Live-Smoke (gated via env DOOR17_LIVE=1 — default skipped)
# --------------------------------------------------------------------------


@pytest.mark.skipif(
    not __import__("os").environ.get("DOOR17_LIVE"),
    reason="set DOOR17_LIVE=1 for live smoke",
)
def test_live_smoke():
    """Live REST smoke: T1-Client, expert.parquet, 3 test rows."""
    root = Path(__file__).resolve().parent.parent
    df = pd.read_parquet(root / "data" / "expert.parquet")
    cols = [f"f{i}" for i in range(10)]
    x_train = df.iloc[:300][cols].reset_index(drop=True)
    y_train = df.iloc[:300]["y"].reset_index(drop=True)
    x_test = df.iloc[-3:][cols].reset_index(drop=True)

    out = run_predict(x_train, y_train, x_test)
    assert out["wall_s"] < 10.0
    assert len(out["probabilities"]) == 3
    assert out["classes"] is not None
    assert len(out["classes"]) == out["classes"] and len(set(out["classes"])) == len(out["classes"])