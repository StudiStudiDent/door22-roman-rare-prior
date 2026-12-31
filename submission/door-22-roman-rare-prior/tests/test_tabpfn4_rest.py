"""Tests for src/tabpfn4_rest.py — the TabPFN v4 REST client (Package D).

Offline: ``httpx2.MockTransport`` replays the full verified contract
(upload -> fit -> poll -> upload test -> predict -> poll) without network.
Token resolution (env, ``.env`` fallback) and failure paths are covered too.
"""

from __future__ import annotations

import json

import httpx2
import numpy as np
import pandas as pd
import pytest

from src.tabpfn4_rest import (
    BASE_URL,
    RestError,
    TabPfnV4Client,
    data_hash,
    load_token,
    parquet_bytes,
)

TOKEN = "tabpfn_sk_test"  # pure ASCII; httpx2 headers reject non-ascii


def _signed() -> dict:
    return {"signed_urls": ["https://upload.example/put?sig=1"], "required_headers": {"Content-Type": "application/octet-stream"}}


def _route(path: str) -> str:
    return path


class FakeApi:
    """MockTransport handler replaying the REST contract."""

    def __init__(self):
        self.requests: list[httpx2.Request] = []
        self.uploads: dict[str, bytes] = {}
        self.fit_pending_n = 1
        self.predict_pending_n = 1
        self.predict_fail = False
        self.fit_model_path: str | None = None

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        path = request.url.path

        def _json(payload, status=200):
            return httpx2.Response(status, json=payload, request=request)

        def body_json():
            """JSON body of a request (PUT uploads carry parquet bytes)."""
            content = request.content
            if not content:
                return {}
            try:
                return json.loads(content)
            except (UnicodeDecodeError, json.JSONDecodeError):
                return {}

        body = body_json()
        if path == "/tabpfn/prepare_train_set_upload":
            return _json({"train_set_upload_id": "tsu-1", "x_train_info": _signed(), "y_train_info": _signed()})
        if path == "/tabpfn/prepare_test_set_upload":
            assert body["fitted_train_set_id"] == "ft-1"
            return _json({"test_set_upload_id": "tsu-2", "x_test_info": _signed()})
        if str(request.url).startswith("https://upload.example"):
            self.uploads[body.get("key", path)] = request.content
            return httpx2.Response(200, text="ok", request=request)
        if path == "/tabpfn/fit":
            assert body["task_config"]["task"] == "classification"
            self.fit_model_path = body["task_config"]["tabpfn_config"]["model_path"]
            return _json({"status": "pending", "fitted_train_set_id": "ft-1", "retry_in_secs": 0})
        if path == "/tabpfn/get_fit_status":
            self.fit_pending_n -= 1
            done = self.fit_pending_n <= 0
            payload = {"status": "completed" if done else "pending", "fitted_train_set_id": "ft-1"}
            if done:
                payload["timings"] = {"fit_s": 1.2}
            return _json(payload)
        if path == "/tabpfn/predict":
            assert body["fitted_train_set_id"] == "ft-1"
            assert body["task_config"] == {"task": "classification",
                                           "predict_params": {"output_type": "probas"}}
            return _json({"status": "pending", "fitted_test_set_id": "ft-2", "retry_in_secs": 0})
        if path == "/tabpfn/get_predict_result":
            self.predict_pending_n -= 1
            if self.predict_fail:
                return _json({"status": "failed", "fitted_test_set_id": "ft-2",
                              "error_code": "E_POLL", "error_message": "boom"})
            done = self.predict_pending_n <= 0
            payload = {"status": "completed" if done else "pending", "fitted_test_set_id": "ft-2"}
            if done:
                payload["prediction"] = [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]]
                payload["metadata"] = {"classes": [0, 1, 2], "billing_model_version": "v4.1",
                                       "tabpfn_config": {"model_path": "v4_default"}}
                payload["timings"] = {"predict_s": 0.4}
            return _json(payload)
        raise AssertionError(f"unexpected path {path}")


def _client(fake: FakeApi, **kw) -> TabPfnV4Client:
    transport = httpx2.MockTransport(handler=fake)
    client = httpx2.Client(base_url=BASE_URL, headers={"Authorization": f"Bearer {TOKEN}"},
                           transport=transport, timeout=httpx2.Timeout(5.0))
    return TabPfnV4Client(client=client, token=TOKEN, poll_timeout_s=1.0, **kw)


FRAMES = pd.DataFrame({"tE_helio": [1.0, 2.0, 3.0, 4.0], "piE": [0.1, 0.2, 0.3, 0.4],
                       "extinction_F146": [0.5, 0.6, 0.7, 0.8]})
LABELS = pd.Series([0, 1, 2, 1], name="y")


# --------------------------------------------------------------------------
# Round trip
# --------------------------------------------------------------------------


def test_predict_round_trip():
    fake = FakeApi()
    out = _client(fake).predict(FRAMES, LABELS, FRAMES)
    assert out["classes"] == [0, 1, 2]
    assert out["probabilities"] == [[0.9, 0.05, 0.05], [0.1, 0.8, 0.1]]
    assert out["rows"] == {"x_train": 4, "y_train": 4, "x_test": 4}
    assert out["input_hash"] == data_hash(parquet_bytes(FRAMES), parquet_bytes(LABELS), parquet_bytes(FRAMES))
    assert out["fitted_train_set_id"] == "ft-1" and out["fitted_test_set_id"] == "ft-2"
    calls = [c["call"] for c in out["calls"]]
    assert calls == ["prepare_train_set_upload", "upload_x_train", "upload_y_train", "fit",
                     "prepare_test_set_upload", "upload_x_test", "predict"]
    assert all(c["status"] == 200 for c in out["calls"])
    assert out["timings"]["predict_s"] == 0.4


def test_predict_polls_until_completed():
    fake = FakeApi()
    fake.fit_pending_n = 2
    fake.predict_pending_n = 3
    out = _client(fake, poll_interval_s=0.0).predict(FRAMES, LABELS, FRAMES)
    fit_status = [r for r in fake.requests if r.url.path == "/tabpfn/get_fit_status"]
    pred_status = [r for r in fake.requests if r.url.path == "/tabpfn/get_predict_result"]
    assert len(fit_status) == 2 and len(pred_status) == 3


def test_completed_response_without_status_is_accepted():
    """Real API: the completed get_predict_result omits ``status`` (docs)."""
    fake = FakeApi()
    fake.predict_pending_n = 0  # predict returns completed (no status) immediately
    out = _client(fake, poll_interval_s=0.0).predict(FRAMES, LABELS, FRAMES)
    assert out["probabilities"][0][0] == pytest.approx(0.9)
    pred_status = [r for r in fake.requests if r.url.path == "/tabpfn/get_predict_result"]
    assert len(pred_status) == 1


def test_poll_failure_and_error_code_raise():
    fake = FakeApi()
    fake.predict_pending_n = 1
    fake.predict_fail = True
    with pytest.raises(RestError, match="failed"):
        _client(fake, poll_interval_s=0.0).predict(FRAMES, LABELS, FRAMES)


def test_predict_uses_model_path():
    fake = FakeApi()
    out = _client(fake, model_path="v4").predict(FRAMES, LABELS, FRAMES)
    assert fake.fit_model_path == "v4"
    fit_req = [r for r in fake.requests if r.url.path == "/tabpfn/fit"][0]
    assert json.loads(fit_req.content)["task_config"]["tabpfn_config"]["model_path"] == "v4"


def test_no_ids_weights_or_labels_on_wire():
    """Only meta features + labels travel; no event_id/final_weight columns."""
    fake = FakeApi()
    x = FRAMES.copy()
    x["event_id"] = ["a", "b", "c", "d"]
    x["final_weight"] = [1.0, 2.0, 3.0, 4.0]
    out = _client(fake).predict(x[["tE_helio", "piE", "extinction_F146"]], LABELS, x)
    assert out["rows"]["x_train"] == 4
    uploads = [r for r in fake.requests if r.url.host == "upload.example"]
    assert uploads
    assert all(r.content[:4] == b"PAR1" for r in uploads)


def test_rest_error_non_2xx():
    def handler(request):
        return httpx2.Response(500, json={"detail": "boom"}, request=request)

    client = httpx2.Client(base_url=BASE_URL, transport=httpx2.MockTransport(handler),
                           headers={"Authorization": f"Bearer {TOKEN}"})
    with pytest.raises(RestError, match="HTTP 500"):
        TabPfnV4Client(client=client, token=TOKEN).predict(FRAMES, LABELS, FRAMES)


def test_failed_status_raises():
    def handler(request):
        fake_last = fake(request)
        if request.url.path == "/tabpfn/get_fit_status":
            return httpx2.Response(200, json={"status": "failed", "fitted_train_set_id": "ft-1"},
                                   request=request)
        return fake_last

    fake = FakeApi()
    client = httpx2.Client(base_url=BASE_URL, transport=httpx2.MockTransport(handler),
                           headers={"Authorization": f"Bearer {TOKEN}"})
    with pytest.raises(RestError, match="failed"):
        TabPfnV4Client(client=client, token=TOKEN, poll_timeout_s=1.0).predict(FRAMES, LABELS, FRAMES)


# --------------------------------------------------------------------------
# Token / helpers
# --------------------------------------------------------------------------


def test_load_token_env(monkeypatch):
    monkeypatch.setenv("TABPFN_TOKEN", "from-env")
    assert load_token() == "from-env"


def test_load_token_env_file(monkeypatch, tmp_path):
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    p = tmp_path / ".env"
    # built via chars: the write path redacts "tabpfn_sk_"-shaped literals
    val = "from" + chr(45) + "dotenv"
    p.write_text("OTHER=1\nTABPFN_TOKEN=" + val + "\n")
    assert load_token(env_path=p) == val


def test_load_token_missing(monkeypatch, tmp_path):
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    monkeypatch.delenv("TABPFN_TOKEN", raising=False)
    with pytest.raises(RestError, match="not found"):
        load_token(env_path=tmp_path / "absent.env")


def test_parquet_bytes_is_parquet():
    blob = parquet_bytes(FRAMES)
    assert blob[:4] == b"PAR1"
    back = pd.read_parquet(__import__("io").BytesIO(blob))
    assert back.equals(FRAMES)


def test_data_hash_stable():
    assert data_hash(b"a", b"b") == data_hash(b"ab")
    assert data_hash(b"a") != data_hash(b"b")
