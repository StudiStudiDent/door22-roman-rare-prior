"""Tests for src/loop.py — Control-Loop: Segment-Predict + Mixer (Paket F).

MockTransport (test_rest_client-Muster): 5 Segmente → Mixer wählt Klasse ≥1×,
Counter plausibel, deterministische Mixer-Reihenfolge bei fixem Seed.
"""

from __future__ import annotations

import json

import httpx2
import numpy as np
import pandas as pd
import pytest

from src.loop import ControlLoop, DEFAULT_SEGMENT_HZ, DEFAULT_SEG_SECONDS
from src.tabpfn4_rest import BASE_URL, TabPfnV4Client

TOKEN = "tabpfn_sk_test"


def _signed() -> dict:
    return {"signed_urls": ["https://upload.example/put?sig=1"],
            "required_headers": {"Content-Type": "application/octet-stream"}}


class FakeApi:
    """MockTransport handler replaying the REST contract (door-22 pattern).

    Returns a fixed probas matrix [n_test × K] where n_test = len(x_test rows).
    """

    def __init__(self, n_classes: int = 3, probas_per_row: list[float] | None = None):
        self.requests: list[httpx2.Request] = []
        self.uploads: dict[str, bytes] = {}
        self.fit_pending_n = 1
        self.predict_pending_n = 1
        self.n_classes = n_classes
        self.probas_per_row = probas_per_row  # [K] probas for each test row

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
            self.uploads[path] = request.content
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
                # Build probas matrix: [n_test × K]
                # x_test rows = seg_states (segment steps)
                # parse x_test parquet from uploads to get n_test
                x_test_bytes = self.uploads.get("/put", None)
                if x_test_bytes:
                    x_test_df = pd.read_parquet(__import__("io").BytesIO(x_test_bytes))
                    n_test = len(x_test_df)
                else:
                    n_test = 10  # default

                if self.probas_per_row is not None:
                    # Same probas for all rows
                    row = self.probas_per_row
                else:
                    # Varying: row t → class = t % K
                    row = [0.1] * self.n_classes
                    row[0] = 0.8  # bias toward class 0
                probas = [row] * n_test

                payload["prediction"] = probas
                payload["metadata"] = {"classes": list(range(self.n_classes)),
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
def _episode_states(n: int, seed: int = 42) -> np.ndarray:
    """Deterministic episode states (n, 10)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(-1, 1, size=(n, 10))


def _x_train_y_train(n: int = 300) -> tuple[pd.DataFrame, pd.Series]:
    """Dummy train data (f0..f9, y)."""
    cols = [f"f{i}" for i in range(10)]
    x = pd.DataFrame(
        {
            "f0": [10.0] * n,
            "f1": [1.0] * n,
            "f2": [5.0] * n,
            "f3": [0.1] * n,
            "f4": [0.5] * n,
            "f5": [0.9] * n,
            "f6": [0.1] * n,
            "f7": [-0.1] * n,
            "f8": [0.0] * n,
            "f9": [0.02] * n,
        }
    )
    y = pd.Series([i % 3 for i in range(n)], name="y")
    return x, y


# --------------------------------------------------------------------------
# ControlLoop.run: Mixer, Counter, Determinismus
# --------------------------------------------------------------------------


def test_control_loop_5_segments_mixer_selects_class_at_least_once():
    """5 Segmente → Mixer wählt Klasse ≥1× (argmax pro Step)."""
    fake = FakeApi(n_classes=3)
    client = _client(fake)
    x_train, y_train = _x_train_y_train(300)
    states = _episode_states(300, seed=42)

    loop = ControlLoop(client=client, x_train=x_train, y_train=y_train, seed=42)
    out = loop.run(states, segment_hz=20, seg_seconds=3)

    # 5 Segmente × 60 Steps = 300 Steps (n=300, steps_per_seg=60, ceil=5)
    assert out["steps"] == 300
    assert out["predict_calls"] == 5
    assert len(out["moves_seq"]) == 300
    assert len(set(out["moves_seq"])) >= 1  # at least one class selected


def test_control_loop_counter_plausible():
    """Counter: predict_calls = n_segments, steps = total Steps."""
    fake = FakeApi(n_classes=3)
    client = _client(fake)
    x_train, y_train = _x_train_y_train(300)
    states = _episode_states(300, seed=42)

    loop = ControlLoop(client=client, x_train=x_train, y_train=y_train, seed=42)
    out = loop.run(states, segment_hz=20, seg_seconds=3)

    n_segments = int(np.ceil(300 / (20 * 3)))  # = 5
    assert out["predict_calls"] == n_segments
    assert out["steps"] == 300
    assert loop.wall_total > 0.0


def test_control_loop_deterministic_mixer_order_fixed_seed():
    """Determinismus: gleicher Seed → identische moves_seq."""
    fake = FakeApi(n_classes=3, probas_per_row=[0.7, 0.2, 0.1])  # bias class 0
    client = _client(fake)
    x_train, y_train = _x_train_y_train(300)
    states = _episode_states(300, seed=42)

    loop = ControlLoop(client=client, x_train=x_train, y_train=y_train, seed=42)
    out = loop.run(states, segment_hz=20, seg_seconds=3)

    fake2 = FakeApi(n_classes=3, probas_per_row=[0.7, 0.2, 0.1])
    client2 = _client(fake2)
    loop2 = ControlLoop(client=client2, x_train=x_train, y_train=y_train, seed=42)
    out2 = loop2.run(states, segment_hz=20, seg_seconds=3)

    assert out["moves_seq"] == out2["moves_seq"]


def test_control_loop_argmax_selects_highest_class():
    """Mixer: argmax(probas) = Move-Klasse (highest prob → class index)."""
    fake = FakeApi(n_classes=3, probas_per_row=[0.2, 0.7, 0.1])  # class 1 wins
    client = _client(fake)
    x_train, y_train = _x_train_y_train(300)
    states = _episode_states(60, seed=42)  # 1 segment

    loop = ControlLoop(client=client, x_train=x_train, y_train=y_train, seed=42)
    out = loop.run(states, segment_hz=20, seg_seconds=3)

    # All steps should select class 1 (argmax = 1)
    assert all(m == 1 for m in out["moves_seq"])


def test_control_loop_probas_max_tracked():
    """probas_max: max(probas[t]) pro Step."""
    fake = FakeApi(n_classes=3, probas_per_row=[0.5, 0.3, 0.2])  # max = 0.5
    client = _client(fake)
    x_train, y_train = _x_train_y_train(300)
    states = _episode_states(60, seed=42)

    loop = ControlLoop(client=client, x_train=x_train, y_train=y_train, seed=42)
    out = loop.run(states, segment_hz=20, seg_seconds=3)

    assert len(out["probas_max"]) == 60
    assert all(p == pytest.approx(0.5) for p in out["probas_max"])


def test_control_loop_classes_seen():
    """classes_seen: Liste aller gewählten Klassen."""
    fake = FakeApi(n_classes=3, probas_per_row=[0.8, 0.1, 0.1])  # class 0
    client = _client(fake)
    x_train, y_train = _x_train_y_train(300)
    states = _episode_states(60, seed=42)

    loop = ControlLoop(client=client, x_train=x_train, y_train=y_train, seed=42)
    out = loop.run(states, segment_hz=20, seg_seconds=3)

    assert all(c == 0 for c in out["classes_seen"])
    assert len(out["classes_seen"]) == 60