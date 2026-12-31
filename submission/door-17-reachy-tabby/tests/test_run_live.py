"""Tests for src/run_live.py — Multi-Episode-Live-Run (Paket I).

MockTransport (test_rest_client-Muster): 2 Episoden → Frames/Panel-Shapes,
calls_total-Counter (1 Round-Trip pro Episode), loop_meta-Keys. Live-Run
(T1, ``python src/run_live.py``) gated via ``DOOR17_LIVE=1`` (default skipped).
"""

from __future__ import annotations

import json

import httpx2
import numpy as np
import pandas as pd
import pytest

from src.run_live import (
    N_EPISODES,
    PANEL_COLS,
    PANEL_ROWS,
    run_episodes,
    run_live,
)
from src.tabpfn4_rest import BASE_URL, TabPfnV4Client

TOKEN = "tabpfn_sk_test"


def _signed() -> dict:
    return {"signed_urls": ["https://upload.example/put?sig=1"],
            "required_headers": {"Content-Type": "application/octet-stream"}}


class FakeApi:
    """MockTransport replaying the REST contract (door-22 / test_loop pattern).

    Pro Episode ein Round-Trip: n_test = len(x_test) → probas [n_test × K].
    ``predict_pending_n`` startet bei 0 → Poll sofort completed.
    """

    def __init__(self, n_classes: int = 6, probas_per_row: list[float] | None = None):
        self.requests: list[httpx2.Request] = []
        self.predict_roundtrips = 0
        self.n_classes = n_classes
        self.probas_per_row = probas_per_row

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
            return _json({"status": "pending", "fitted_train_set_id": "ft-1",
                          "retry_in_secs": 0})
        if path == "/tabpfn/get_fit_status":
            return _json({"status": "completed", "fitted_train_set_id": "ft-1",
                          "timings": {"fit_s": 0.1}})
        if path == "/tabpfn/predict":
            self.predict_roundtrips += 1
            return _json({"status": "pending", "fitted_test_set_id": "ft-2",
                          "retry_in_secs": 0})
        if path == "/tabpfn/get_predict_result":
            x_test_bytes = self.uploads.get("/put", None)
            # n_test = Zeilen des hochgeladenen x_test (test_loop-Muster:
            # FakeApi.uploads wird vom Handler-Upload-Pfad befüllt).
            n_test = 10
            if x_test_bytes:
                n_test = len(pd.read_parquet(__import__("io").BytesIO(x_test_bytes)))
            if self.probas_per_row is not None:
                row = self.probas_per_row
            else:
                row = [0.1] * self.n_classes
                row[self.predict_roundtrips % self.n_classes] = 0.8
            probas = [list(row)] * n_test
            return _json({
                "status": "completed", "fitted_test_set_id": "ft-2",
                "prediction": probas,
                "metadata": {"classes": list(range(self.n_classes)),
                             "billing_model_version": "v4.1",
                             "tabpfn_config": {"model_path": "v4_default"}},
                "timings": {"predict_s": 0.2},
            })
        raise AssertionError(f"unexpected path {path}")

    # FakeApi.uploads wird vom Client-Wrapper gesetzt (test_loop-Muster)
    uploads: dict = {}


def _client(fake: FakeApi) -> TabPfnV4Client:
    client = httpx2.Client(base_url=BASE_URL,
                           headers={"Authorization": f"Bearer {TOKEN}"},
                           transport=httpx2.MockTransport(handler=fake),
                           timeout=httpx2.Timeout(5.0))
    return TabPfnV4Client(client=client, token=TOKEN, poll_timeout_s=2.0,
                          poll_interval_s=0)


class _FakeEnv:
    """Mock-SimEnv: Render → (360,480,3) uint8 (Panel-Shape-Test ohne MuJoCo)."""

    def __init__(self) -> None:
        self._rng = np.random.default_rng(1)

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def reset(self) -> np.ndarray:
        return np.zeros(10)

    def render(self, cam: str = "studio_close",
               size: tuple[int, int] = (360, 480)) -> np.ndarray:
        return self._rng.integers(0, 256, size=(size[0], size[1], 3),
                                  dtype=np.uint8)

    def step(self, ziel_head7, ziel_ant2=None) -> np.ndarray:
        return np.zeros(10)


# ----------------------------------------------------------------------
# run_episodes: Counter + Shapes (MockTransport, 2 Episoden)
# ----------------------------------------------------------------------


def test_run_episodes_two_episodes_counter():
    """2 Episoden → calls_total = 2 (1 Round-Trip/Episode), Frames pro Episode."""
    fake = FakeApi(n_classes=6)
    client = _client(fake)

    res = run_episodes(client=client, n_episodes=2, steps=60, frame_every=5,
                       env_factory=_FakeEnv)

    assert len(res["episodes"]) == 2
    assert res["calls_total"] == 2, f"expected 2 round trips, got {res['calls_total']}"
    for ep in res["episodes"]:
        # steps=60, frame_every=5 → Frames bei t=0,5,...,55 = 12
        assert len(ep["frames"]) == 12
        assert all(f.shape == (360, 480, 3) for f in ep["frames"])
        assert all(f.dtype == np.uint8 for f in ep["frames"])
        assert len(ep["moves_seq"]) == 60
        assert len(ep["probas_max"]) == 60


def test_run_episodes_panel_shapes():
    """Panel-Shapes: Kachel 2×3 passt zu den Episoden-Frames (360,480,3)."""
    fake = FakeApi(n_classes=6)
    client = _client(fake)

    res = run_episodes(client=client, n_episodes=2, steps=60, frame_every=5,
                       env_factory=_FakeEnv)

    from src.render import tile_panels
    panels = [ep["frames"][-1] for ep in res["episodes"]]
    assert all(p.shape == (360, 480, 3) for p in panels)
    tiled = tile_panels(panels, cols=PANEL_COLS, rows=PANEL_ROWS,
                        labels=[ep["move"] for ep in res["episodes"]])
    assert tiled.ndim == 3 and tiled.shape[2] == 3
    assert tiled.shape[0] > 360 and tiled.shape[1] > 480


def test_run_episodes_classes_seen_pro_episode():
    """classes_seen_pro_episode: dict idx → sortierte Klasse-Liste."""
    fake = FakeApi(n_classes=6, probas_per_row=[0.8, 0.1, 0.1, 0.1, 0.1, 0.1])
    client = _client(fake)

    res = run_episodes(client=client, n_episodes=2, steps=60, frame_every=5,
                       env_factory=_FakeEnv)

    assert set(res["classes_seen_pro_episode"].keys()) == {0, 1}
    assert res["classes_seen_pro_episode"][0] == [0]
    assert res["wall_s_pro_episode"][0] > 0.0
    assert res["wall_total"] > 0.0


# ----------------------------------------------------------------------
# run_live: Artefakte (MockTransport)
# ----------------------------------------------------------------------


def test_run_live_artifacts(tmp_path):
    """run_live (Mock) → episode-GIFs + live_all.gif + loop_meta.json."""
    fake = FakeApi(n_classes=6)
    client = _client(fake)

    res = run_live(reports_dir=tmp_path, n_episodes=2, client=client,
                   steps=60, frame_every=10, fps=5)

    assert res["paths"]["all"].exists()
    assert res["paths"]["all"].name == "live_all.gif"
    assert res["paths"]["meta"].exists()
    for ep in res["meta"]["episodes"]:
        assert (tmp_path / ep["gif"]).exists()

    meta = json.loads(res["paths"]["meta"].read_text())
    assert meta["calls_total"] == 2
    assert meta["wall_total"] > 0.0
    assert meta["combined_gif"] == "live_all.gif"
    assert set(meta["classes_seen_pro_episode"].keys()) == {"0", "1"}

    # live_all.gif: lesbar, mind. 1 Frame, uint8
    import imageio.v2 as imageio
    with imageio.get_reader(res["paths"]["all"]) as reader:
        frame = np.asarray(reader.get_data(0))
    assert frame.ndim == 3 and frame.shape[2] == 3
    assert frame.dtype == np.uint8


# ----------------------------------------------------------------------
# Live-Run (T1) — gated via DOOR17_LIVE=1
# ----------------------------------------------------------------------


@pytest.mark.skipif("DOOR17_LIVE" not in __import__("os").environ,
                    reason="Live-Run (T1): DOOR17_LIVE=1 python -m pytest ...")
def test_run_live_real_token(tmp_path):
    """Live: python src/run_live.py → calls_total < 40, wall_total dokumentiert."""
    res = run_live(reports_dir=tmp_path)
    assert res["calls_total"] < 40
    assert res["wall_total"] > 0.0
    assert res["paths"]["all"].exists()
    meta = json.loads(res["paths"]["meta"].read_text())
    assert meta["calls_total"] < 40