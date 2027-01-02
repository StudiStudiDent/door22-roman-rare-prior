"""Door 17 — Closed-Loop-Eval: Mock + Live → JSON-Reports (Paket H).

``run_eval(episodes, mock=False)`` — pro Episode: Expert-States/Actions,
ControlLoop.run(...) → moves_seq, dann Evaluation:
(a) Accuracy vs. ground-truth labels (moves_seq[0] = Move-Klasse),
(b) Confidence-Durchschnitt (probas_max),
(c) Segment-Calls/Wall (predict_calls, wall_s),
(d) Move-Verteilung (class_counts).

Mock-Modus: Transport-Klasse (MockTransport-Stil) → deterministische Probas
(round-robin classes) ohne Netz.

CLI: ``python src/eval.py [--live] [--mock] [--episodes N]``
→ ``reports/eval_mock.json`` (Mock-Run), ``reports/eval_live.json`` (Live, T1).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Sequence

# Ensure repo root is on sys.path so ``src.X`` imports work when running
# ``python src/eval.py`` from the submission dir.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import httpx2
import numpy as np
import pandas as pd

from src.expert import K_CLASSES, MOVE_NAMES, make_episode
from src.loop import ControlLoop, DEFAULT_SEGMENT_HZ, DEFAULT_SEG_SECONDS
from src.tabpfn4_rest import BASE_URL, TabPfnV4Client

__all__ = ["run_eval", "MockTransport", "main"]


class MockTransport(httpx2.MockTransport):
    """Deterministic MockTransport: round-robin classes, no network.

    Replays the full REST contract (prepare_train_set_upload → PUT → fit →
    poll → prepare_test_set_upload → PUT x_test → predict → poll) with
    deterministic probas: ``[n_test × K]``, each row biased toward
    ``class = row_index % K``.

    Usage::

        transport = MockTransport(n_classes=6)
        client = TabPfnV4Client(client=httpx2.Client(transport=transport, ...))
    """

    def __init__(self, n_classes: int = K_CLASSES):
        super().__init__(handler=self)  # httpx2.MockTransport stores the handler
        self.n_classes = n_classes
        self.requests: list[httpx2.Request] = []
        self.uploads: list[bytes] = []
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
            self.uploads.append(request.content)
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
                # Build probas matrix: [n_test × K], round-robin classes.
                # x_test is the 3rd upload (x_train, y_train, x_test).
                if len(self.uploads) >= 3:
                    x_test_bytes = self.uploads[2]
                    x_test_df = pd.read_parquet(__import__("io").BytesIO(x_test_bytes))
                    n_test = len(x_test_df)
                else:
                    n_test = 60  # default (1 segment = 60 steps)

                # Row t → class = t % K, biased toward that class.
                probas = []
                for t in range(n_test):
                    row = [0.1] * self.n_classes
                    row[t % self.n_classes] = 0.8
                    probas.append(row)

                payload["prediction"] = probas
                payload["metadata"] = {"classes": list(range(self.n_classes)),
                                       "billing_model_version": "v4.1",
                                       "tabpfn_config": {"model_path": "v4_default"}}
                payload["timings"] = {"predict_s": 0.3}
            return _json(payload)
        raise AssertionError(f"unexpected path {path}")


def _signed() -> dict:
    return {"signed_urls": ["https://upload.example/put?sig=1"],
            "required_headers": {"Content-Type": "application/octet-stream"}}


def _make_mock_client() -> TabPfnV4Client:
    """Mock-Client (MockTransport) mit round-robin probas."""
    transport = MockTransport(n_classes=K_CLASSES)
    client = httpx2.Client(base_url=BASE_URL, headers={"Authorization": "***"},
                           transport=transport, timeout=httpx2.Timeout(5.0))
    return TabPfnV4Client(client=client, token="tabpfn_sk_mock", poll_interval_s=0.0)


def _make_live_client() -> TabPfnV4Client:
    """Live-Client (T1-Token aus .env oder ENV)."""
    return TabPfnV4Client(fallback_token=True)


def run_eval(episodes: list[dict], mock: bool = False,
             segment_hz: int = DEFAULT_SEGMENT_HZ,
             seg_seconds: int = DEFAULT_SEG_SECONDS) -> dict:
    """Closed-Loop-Eval: pro Episode → ControlLoop.run → Evaluation.

    Parameters
    ----------
    episodes : list[dict]
        Liste von ``make_episode``-Dicts (states, actions, label, move, seed).
    mock : bool
        Mock-Modus (MockTransport, round-robin probas) statt Live (T1).
    segment_hz : int
        Control-Loop-Segment-Frequenz (Default 20).
    seg_seconds : int
        Control-Loop-Segment-Dauer (Default 3).

    Returns
    -------
    dict
        ``{"episodes": [...], "accuracy", "confidence_avg", "wall_total",
           "calls_total", "class_counts", "n_episodes"}``.
    """
    if mock:
        client = _make_mock_client()
    else:
        client = _make_live_client()

    # Train data from expert.parquet (rows[:300])
    df = pd.read_parquet(_ROOT / "data" / "expert.parquet")
    cols = [f"f{i}" for i in range(10)]
    x_train = df.iloc[:300][cols].reset_index(drop=True)
    y_train = df.iloc[:300]["y"].reset_index(drop=True)

    episode_results: list[dict] = []
    all_moves_seq: list[int] = []
    all_labels: list[int] = []
    all_confidences: list[float] = []
    wall_total = 0.0
    calls_total = 0
    hits_total = 0
    steps_total = 0

    for ep in episodes:
        states = ep["states"]
        ground_truth_label = ep["label"]  # Move-Klasse (0..K-1)

        # ControlLoop.run — new loop per episode (fresh predict_calls counter)
        loop = ControlLoop(client=client, x_train=x_train, y_train=y_train,
                           seed=ep.get("seed", 42))
        calls_before = loop.predict_calls
        out = loop.run(states, segment_hz=segment_hz, seg_seconds=seg_seconds)
        calls_delta = out["predict_calls"] - calls_before

        moves_seq = out["moves_seq"]
        probas_max = out["probas_max"]
        wall_s = out["wall_s"]
        n_steps = out["steps"]

        # (a) Accuracy vs. ground truth: step-wise (moves_seq[t] == label).
        hits = sum(1 for k in moves_seq if k == ground_truth_label)
        accuracy = hits / n_steps if n_steps else 0.0

        # (b) Confidence: Durchschnitt pro Episode
        confidence = float(np.mean(probas_max)) if probas_max else 0.0

        episode_results.append({
            "seed": ep.get("seed", 42),
            "move": ep["move"],
            "label": ground_truth_label,
            "moves_seq": moves_seq,
            "n_steps": n_steps,
            "hits": hits,
            "accuracy": round(accuracy, 3),
            "confidence_avg": round(confidence, 3),
            "wall_s": round(wall_s, 3),
            "predict_calls": calls_delta,
        })

        all_moves_seq.extend(moves_seq)
        all_labels.extend([ground_truth_label] * n_steps)
        all_confidences.extend(probas_max)
        wall_total += wall_s
        calls_total += calls_delta
        hits_total += hits
        steps_total += n_steps

    # Overall metrics
    n_episodes = len(episodes)
    accuracy = hits_total / steps_total if steps_total else 0.0
    confidence_avg = float(np.mean(all_confidences)) if all_confidences else 0.0

    # (d) Move distribution: class_counts over moves_seq (Counter, sorted)
    from collections import Counter
    class_counts = {str(k): v for k, v in sorted(Counter(all_moves_seq).items())}

    return {
        "episodes": episode_results,
        "accuracy": round(accuracy, 3),
        "hits_total": hits_total,
        "steps_total": steps_total,
        "confidence_avg": round(confidence_avg, 3),
        "wall_total": round(wall_total, 3),
        "calls_total": calls_total,
        "class_counts": class_counts,
        "n_episodes": n_episodes,
    }


def main() -> None:
    """CLI: ``python src/eval.py [--live] [--mock] [--episodes N]``."""
    import argparse

    root = _ROOT
    ap = argparse.ArgumentParser(description="Door 17 — Closed-Loop-Eval (Paket H)")
    ap.add_argument("--live", action="store_true",
                    help="Live-Modus (T1-Token, REST-Predict) → eval_live.json")
    ap.add_argument("--mock", action="store_true",
                    help="Mock-Modus (MockTransport, round-robin) → eval_mock.json")
    ap.add_argument("--episodes", type=int, default=6,
                    help="Anzahl Episoden (Default 6 = K)")
    ap.add_argument("--reports", type=Path, default=root / "reports",
                    help="Reports-Verzeichnis (Default: reports/)")
    args = ap.parse_args()

    if not args.live and not args.mock:
        ap.print_help()
        return

    mock = args.mock
    live = args.live

    # Episodes: seed=42, move_idx=0..N-1, steps=60
    episodes = [make_episode(42, idx, steps=60) for idx in range(args.episodes)]

    t0 = time.time()
    result = run_eval(episodes, mock=mock)
    wall_all = time.time() - t0
    result["wall_all_s"] = round(wall_all, 3)

    # Output path: eval_mock.json oder eval_live.json
    out_name = "eval_live.json" if live else "eval_mock.json"
    out_path = args.reports / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + "\n")

    print(json.dumps(result, indent=2))
    print(f"\nreport: {out_path}")


if __name__ == "__main__":
    main()
