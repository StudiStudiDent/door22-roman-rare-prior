"""Package D: PriorLabs TabPFN v4 REST reference client.

REST contract (verified round trip, ``reports/_probe_full.py`` 2026-12-30):
* ``POST /tabpfn/prepare_train_set_upload`` with ``x_train_info`` /
  ``y_train_info`` (format ``"parquet"``, ``size_bytes``) -> signed upload URLs
* ``PUT <signed url>`` with the parquet bytes and ``required_headers``
* ``POST /tabpfn/fit`` with ``train_set_upload_id`` and ``task_config``
  ``{"task": "classification", "tabpfn_config": {"model_path": "v4_default"}}``;
  ``pending`` results poll via ``POST /tabpfn/get_fit_status`` with
  ``{"fitted_train_set_id": ...}`` until ``completed``
* ``POST /tabpfn/prepare_test_set_upload`` with ``fitted_train_set_id`` +
  ``x_test_info`` -> signed URL for the test parquet
* ``POST /tabpfn/predict`` with ``test_set_upload_id``,
  ``fitted_train_set_id`` and ``task_config``
  ``{"task": "classification", "predict_params": {"output_type": "probas"}}``;
  poll via ``POST /tabpfn/get_predict_result`` with ``fitted_test_set_id``.
  The response ``prediction`` is a list of per-row probability vectors in the
  order of ``metadata.classes`` (integers here).

Only ``X_context``, ``y_context`` and ``X_query`` travel — no IDs, weights,
sidecars or test labels (plan §4 "REST-Referenz"). The client is transport
injectable (``httpx2.MockTransport``) so ``tests/test_eval.py`` exercises the
full contract without network access.

Token: ``TABPFN_TOKEN`` env var, else ``door22-roman-rare-prior/.env``
two levels up from the submission (gitignored; never logged).
"""

from __future__ import annotations

import io
import json
import time
from pathlib import Path

import httpx2
import pandas as pd

BASE_URL = "https://api.priorlabs.ai"
DEFAULT_TIMEOUT = httpx2.Timeout(120.0)
POLL_TIMEOUT = httpx2.Timeout(600.0)

#: Default env file: <repo>/door22-roman-rare-prior/.env (repo root = parents[2]
#: of ``src/tabpfn4_rest.py``'s submission dir) — or ``<repo>/.env`` (the root
#: .env sits one level above ``submission/``; parents[3] is that root).
ENV_CANDIDATES = (
    Path(__file__).resolve().parent.parent.parent.parent / ".env",
    Path(".env"),
)


class RestError(RuntimeError):
    """Raised when the API answers non-2xx or a status poll fails."""


def load_token(env_path: Path | None = None, key: str = "TABPFN_TOKEN") -> str:
    """Resolve the bearer token from env or the ``.env`` fallback.

    Explicit ``env_path`` wins outright; the default candidates are tried
    when it is ``None``. Quotes around the value are stripped. ``key``
    selects the env/.env variable (``TABPFN_TOKEN`` oder ``TABPFN_TOKEN_2``).
    """
    import os

    if env_path is not None:
        paths = (env_path,)
    else:
        tok = os.environ.get(key)
        if tok:
            return tok.strip()
        paths = ENV_CANDIDATES
    for path in paths:
        if path and path.exists():
            for line in path.read_text().splitlines():
                k, _, value = line.partition("=")
                if k.strip() == key:
                    return value.strip().strip("\"'")
    raise RestError(f"{key} not found (env or .env)")


def load_token_fallback() -> str:
    """``TABPFN_TOKEN``, sonst ``TABPFN_TOKEN_2`` (env, dann ``.env``).

    Review-P2: T2-Fallback als Code-Pfad statt nur dokumentiertem
    Env-Override. Reihenfolge: erst Env-Vars, dann ``.env``-Kandidaten.
    """
    import os

    for key in ("TABPFN_TOKEN", "TABPFN_TOKEN_2"):
        tok = os.environ.get(key)
        if tok:
            return tok.strip()
    for path in ENV_CANDIDATES:
        if path.exists():
            lines = path.read_text().splitlines()
            for key in ("TABPFN_TOKEN", "TABPFN_TOKEN_2"):
                for line in lines:
                    k, _, value = line.partition("=")
                    if k.strip() == key:
                        return value.strip().strip("\"'")
    raise RestError("TABPFN_TOKEN / TABPFN_TOKEN_2 not found (env or .env)")


def parquet_bytes(df) -> bytes:
    """In-memory parquet payload of ``df`` (DataFrame or Series; no index)."""
    buf = io.BytesIO()
    if isinstance(df, pd.Series):
        df = df.to_frame()
    df.to_parquet(buf, index=False)
    return buf.getvalue()


def data_hash(*payloads: bytes) -> str:
    """SHA-256 over concatenated payloads (input hash for the manifest)."""
    import hashlib

    h = hashlib.sha256()
    for blob in payloads:
        h.update(blob)
    return h.hexdigest()


def _raise(res: httpx2.Response, what: str) -> httpx2.Response:
    if res.status_code >= 400:
        body = ""
        try:
            body = json.dumps(res.json())[:400]
        except Exception:
            body = res.text[:400]
        raise RestError(f"{what}: HTTP {res.status_code} {body}")
    return res


def _wait_for_result(client, result, route, id_field, timeout_s=None, poll_interval_s=None):
    """Poll ``route`` with ``{id_field: result[id_field]}`` while pending.

    Real API (docs): pending responses carry ``status="pending"`` +
    ``retry_in_secs``; the completed response omits ``status`` and returns
    ``prediction``/``metadata`` directly, so ``None`` here means completed.
    """
    deadline = time.monotonic() + (timeout_s or 1800.0)
    while result.get("status") == "pending":
        if time.monotonic() >= deadline:
            raise RestError(f"{route}: pending past {timeout_s or 1800}s")
        wait = result.get("retry_in_secs") if "retry_in_secs" in result else 2
        if poll_interval_s is not None:
            wait = poll_interval_s
        time.sleep(wait)
        poll = client.post(f"/tabpfn/{route}", json={id_field: result[id_field]}, timeout=POLL_TIMEOUT)
        _raise(poll, route)
        result = poll.json()
        status = result.get("status")
        if status == "failed" or result.get("error_code"):
            raise RestError(f"{route} failed: {json.dumps(result)[:400]}")
    if result.get("status") not in (None, "completed"):
        raise RestError(f"{route}: unexpected status {result.get('status')!r}")
    return result


class TabPfnV4Client:
    """Sync TabPFN v4 client: upload -> fit -> predict -> probabilities.

    ``fallback_token=True`` löst bei nicht vorhandenen ``TABPFN_TOKEN``
    automatisch auf ``TABPFN_TOKEN_2`` aus (env, dann ``.env``) — der
    T2-Fallback-Pfad für den Judge-Tag (Review-P2).
    """

    def __init__(self, client: httpx2.Client | None = None, token: str | None = None,
                 base_url: str = BASE_URL, model_path: str = "v4_default",
                 poll_timeout_s: float = 1800.0, poll_interval_s: float | None = None,
                 fallback_token: bool = False):
        self.client = client or httpx2.Client(
            base_url=base_url,
            headers={"Authorization": f"Bearer {token or (load_token_fallback() if fallback_token else load_token())}"},
            timeout=DEFAULT_TIMEOUT,
        )
        self.model_path = model_path
        self.poll_timeout_s = poll_timeout_s
        self.poll_interval_s = poll_interval_s
        self.fallback_token = fallback_token

    # -- helpers -----------------------------------------------------------

    def _upload(self, prep: dict, df: pd.DataFrame) -> dict:
        payload = parquet_bytes(df)
        info = prep["x_train_info"] if "x_train_info" in prep else None
        info = info or (prep.get("x_test_info") or {})
        res = self.client.put(
            info["signed_urls"][0], content=payload, headers=info["required_headers"]
        )
        _raise(res, "signed upload")
        return {"url": str(res.request.url).split("?")[0], "bytes": len(payload),
                "bytes_sha256": data_hash(payload)}

    # -- public API --------------------------------------------------------

    def get_settings(self) -> dict:
        res = self.client.get("/tabpfn/get_settings")
        return _raise(res, "get_settings").json()

    def predict(self, x_train: pd.DataFrame, y_train: pd.Series, x_test: pd.DataFrame,
                task: str = "classification", poll_interval_s: float | None = None) -> dict:
        """Full round trip; returns probabilities aligned with ``x_test`` rows.

        Result keys: ``probabilities`` (list of lists, class order per
        ``classes``), ``classes``, ``metadata``, ``timings``, ``calls``.
        """
        x_bytes, y_bytes = parquet_bytes(x_train), parquet_bytes(y_train)
        t_bytes = parquet_bytes(x_test)
        t0 = time.time()
        t_prev = t0
        calls = []

        def _stage(name: str, extra: dict | None = None) -> None:
            """Append a call-ledger entry with this stage's wall time."""
            nonlocal t_prev
            entry = {"call": name, "latency_s": round(time.time() - t_prev, 3)}
            entry.update(extra or {})
            calls.append(entry)
            t_prev = time.time()

        # --- train set upload
        res = self.client.post("/tabpfn/prepare_train_set_upload", json={
            "x_train_info": {"format": "parquet", "size_bytes": len(x_bytes)},
            "y_train_info": {"format": "parquet", "size_bytes": len(y_bytes)},
        })
        _raise(res, "prepare_train_set_upload")
        prep = res.json()
        _stage("prepare_train_set_upload", {"status": res.status_code,
                                            "bytes": {"x_train": len(x_bytes), "y_train": len(y_bytes)}})
        train_set_upload_id = prep["train_set_upload_id"]
        for key, df, size in (("x_train", x_train, len(x_bytes)), ("y_train", y_train, len(y_bytes))):
            info = prep[f"{key}_info"]
            payload = x_bytes if key == "x_train" else y_bytes
            up = self.client.put(info["signed_urls"][0], content=payload,
                                 headers=info["required_headers"])
            _raise(up, f"upload {key}")
            _stage(f"upload_{key}", {"status": up.status_code, "bytes": size})

        # --- fit (v4_default, classification)
        res = self.client.post("/tabpfn/fit", json={
            "train_set_upload_id": train_set_upload_id,
            "task_config": {"task": task, "tabpfn_config": {"model_path": self.model_path}},
        })
        _raise(res, "fit")
        fit_result = _wait_for_result(
            self.client, res.json(), "get_fit_status", "fitted_train_set_id",
            self.poll_timeout_s, poll_interval_s=self.poll_interval_s)
        fitted_train_set_id = fit_result["fitted_train_set_id"]
        _stage("fit", {"status": res.status_code, "polls": "get_fit_status",
                       "result_status": fit_result.get("status"),
                       "fit_timings": fit_result.get("timings")})
        res = self.client.post("/tabpfn/prepare_test_set_upload", json={
            "fitted_train_set_id": fitted_train_set_id,
            "x_test_info": {"format": "parquet", "size_bytes": len(t_bytes)},
        })
        _raise(res, "prepare_test_set_upload")
        _stage("prepare_test_set_upload", {"status": res.status_code, "bytes": len(t_bytes)})
        prep2 = res.json()
        test_set_upload_id = prep2["test_set_upload_id"]
        info = prep2["x_test_info"]
        up = self.client.put(info["signed_urls"][0], content=t_bytes,
                             headers=info["required_headers"])
        _raise(up, "upload x_test")
        _stage("upload_x_test", {"status": up.status_code, "bytes": len(t_bytes)})

        # --- predict (probas)
        res = self.client.post("/tabpfn/predict", json={
            "test_set_upload_id": test_set_upload_id,
            "fitted_train_set_id": fitted_train_set_id,
            "task_config": {"task": task, "predict_params": {"output_type": "probas"}},
        })
        _raise(res, "predict")
        pred = _wait_for_result(
            self.client, res.json(), "get_predict_result", "fitted_test_set_id",
            self.poll_timeout_s, poll_interval_s=self.poll_interval_s)
        _stage("predict", {"status": res.status_code, "polls": "get_predict_result",
                           "result_status": pred.get("status"), "predict_timings": pred.get("timings")})

        metadata = pred.get("metadata") or {}
        classes = metadata.get("classes")
        probabilities = pred["prediction"]
        return {
            "probabilities": probabilities,
            "classes": list(classes) if classes is not None else None,
            "metadata": metadata,
            "timings": pred.get("timings"),
            "fitted_train_set_id": fitted_train_set_id,
            "fitted_test_set_id": pred.get("fitted_test_set_id"),
            "calls": calls,
            "wall_s": round(time.time() - t0, 3),
            "input_hash": data_hash(x_bytes, y_bytes, t_bytes),
            "rows": {"x_train": int(len(x_train)), "y_train": int(len(y_train)),
                     "x_test": int(len(x_test))},
        }
