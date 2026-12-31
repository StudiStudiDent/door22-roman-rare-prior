"""REST state contract tests (Door 22, plans §7 Punkt 2 / task b-ii).

``reports/rest_status.json`` is the durable evidence that the optional
TabPFN v4 REST line was verified against api.priorlabs.ai. These tests pin
its recorded state — valid JSON, ``status`` ok, package_version 10.3.0,
billing model v4, model_path v4_default, the 128/2048 row contract — so a
future ``make eval-rest`` (or a hand edit) that silently changes any of
them fails the suite instead of drifting unnoticed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

WS = Path(__file__).resolve().parents[1]
REST_STATUS = WS / "reports" / "rest_status.json"

# State recorded by the last verified ``make eval-rest`` run.
EXPECTED_STATUS = "ok"
EXPECTED_PACKAGE_VERSION = "10.3.0"
EXPECTED_BILLING_MODEL_VERSION = "v4"
EXPECTED_MODEL_PATH = "v4_default"
EXPECTED_ENDPOINT = "https://api.priorlabs.ai"
EXPECTED_ROWS = {"context": 128, "holdout": 2048}


@pytest.fixture(scope="module")
def rest_status() -> dict:
    return json.loads(REST_STATUS.read_text())


def test_rest_status_file_exists():
    assert REST_STATUS.exists(), f"missing {REST_STATUS}"


def test_rest_status_is_valid_json(rest_status):
    assert isinstance(rest_status, dict) and rest_status


def test_rest_status_ok(rest_status):
    assert rest_status["status"] == EXPECTED_STATUS


def test_rest_status_package_version(rest_status):
    assert rest_status["package_version"] == EXPECTED_PACKAGE_VERSION


def test_rest_status_billing_model_version(rest_status):
    assert rest_status["billing_model_version"] == EXPECTED_BILLING_MODEL_VERSION


def test_rest_status_model_path_and_endpoint(rest_status):
    assert rest_status["model_path"] == EXPECTED_MODEL_PATH
    assert rest_status["endpoint"] == EXPECTED_ENDPOINT


def test_rest_status_row_contract(rest_status):
    assert rest_status["rows"] == EXPECTED_ROWS


def test_rest_status_has_provenance(rest_status):
    """Quote/settings hashes and fitted set ids travel with the record."""
    for key in ("input_hash", "settings_hash", "fitted_train_set_id",
                "fitted_test_set_id", "model_id"):
        assert key in rest_status and rest_status[key]


def test_rest_status_calls_are_200(rest_status):
    calls = rest_status["calls"]
    assert calls, "no REST calls recorded"
    assert all(c["status"] == 200 for c in calls)
    names = [c["call"] for c in calls]
    # Fit + predict round trip, no silent substitution.
    assert "fit" in names and "predict" in names


def test_rest_status_matches_eval_manifest():
    """The eval manifest embeds the same REST state (no divergence)."""
    manifest = json.loads((WS / "reports" / "eval_manifest.json").read_text())
    man = manifest["rest_status"]
    assert man["status"] == EXPECTED_STATUS
    assert man["package_version"] == EXPECTED_PACKAGE_VERSION
    assert man["billing_model_version"] == EXPECTED_BILLING_MODEL_VERSION
    assert man["model_path"] == EXPECTED_MODEL_PATH