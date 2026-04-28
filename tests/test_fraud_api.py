# tests/test_fraud_api.py — Unit & integration tests for fraud_api.py
#
# Strategy
# ─────────
# H2O is a heavy external dependency (requires a running JVM cluster).
# All tests patch away `h2o` and the module-level `_model` so the suite
# runs fast and offline without an actual model file on disk.
#
# Test groups
#   1. Helper unit tests  (_risk_label, _find_model_path, _transaction_to_df)
#   2. /health endpoint
#   3. /predict endpoint   (happy path, 503 when model missing, validation errors)
#   4. /predict/batch endpoint (happy path, empty list, over-limit, count accuracy)

import glob
import os
import sys
import types
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest
from fastapi.testclient import TestClient

# ---------------------------------------------------------------------------
# Stub out h2o BEFORE importing fraud_api so the module-level import succeeds
# without a live Java cluster.
# ---------------------------------------------------------------------------
h2o_stub = types.ModuleType("h2o")
h2o_stub.init = MagicMock()
h2o_stub.H2OFrame = MagicMock()
h2o_stub.load_model = MagicMock()
h2o_stub.save_model = MagicMock()

automl_stub = types.ModuleType("h2o.automl")
automl_stub.H2OAutoML = MagicMock()

sys.modules.setdefault("h2o", h2o_stub)
sys.modules.setdefault("h2o.automl", automl_stub)

# Now it is safe to import the application code
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import fraud_api  # noqa: E402  (import after sys.modules patch is intentional)
from fraud_api import (  # noqa: E402
    Transaction,
    _find_model_path,
    _risk_label,
    _transaction_to_df,
    app,
)


# ---------------------------------------------------------------------------
# FIXTURES
# ---------------------------------------------------------------------------

# A valid transaction payload used across many tests
VALID_TX = {
    "amount_usd": 245.50,
    "merchant_category": "grocery",
    "merchant_country": "US",
    "card_present": 0,
    "is_international": 0,
    "hour_of_day": 2,
    "day_of_week": 6,
    "is_weekend": 1,
    "distance_from_home_km": 1200.0,
    "velocity_last_1h": 5,
    "velocity_last_24h": 12,
    "avg_transaction_amt": 55.0,
    "amt_deviation": 3.8,
    "failed_attempts_last_24h": 2,
    "is_new_merchant": 1,
    "device_type": "mobile",
}

# A second, clearly-legit transaction for batch tests
LEGIT_TX = {
    "amount_usd": 18.00,
    "merchant_category": "supermarket",
    "merchant_country": "US",
    "card_present": 1,
    "is_international": 0,
    "hour_of_day": 14,
    "day_of_week": 2,
    "is_weekend": 0,
    "distance_from_home_km": 1.5,
    "velocity_last_1h": 1,
    "velocity_last_24h": 3,
    "avg_transaction_amt": 20.0,
    "amt_deviation": 0.1,
}


def _make_mock_model(p1_value: float = 0.85):
    """Return a mock H2O model whose predict() returns a DataFrame with a p1 column."""
    pred_df = pd.DataFrame({"predict": [1], "p0": [1 - p1_value], "p1": [p1_value]})
    h2o_result = MagicMock()
    h2o_result.as_data_frame.return_value = pred_df

    model = MagicMock()
    model.model_id = "GBM_mock_model"
    model.predict.return_value = h2o_result
    return model


@pytest.fixture()
def client_with_model():
    """TestClient with a mock model injected; bypasses the lifespan startup."""
    mock_model = _make_mock_model(p1_value=0.85)
    with patch.object(fraud_api, "_model", mock_model):
        # Also stub h2o.H2OFrame so _predict_df doesn't need a real cluster
        with patch.object(fraud_api.h2o, "H2OFrame", return_value=MagicMock()):
            yield TestClient(app, raise_server_exceptions=True)


@pytest.fixture()
def client_no_model():
    """TestClient where _model is None (simulates cold startup / not-yet-loaded)."""
    with patch.object(fraud_api, "_model", None):
        yield TestClient(app, raise_server_exceptions=False)


# ---------------------------------------------------------------------------
# 1. HELPER UNIT TESTS
# ---------------------------------------------------------------------------

class TestRiskLabel:
    def test_high_at_exactly_0_75(self):
        assert _risk_label(0.75) == "HIGH"

    def test_high_above_threshold(self):
        assert _risk_label(0.99) == "HIGH"

    def test_medium_at_exactly_0_40(self):
        assert _risk_label(0.40) == "MEDIUM"

    def test_medium_just_below_high(self):
        assert _risk_label(0.74) == "MEDIUM"

    def test_low_at_zero(self):
        assert _risk_label(0.0) == "LOW"

    def test_low_just_below_medium(self):
        assert _risk_label(0.39) == "LOW"


class TestFindModelPath:
    def test_returns_path_when_file_exists(self, tmp_path):
        model_file = tmp_path / "GBM_mock_model"
        model_file.write_text("binary")
        result = _find_model_path(str(tmp_path))
        assert result == str(model_file)

    def test_picks_newest_when_multiple_files(self, tmp_path):
        old_file = tmp_path / "GBM_old"
        old_file.write_text("old")
        import time; time.sleep(0.01)  # guarantee different mtime
        new_file = tmp_path / "GBM_new"
        new_file.write_text("new")
        result = _find_model_path(str(tmp_path))
        assert result == str(new_file)

    def test_raises_when_directory_empty(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No model file found"):
            _find_model_path(str(tmp_path))

    def test_ignores_subdirectories(self, tmp_path):
        (tmp_path / "subdir").mkdir()
        with pytest.raises(FileNotFoundError):
            _find_model_path(str(tmp_path))


class TestTransactionToDf:
    def test_returns_single_row_dataframe(self):
        tx = Transaction(**VALID_TX)
        df = _transaction_to_df(tx)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_drops_id_and_label_columns(self):
        tx = Transaction(**VALID_TX)
        df = _transaction_to_df(tx)
        for col in fraud_api.COLUMNS_TO_DROP:
            assert col not in df.columns

    def test_preserves_all_feature_columns(self):
        tx = Transaction(**VALID_TX)
        df = _transaction_to_df(tx)
        for key in VALID_TX:
            assert key in df.columns

    def test_optional_defaults_are_filled(self):
        minimal = {k: v for k, v in VALID_TX.items()
                   if k not in ("failed_attempts_last_24h", "is_new_merchant", "device_type")}
        tx = Transaction(**minimal)
        df = _transaction_to_df(tx)
        assert df.loc[0, "failed_attempts_last_24h"] == 0
        assert df.loc[0, "is_new_merchant"] == 0
        assert df.loc[0, "device_type"] == "unknown"


# ---------------------------------------------------------------------------
# 2. /health ENDPOINT
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_returns_200_when_model_loaded(self, client_with_model):
        resp = client_with_model.get("/health")
        assert resp.status_code == 200

    def test_status_ok_when_model_loaded(self, client_with_model):
        body = client_with_model.get("/health").json()
        assert body["status"] == "ok"
        assert body["model_loaded"] is True
        assert body["model_id"] == "GBM_mock_model"

    def test_model_loaded_false_when_none(self, client_no_model):
        body = client_no_model.get("/health").json()
        assert body["model_loaded"] is False
        assert body["model_id"] is None


# ---------------------------------------------------------------------------
# 3. /predict ENDPOINT
# ---------------------------------------------------------------------------

class TestPredictSingle:
    def test_happy_path_returns_200(self, client_with_model):
        resp = client_with_model.post("/predict", json=VALID_TX)
        assert resp.status_code == 200

    def test_response_has_required_fields(self, client_with_model):
        body = client_with_model.post("/predict", json=VALID_TX).json()
        assert "fraud_probability" in body
        assert "fraud_prediction" in body
        assert "risk_label" in body

    def test_probability_is_float_in_range(self, client_with_model):
        body = client_with_model.post("/predict", json=VALID_TX).json()
        prob = body["fraud_probability"]
        assert isinstance(prob, float)
        assert 0.0 <= prob <= 1.0

    def test_prediction_is_binary(self, client_with_model):
        body = client_with_model.post("/predict", json=VALID_TX).json()
        assert body["fraud_prediction"] in (0, 1)

    def test_risk_label_is_valid_tier(self, client_with_model):
        body = client_with_model.post("/predict", json=VALID_TX).json()
        assert body["risk_label"] in ("LOW", "MEDIUM", "HIGH")

    def test_high_probability_gives_fraud_prediction_1(self, client_with_model):
        # mock returns p1=0.85, so prediction must be 1
        body = client_with_model.post("/predict", json=VALID_TX).json()
        assert body["fraud_prediction"] == 1
        assert body["risk_label"] == "HIGH"

    def test_low_probability_gives_fraud_prediction_0(self):
        mock_model = _make_mock_model(p1_value=0.10)
        with patch.object(fraud_api, "_model", mock_model):
            with patch.object(fraud_api.h2o, "H2OFrame", return_value=MagicMock()):
                resp = TestClient(app).post("/predict", json=VALID_TX)
        body = resp.json()
        assert body["fraud_prediction"] == 0
        assert body["risk_label"] == "LOW"

    def test_503_when_model_not_loaded(self, client_no_model):
        resp = client_no_model.post("/predict", json=VALID_TX)
        assert resp.status_code == 503
        assert "not loaded" in resp.json()["detail"].lower()

    def test_422_when_required_field_missing(self, client_with_model):
        bad_payload = {k: v for k, v in VALID_TX.items() if k != "amount_usd"}
        resp = client_with_model.post("/predict", json=bad_payload)
        assert resp.status_code == 422

    def test_422_when_hour_out_of_range(self, client_with_model):
        bad = {**VALID_TX, "hour_of_day": 25}
        resp = client_with_model.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_422_when_day_of_week_out_of_range(self, client_with_model):
        bad = {**VALID_TX, "day_of_week": 7}
        resp = client_with_model.post("/predict", json=bad)
        assert resp.status_code == 422

    def test_optional_fields_omitted_still_returns_200(self, client_with_model):
        minimal = {k: v for k, v in VALID_TX.items()
                   if k not in ("failed_attempts_last_24h", "is_new_merchant", "device_type")}
        resp = client_with_model.post("/predict", json=minimal)
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# 4. /predict/batch ENDPOINT
# ---------------------------------------------------------------------------

class TestPredictBatch:
    def _multi_row_mock(self, probs: list[float]):
        """Build a mock model that returns one row per probability in probs."""
        pred_df = pd.DataFrame({
            "predict": [int(p > 0.5) for p in probs],
            "p0": [1 - p for p in probs],
            "p1": probs,
        })
        h2o_result = MagicMock()
        h2o_result.as_data_frame.return_value = pred_df
        model = MagicMock()
        model.model_id = "GBM_mock_batch"
        model.predict.return_value = h2o_result
        return model

    def test_happy_path_returns_200(self, client_with_model):
        resp = client_with_model.post("/predict/batch", json=[VALID_TX, LEGIT_TX])
        assert resp.status_code == 200

    def test_response_total_matches_input_count(self):
        batch = [VALID_TX, LEGIT_TX]
        mock_model = self._multi_row_mock([0.85, 0.10])
        with patch.object(fraud_api, "_model", mock_model):
            with patch.object(fraud_api.h2o, "H2OFrame", return_value=MagicMock()):
                resp = TestClient(app).post("/predict/batch", json=batch)
        body = resp.json()
        assert body["total"] == 2
        assert len(body["results"]) == 2

    def test_flagged_count_is_accurate(self):
        # 2 fraud (p1=0.9, 0.8), 1 legit (p1=0.1)
        batch = [VALID_TX, VALID_TX, LEGIT_TX]
        mock_model = self._multi_row_mock([0.9, 0.8, 0.1])
        with patch.object(fraud_api, "_model", mock_model):
            with patch.object(fraud_api.h2o, "H2OFrame", return_value=MagicMock()):
                resp = TestClient(app).post("/predict/batch", json=batch)
        assert resp.json()["flagged_count"] == 2

    def test_results_order_preserved(self):
        batch = [VALID_TX, LEGIT_TX]
        mock_model = self._multi_row_mock([0.9, 0.05])
        with patch.object(fraud_api, "_model", mock_model):
            with patch.object(fraud_api.h2o, "H2OFrame", return_value=MagicMock()):
                resp = TestClient(app).post("/predict/batch", json=batch)
        results = resp.json()["results"]
        assert results[0]["fraud_prediction"] == 1   # first = fraud
        assert results[1]["fraud_prediction"] == 0   # second = legit

    def test_422_on_empty_list(self, client_with_model):
        resp = client_with_model.post("/predict/batch", json=[])
        assert resp.status_code == 422

    def test_422_on_batch_over_1000(self, client_with_model):
        huge_batch = [VALID_TX] * 1001
        resp = client_with_model.post("/predict/batch", json=huge_batch)
        assert resp.status_code == 422
        assert "1,000" in resp.json()["detail"]

    def test_503_when_model_not_loaded(self, client_no_model):
        resp = client_no_model.post("/predict/batch", json=[VALID_TX])
        assert resp.status_code == 503

    def test_single_item_batch_works(self):
        mock_model = self._multi_row_mock([0.85])
        with patch.object(fraud_api, "_model", mock_model):
            with patch.object(fraud_api.h2o, "H2OFrame", return_value=MagicMock()):
                resp = TestClient(app).post("/predict/batch", json=[VALID_TX])
        body = resp.json()
        assert body["total"] == 1
        assert body["flagged_count"] == 1

    def test_all_legit_flagged_count_is_zero(self):
        batch = [LEGIT_TX, LEGIT_TX]
        mock_model = self._multi_row_mock([0.05, 0.10])
        with patch.object(fraud_api, "_model", mock_model):
            with patch.object(fraud_api.h2o, "H2OFrame", return_value=MagicMock()):
                resp = TestClient(app).post("/predict/batch", json=batch)
        assert resp.json()["flagged_count"] == 0
