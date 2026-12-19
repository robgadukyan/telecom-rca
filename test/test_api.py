from types import SimpleNamespace

import numpy as np
import pytest
from fastapi import HTTPException

from rca.api import _inference_views, _json_safe, _window_from_payload, app, health
from rca.config import CHANNELS


def test_window_accepts_matrix_and_named_channels():
    window = np.arange(128 * len(CHANNELS), dtype=np.float32).reshape(128, len(CHANNELS))
    assert np.array_equal(_window_from_payload({"window": window.tolist()}), window)

    named = {channel: window[:, index].tolist() for index, channel in enumerate(CHANNELS)}
    assert np.array_equal(_window_from_payload({"window": named}), window)


def test_context_must_be_an_object():
    window = np.zeros((128, len(CHANNELS)), dtype=np.float32)

    class Model:
        pass

    with pytest.raises(HTTPException) as error:
        _inference_views(Model(), window, {"context": []})
    assert error.value.status_code == 422


@pytest.mark.parametrize(
    "window",
    [
        [[0.0] * len(CHANNELS)],
        [[float("nan")] * len(CHANNELS)] * 128,
        {"unknown": [0.0] * 128},
    ],
)
def test_window_rejects_bad_dimensions_nonfinite_values_and_channel_names(window):
    with pytest.raises(HTTPException) as error:
        _window_from_payload({"window": window})
    assert error.value.status_code == 422


def test_health_reports_text_share_of_retrieval_similarity():
    previous = app.state.bundle
    # alpha is the KPI-embedding share; the stale artifact field must not be echoed as the text share
    app.state.bundle = {"fold": "lozo_A", "training": {"retrieval_text_weight": 0.8},
                        "model": SimpleNamespace(alpha=0.8)}
    try:
        assert health()["training"]["retrieval_text_weight"] == pytest.approx(0.2)
    finally:
        app.state.bundle = previous


def test_json_safe_converts_numpy_and_nonfinite_values():
    result = _json_safe({"value": np.float32(0.5), "missing": float("nan")})
    assert result == {"value": 0.5, "missing": None}
