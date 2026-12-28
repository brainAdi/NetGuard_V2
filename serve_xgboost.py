"""Run the NetGuard AI FastAPI backend using the trained XGBoost model.

Usage:
    uvicorn serve_xgboost:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import api.main as main_mod
from api.inference import ARTIFACTS, Detector

XGBOOST_MODEL = ARTIFACTS / "xgboost_model.pkl"


class XGBoostDetector(Detector):
    """Detector wrapper that defaults to ml/artifacts/xgboost_model.pkl."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("model_path", XGBOOST_MODEL)
        super().__init__(*args, **kwargs)


main_mod.Detector = XGBoostDetector
app = main_mod.app
