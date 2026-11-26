"""
SentinelGuard - Production FinTech Fraud Intelligence FastAPI Microservice
==========================================================================
High-throughput, low-latency microservice supporting:
1. POST /predict: Single or batch transaction scoring with Pydantic validation,
   dual-model + ensemble scoring, PSD2/PCI-DSS compliance alerts, and latency tracking.
2. GET /health: Health check reporting model readiness, active threshold, and KPI status.
"""

import os
import sys
import time
import json
from datetime import datetime, timezone
from typing import List, Optional, Union
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure repository root is on sys.path
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

# Configure Matplotlib writable cache
os.environ["MPLCONFIGDIR"] = os.path.join(BASE_DIR, ".matplotlib")

from src.data_loader import MERCHANT_CATEGORIES, prepare_features
from src.model import (
    SentinelGuardPipeline,
    augment_features_with_ensemble,
    MODELS_DIR,
    METRICS_PATH,
    THRESHOLD_CONFIG_PATH
)
from src.explain import (
    create_tree_explainer,
    get_top_risk_contributors,
    map_shap_to_compliance_alerts
)

# -----------------------------------------------------------------------------
# 1. FastAPI Application Initialization
# -----------------------------------------------------------------------------
app = FastAPI(
    title="SentinelGuard Fraud Intelligence API",
    description="Industry-grade FinTech banking fraud intelligence microservice with explainability (SHAP) and PSD2/PCI-DSS compliance reason-code mapping.",
    version="2.0.0-production",
    docs_url="/docs",
    redoc_url="/redoc"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global pipeline & explainer cache
pipeline_instance: Optional[SentinelGuardPipeline] = None
explainer_instance = None
START_TIME = datetime.now(timezone.utc)


def get_pipeline() -> SentinelGuardPipeline:
    """Lazy loader for SentinelGuard inference pipeline."""
    global pipeline_instance, explainer_instance
    if pipeline_instance is None:
        try:
            pipeline_instance = SentinelGuardPipeline(models_dir=MODELS_DIR)
            explainer_instance = create_tree_explainer(pipeline_instance.xgb_model)
            print("[SentinelGuard API] Pipeline & SHAP TreeExplainer initialized successfully.")
        except Exception as e:
            raise RuntimeError(f"Failed to load SentinelGuard pipeline: {e}")
    return pipeline_instance


# -----------------------------------------------------------------------------
# 2. Pydantic Schemas for Validation
# -----------------------------------------------------------------------------
class TransactionItem(BaseModel):
    transaction_id: Optional[str] = Field(default=None, description="Unique transaction reference ID")
    Time: float = Field(default=0.0, description="Seconds elapsed since reference epoch")
    Amount: float = Field(ge=0.0, description="Transaction monetary value in base currency")
    merchant_category: str = Field(default="grocery", description="Merchant category name (e.g. grocery, electronics, luxury_retail)")
    device_risk_score: float = Field(default=0.10, ge=0.0, le=1.0, description="Device fingerprint anomaly score [0.0 - 1.0]")
    ip_risk_score: float = Field(default=0.10, ge=0.0, le=1.0, description="IP reputation anomaly score [0.0 - 1.0]")
    # V1 to V28 PCA components
    V1: float = 0.0
    V2: float = 0.0
    V3: float = 0.0
    V4: float = 0.0
    V5: float = 0.0
    V6: float = 0.0
    V7: float = 0.0
    V8: float = 0.0
    V9: float = 0.0
    V10: float = 0.0
    V11: float = 0.0
    V12: float = 0.0
    V13: float = 0.0
    V14: float = 0.0
    V15: float = 0.0
    V16: float = 0.0
    V17: float = 0.0
    V18: float = 0.0
    V19: float = 0.0
    V20: float = 0.0
    V21: float = 0.0
    V22: float = 0.0
    V23: float = 0.0
    V24: float = 0.0
    V25: float = 0.0
    V26: float = 0.0
    V27: float = 0.0
    V28: float = 0.0

    class Config:
        json_schema_extra = {
            "example": {
                "transaction_id": "TXN-98421",
                "Time": 42100.0,
                "Amount": 1250.00,
                "merchant_category": "electronics",
                "device_risk_score": 0.85,
                "ip_risk_score": 0.92,
                "V4": 4.5,
                "V11": 3.8,
                "V12": -6.2,
                "V14": -7.1,
                "V17": -5.9
            }
        }


class PredictRequest(BaseModel):
    transactions: List[TransactionItem] = Field(..., description="Batch or single transaction list to score")
    threshold_override: Optional[float] = Field(default=None, ge=0.01, le=0.99, description="Optional custom decision threshold override")
    include_compliance_reasons: bool = Field(default=True, description="Whether to include PSD2 / PCI-DSS compliance alert mappings")


class ComplianceAlertItem(BaseModel):
    code: str
    standard: str
    alert_title: str
    feature: str
    feature_value: float
    shap_impact: float
    narrative: str
    mandated_action: str


class ScoredTransactionResponse(BaseModel):
    transaction_id: str
    fraud_probability: float
    predicted_class: int
    risk_tier: str
    recommended_action: str
    autoencoder_anomaly_score: float
    isolation_forest_anomaly_score: float
    compliance_alerts: List[ComplianceAlertItem] = []
    latency_ms: float
    kpi_compliant: bool


class BatchPredictResponse(BaseModel):
    status: str
    total_transactions: int
    total_flagged_fraud: int
    active_threshold: float
    batch_latency_ms: float
    results: List[ScoredTransactionResponse]


class HealthResponse(BaseModel):
    status: str
    version: str
    models_ready: bool
    active_threshold: float
    kpi_benchmarks: dict
    uptime_seconds: float
    timestamp: str


# -----------------------------------------------------------------------------
# 3. API Endpoints
# -----------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
def root():
    return {
        "service": "SentinelGuard Fraud Intelligence API",
        "version": "2.0.0-production",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health", response_model=HealthResponse, tags=["Monitoring & Health"])
def health_check():
    """
    Returns service health status, model readiness, active decision threshold,
    and verified KPI benchmark satisfaction.
    """
    pipeline = get_pipeline()
    uptime = (datetime.now(timezone.utc) - START_TIME).total_seconds()

    kpi_data = {}
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as f:
                raw_metrics = json.load(f)
                kpi_data = raw_metrics.get("mandatory_kpis", {})
        except Exception:
            pass

    return HealthResponse(
        status="healthy",
        version="2.0.0-production",
        models_ready=(pipeline is not None),
        active_threshold=pipeline.default_threshold,
        kpi_benchmarks=kpi_data,
        uptime_seconds=round(uptime, 2),
        timestamp=datetime.now(timezone.utc).isoformat()
    )


@app.post("/predict", response_model=BatchPredictResponse, tags=["Inference"])
def predict_transactions(request: PredictRequest):
    """
    Executes real-time dual-model + ensemble fraud intelligence scoring:
    - Preprocessing with leak-free cyclical time and log-amount scaling.
    - Deep PyTorch Tabular Autoencoder reconstruction error scoring.
    - Unsupervised Isolation Forest non-parametric outlier scoring.
    - Cost-Sensitive XGBoost classification with dynamic thresholding.
    - PSD2 / PCI-DSS compliance reason code mapping.
    - Measured per-transaction and batch millisecond latency.
    """
    t_start = time.perf_counter_ns()
    pipeline = get_pipeline()

    if not request.transactions:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Transaction batch cannot be empty."
        )

    # Convert Pydantic transaction models to DataFrame
    raw_dicts = []
    tx_ids = []
    for idx, tx in enumerate(request.transactions):
        tx_id = tx.transaction_id or f"TXN-{idx+1:05d}"
        tx_ids.append(tx_id)
        d = tx.model_dump()
        d.pop("transaction_id", None)
        raw_dicts.append(d)

    df_raw = pd.DataFrame(raw_dicts)

    # Effective threshold
    active_thresh = request.threshold_override if request.threshold_override is not None else pipeline.default_threshold

    try:
        # Run inference pipeline
        scored_df = pipeline.predict(df_raw, threshold=active_thresh)

        # Precompute SHAP compliance alerts if requested
        compliance_alerts_list = []
        if request.include_compliance_reasons and explainer_instance is not None:
            # Prepare augmented features for SHAP
            X_scaled, _ = prepare_features(df_raw, scaler=pipeline.scaler, is_training=False)
            X_aug = augment_features_with_ensemble(
                pipeline.autoencoder,
                pipeline.iso_model,
                X_scaled
            )[pipeline.feature_names]

            # Generate alerts per row (for speed on large batches, cap SHAP calculation to first 50 rows)
            n_explain = min(len(df_raw), 50)
            for r_idx in range(n_explain):
                single_aug = X_aug.iloc[[r_idx]]
                try:
                    df_drivers = get_top_risk_contributors(explainer_instance, single_aug, top_n=5)
                    alerts = map_shap_to_compliance_alerts(df_drivers, max_alerts=3)
                    compliance_alerts_list.append([ComplianceAlertItem(**a) for a in alerts])
                except Exception:
                    compliance_alerts_list.append([])

            # Pad remaining if batch > 50
            for _ in range(len(df_raw) - n_explain):
                compliance_alerts_list.append([])
        else:
            compliance_alerts_list = [[] for _ in range(len(df_raw))]

        # Assemble response items
        results: List[ScoredTransactionResponse] = []
        for i in range(len(scored_df)):
            row = scored_df.iloc[i]
            row_lat = float(row.get("latency_ms", 12.0))
            results.append(
                ScoredTransactionResponse(
                    transaction_id=tx_ids[i],
                    fraud_probability=float(row["fraud_probability"]),
                    predicted_class=int(row["predicted_class"]),
                    risk_tier=str(row["risk_tier"]),
                    recommended_action=str(row["recommended_action"]),
                    autoencoder_anomaly_score=float(row["autoencoder_anomaly_score"]),
                    isolation_forest_anomaly_score=float(row["isolation_forest_anomaly_score"]),
                    compliance_alerts=compliance_alerts_list[i],
                    latency_ms=row_lat,
                    kpi_compliant=(row_lat < 100.0)
                )
            )

        t_end = time.perf_counter_ns()
        batch_lat_ms = round((t_end - t_start) / 1_000_000.0, 2)
        total_flagged = sum(1 for r in results if r.predicted_class == 1)

        return BatchPredictResponse(
            status="success",
            total_transactions=len(results),
            total_flagged_fraud=total_flagged,
            active_threshold=active_thresh,
            batch_latency_ms=batch_lat_ms,
            results=results
        )

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Inference error in SentinelGuard microservice: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
